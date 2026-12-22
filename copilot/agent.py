"""Bounded tool-calling agent with human approval for write actions.

Guarantees:
* read tools run immediately; write tools pause the run until a person approves
* the run is persisted (SQLite) at every pause, so resume works across processes
* hard limits on steps, tool calls and spend; a run that hits one stops cleanly
* a tool call that keeps failing with the same arguments is not retried forever:
  after ``max_same_failures`` the agent is told to stop, after
  ``max_consecutive_failures`` the run fails
* approving the same pending action twice does not execute it twice
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .audit import AuditLog


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]
    writes: bool = False


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Step:
    assistant_content: list[dict]
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str | None = None
    cost_usd: float = 0.0


class Planner(Protocol):
    def next(self, system: str, messages: list[dict], tools: list[Tool]) -> Step: ...


@dataclass
class Limits:
    max_steps: int = 12
    max_tool_calls: int = 20
    max_cost_usd: float = 0.50
    max_same_failures: int = 2
    max_consecutive_failures: int = 4


class RunStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("""create table if not exists runs (
            id text primary key, status text, state text, updated real)""")

    def save(self, run_id: str, status: str, state: dict) -> None:
        self.db.execute("insert or replace into runs values (?,?,?,?)",
                        (run_id, status, json.dumps(state), time.time()))
        self.db.commit()

    def load(self, run_id: str) -> tuple[str, dict]:
        row = self.db.execute("select status, state from runs where id=?", (run_id,)).fetchone()
        if not row:
            raise KeyError(run_id)
        return row[0], json.loads(row[1])

    def pending(self) -> list[tuple[str, dict]]:
        rows = self.db.execute("select id, state from runs where status='awaiting_approval'")
        return [(r[0], json.loads(r[1])["pending"]) for r in rows]


class Agent:
    def __init__(self, planner: Planner, tools: list[Tool], store: RunStore, audit: AuditLog,
                 system: str = "", limits: Limits | None = None):
        self.planner, self.store, self.audit = planner, store, audit
        self.tools = {t.name: t for t in tools}
        self.system = system
        self.limits = limits or Limits()

    # ------------------------------------------------------------ public API
    def start(self, task: str, user: str = "unknown") -> dict:
        run_id = uuid.uuid4().hex[:12]
        state = {"user": user, "messages": [{"role": "user", "content": task}], "steps": 0,
                 "tool_calls": 0, "cost": 0.0, "fail_counts": {}, "consecutive_failures": 0,
                 "pending": None, "batch": None, "executed": []}
        self.audit.write("run.start", run=run_id, user=user, task=task)
        return self._loop(run_id, state)

    def resume(self, run_id: str, approve: bool, reviewer: str, note: str = "") -> dict:
        status, state = self.store.load(run_id)
        if status != "awaiting_approval":
            return {"run": run_id, "status": status, "note": "nothing to approve"}
        p = state["pending"]
        self.audit.write("approval", run=run_id, reviewer=reviewer, approve=approve,
                         action=p["name"], input=p["input"], note=note)
        batch = state["batch"]
        if approve:
            result = self._execute(state, ToolCall(p["id"], p["name"], p["input"]), approved_by=reviewer)
        else:
            result = {"type": "tool_result", "tool_use_id": p["id"], "is_error": True,
                      "content": f"Rejected by reviewer {reviewer}. {note}".strip()}
        batch["results"].append(result)
        state["pending"] = None
        return self._continue_batch(run_id, state)

    # ------------------------------------------------------------ internals
    def _loop(self, run_id: str, state: dict) -> dict:
        L = self.limits
        while True:
            if state["steps"] >= L.max_steps:
                return self._stop(run_id, state, "limit_steps")
            if state["cost"] >= L.max_cost_usd:
                return self._stop(run_id, state, "limit_budget")
            step = self.planner.next(self.system, state["messages"], list(self.tools.values()))
            state["steps"] += 1
            state["cost"] += step.cost_usd
            state["messages"].append({"role": "assistant", "content": step.assistant_content})
            if not step.tool_calls:
                state["final"] = step.final_text or ""
                self.store.save(run_id, "done", state)
                self.audit.write("run.done", run=run_id, steps=state["steps"], cost=state["cost"])
                return {"run": run_id, "status": "done", "answer": state["final"]}
            state["batch"] = {"calls": [tc.__dict__ for tc in step.tool_calls], "next": 0, "results": []}
            out = self._continue_batch(run_id, state, loop=False)
            if out["status"] != "running":
                return out

    def _continue_batch(self, run_id: str, state: dict, loop: bool = True) -> dict:
        L = self.limits
        batch = state["batch"]
        while batch["next"] < len(batch["calls"]):
            tc = ToolCall(**batch["calls"][batch["next"]])
            batch["next"] += 1
            if state["tool_calls"] >= L.max_tool_calls:
                return self._stop(run_id, state, "limit_tool_calls")
            tool = self.tools.get(tc.name)
            if tool and tool.writes:
                state["pending"] = {"id": tc.id, "name": tc.name, "input": tc.input,
                                    "key": _key(tc), "requested": time.time()}
                self.store.save(run_id, "awaiting_approval", state)
                self.audit.write("approval.requested", run=run_id, action=tc.name, input=tc.input)
                return {"run": run_id, "status": "awaiting_approval", "pending": state["pending"]}
            batch["results"].append(self._execute(state, tc))
            if state["consecutive_failures"] >= L.max_consecutive_failures:
                return self._stop(run_id, state, "too_many_failures")
        state["messages"].append({"role": "user", "content": batch["results"]})
        state["batch"] = None
        self.store.save(run_id, "running", state)
        if loop:
            return self._loop(run_id, state)
        return {"run": run_id, "status": "running"}

    def _execute(self, state: dict, tc: ToolCall, approved_by: str | None = None) -> dict:
        key = _key(tc)
        state["tool_calls"] += 1
        if approved_by and key in state["executed"]:
            return _res(tc, "Already executed; not repeated.")
        if state["fail_counts"].get(key, 0) >= self.limits.max_same_failures:
            state["consecutive_failures"] += 1
            return _res(tc, "This exact call already failed repeatedly. Do not retry it; "
                            "change the arguments or finish with what you have.", True)
        tool = self.tools.get(tc.name)
        try:
            if tool is None:
                raise KeyError(f"unknown tool {tc.name}")
            problems = validate_input(tool.input_schema, tc.input)
            if problems:
                raise ValueError("invalid tool input: " + "; ".join(problems))
            out = tool.fn(**tc.input)
            state["consecutive_failures"] = 0
            if tool.writes:
                state["executed"].append(key)
            self.audit.write("tool.ok", tool=tc.name, input=tc.input, approved_by=approved_by)
            return _res(tc, out if isinstance(out, str) else json.dumps(out, default=str))
        except Exception as e:
            state["fail_counts"][key] = state["fail_counts"].get(key, 0) + 1
            state["consecutive_failures"] += 1
            self.audit.write("tool.error", tool=tc.name, input=tc.input, error=str(e))
            return _res(tc, f"Tool error: {e}", True)

    def _stop(self, run_id: str, state: dict, reason: str) -> dict:
        self.store.save(run_id, reason, state)
        self.audit.write("run.stopped", run=run_id, reason=reason, steps=state["steps"],
                         tool_calls=state["tool_calls"], cost=state["cost"])
        return {"run": run_id, "status": reason}


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def validate_input(schema: dict, data) -> list[str]:
    """Small JSON-schema subset check (object, required, property types, enum,
    additionalProperties) run before any tool executes, so a malformed or
    truncated tool call is returned to the model as an error instead of running."""
    if schema.get("type", "object") == "object" and not isinstance(data, dict):
        return ["input must be an object"]
    out = [f"missing required field '{k}'" for k in schema.get("required", []) if k not in data]
    props = schema.get("properties", {})
    for k, v in data.items():
        spec = props.get(k)
        if spec is None:
            if schema.get("additionalProperties") is False:
                out.append(f"unexpected field '{k}'")
            continue
        t = _TYPES.get(spec.get("type", ""))
        if t and (not isinstance(v, t) or (spec.get("type") in ("integer", "number") and isinstance(v, bool))):
            out.append(f"field '{k}' must be {spec['type']}")
        if "enum" in spec and v not in spec["enum"]:
            out.append(f"field '{k}' must be one of {spec['enum']}")
        if spec.get("type") == "string" and "maxLength" in spec and isinstance(v, str) and len(v) > spec["maxLength"]:
            out.append(f"field '{k}' longer than {spec['maxLength']}")
    return out


def _key(tc: ToolCall) -> str:
    return hashlib.sha256(f"{tc.name}:{json.dumps(tc.input, sort_keys=True)}".encode()).hexdigest()[:16]


def _res(tc: ToolCall, content: str, err: bool = False) -> dict:
    r = {"type": "tool_result", "tool_use_id": tc.id, "content": content}
    if err:
        r["is_error"] = True
    return r


# Opus 5.5 list prices, USD per token (update with the pricing page).
PRICES = {"claude-opus-5-5": (4e-6, 20e-6), "claude-sonnet-5-5": (2e-6, 10e-6),
          "claude-haiku-5-5": (0.1e-6, 0.5e-6)}


class ClaudePlanner:
    """Live planner on the Messages API (manual loop so approvals can pause it)."""

    def __init__(self, model: str = "claude-opus-5-5", client=None):
        import anthropic
        self.client = client or anthropic.Anthropic()
        self.model = model

    def next(self, system: str, messages: list[dict], tools: list[Tool]) -> Step:
        msg = self.client.messages.create(
            model=self.model, max_tokens=8000, system=system, messages=messages,
            output_config={"effort": "medium"},
            tools=[{"name": t.name, "description": t.description + (
                " Requires human approval before it runs." if t.writes else ""),
                "input_schema": t.input_schema} for t in tools])
        pin, pout = PRICES.get(self.model, (0, 0))
        cost = msg.usage.input_tokens * pin + msg.usage.output_tokens * pout
        content = [b.model_dump(exclude_none=True) for b in msg.content]
        calls = [ToolCall(b.id, b.name, b.input) for b in msg.content if b.type == "tool_use"]
        text = "".join(b.text for b in msg.content if b.type == "text")
        return Step(content, calls, None if calls else text, cost)
