import itertools

from copilot.agent import Agent, Limits, RunStore, Step, Tool, ToolCall
from copilot.audit import AuditLog

_ids = itertools.count()


def call(name, **inp):
    i = f"t{next(_ids)}"
    return Step([{"type": "tool_use", "id": i, "name": name, "input": inp}], [ToolCall(i, name, inp)], cost_usd=0.01)


def final(text):
    return Step([{"type": "text", "text": text}], [], text, 0.01)


class Scripted:
    def __init__(self, steps):
        self.steps = list(steps)
        self.seen = []

    def next(self, system, messages, tools):
        self.seen.append(messages[-1])
        return self.steps.pop(0) if self.steps else final("done")


def make(tmp_path, planner, limits=None, created=None, fail=False):
    created = created if created is not None else []

    def search(q):
        if fail:
            raise TimeoutError("index timeout")
        return f"results for {q}"

    tools = [
        Tool("search_docs", "search", {"type": "object"}, search),
        Tool("create_rfi", "create an RFI", {"type": "object"}, lambda subject: created.append(subject) or "RFI-1", writes=True),
    ]
    store = RunStore(str(tmp_path / "runs.db"))
    audit = AuditLog(tmp_path / "audit.jsonl")
    return Agent(planner, tools, store, audit, limits=limits), store, audit, created


def test_read_tools_run_without_approval(tmp_path):
    agent, *_ = make(tmp_path, Scripted([call("search_docs", q="slump"), final("4 in")]))
    out = agent.start("what slump?")
    assert out == {"run": out["run"], "status": "done", "answer": "4 in"}


def test_write_tool_pauses_and_resumes_after_approval(tmp_path):
    created = []
    planner = Scripted([call("create_rfi", subject="Clarify slab FF/FL"), final("RFI created")])
    agent, store, audit, _ = make(tmp_path, planner, created=created)
    out = agent.start("open an RFI")
    assert out["status"] == "awaiting_approval" and created == []
    # a new Agent instance (new process) can resume from the store
    agent2 = Agent(planner, list(agent.tools.values()), store, audit)
    out2 = agent2.resume(out["run"], approve=True, reviewer="pm@example.com")
    assert out2["status"] == "done" and created == ["Clarify slab FF/FL"]
    assert agent2.resume(out["run"], approve=True, reviewer="pm@example.com")["note"] == "nothing to approve"
    assert created == ["Clarify slab FF/FL"]  # not executed twice
    assert audit.verify()


def test_rejection_is_returned_to_model_as_error(tmp_path):
    planner = Scripted([call("create_rfi", subject="x"), final("ok, not created")])
    agent, _, _, created = make(tmp_path, planner)
    run = agent.start("open an RFI")["run"]
    out = agent.resume(run, approve=False, reviewer="pm", note="duplicate of RFI-12")
    assert out["status"] == "done" and created == []
    tool_result = planner.seen[-1]["content"][0]
    assert tool_result["is_error"] and "duplicate of RFI-12" in tool_result["content"]


def test_same_failing_call_is_not_retried_forever(tmp_path):
    planner = Scripted([call("search_docs", q="x") for _ in range(10)])
    agent, *_ = make(tmp_path, planner, limits=Limits(max_steps=20, max_consecutive_failures=3), fail=True)
    out = agent.start("loop")
    assert out["status"] == "too_many_failures"


def test_circuit_breaker_message_after_repeated_identical_failure(tmp_path):
    planner = Scripted([call("search_docs", q="x"), call("search_docs", q="x"), call("search_docs", q="x"), final("gave up")])
    agent, *_ = make(tmp_path, planner, limits=Limits(max_consecutive_failures=10), fail=True)
    assert agent.start("t")["status"] == "done"
    assert "Do not retry" in planner.seen[-1]["content"][0]["content"]


def test_budget_and_step_limits(tmp_path):
    planner = Scripted([call("search_docs", q=str(i)) for i in range(50)])
    agent, *_ = make(tmp_path, planner, limits=Limits(max_steps=100, max_cost_usd=0.05))
    assert agent.start("t")["status"] == "limit_budget"
    planner = Scripted([call("search_docs", q=str(i)) for i in range(50)])
    agent, *_ = make(tmp_path, planner, limits=Limits(max_steps=3))
    assert agent.start("t")["status"] == "limit_steps"


def test_malformed_tool_input_is_returned_as_error_not_executed(tmp_path):
    created = []
    planner = Scripted([call("create_rfi", subject=123), final("fixed")])
    tools_seen = []
    agent, store, audit, _ = make(tmp_path, planner, created=created)
    agent.tools["create_rfi"].input_schema = {"type": "object", "properties": {"subject": {"type": "string"}},
                                              "required": ["subject"], "additionalProperties": False}
    out = agent.start("open an RFI")
    assert out["status"] == "awaiting_approval"
    out = agent.resume(out["run"], approve=True, reviewer="pm")
    assert created == [] and out["status"] == "done"
    assert "must be string" in planner.seen[-1]["content"][0]["content"]


def test_validate_input_rules():
    from copilot.agent import validate_input
    s = {"type": "object", "properties": {"n": {"type": "integer"}, "k": {"type": "string", "enum": ["a", "b"]}},
         "required": ["n"], "additionalProperties": False}
    assert validate_input(s, {"n": 1, "k": "a"}) == []
    assert validate_input(s, {"k": "c", "x": 1, "n": True}) == [
        "field 'k' must be one of ['a', 'b']", "unexpected field 'x'", "field 'n' must be integer"] or \
        len(validate_input(s, {"k": "c", "x": 1, "n": True})) == 3
    assert validate_input(s, "nope") == ["input must be an object"]
