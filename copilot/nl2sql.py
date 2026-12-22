"""Natural language -> guarded SQL, with a bounded repair loop for schema guesses."""
from __future__ import annotations

from dataclasses import dataclass, field

from .audit import AuditLog
from .sql_guard import SqlGuard
from .warehouse import QueryResult

PROMPT = """Write one {dialect} SELECT statement that answers the question.
Use only these tables and columns:
{schema}
Return only SQL, no prose and no code fences."""


@dataclass
class SqlAnswer:
    ok: bool
    sql: str = ""
    result: QueryResult | None = None
    attempts: list[dict] = field(default_factory=list)
    error: str = ""


class Nl2Sql:
    def __init__(self, warehouse, audit: AuditLog, generate, max_repairs: int = 2):
        """``generate(system, messages) -> str`` produces SQL text (Claude in live mode)."""
        self.wh = warehouse
        self.guard = SqlGuard(warehouse.schema(), dialect=warehouse.dialect)
        self.audit = audit
        self.generate = generate
        self.max_repairs = max_repairs

    def ask(self, question: str, user: str = "unknown") -> SqlAnswer:
        schema = "\n".join(f"- {t}({', '.join(c)})" for t, c in self.guard.schema.items())
        system = PROMPT.format(dialect=self.wh.dialect, schema=schema)
        messages = [{"role": "user", "content": question}]
        out = SqlAnswer(False)
        for attempt in range(self.max_repairs + 1):
            sql = self.generate(system, messages).strip().strip("`")
            if sql.lower().startswith("sql\n"):
                sql = sql[4:]
            res = self.guard.check(sql)
            out.attempts.append({"sql": sql, "ok": res.ok, "errors": res.errors})
            self.audit.write("sql.check", user=user, question=question, sql=sql,
                             ok=res.ok, errors=res.errors, attempt=attempt)
            if res.ok:
                try:
                    qr = self.wh.run(res.sql)
                except Exception as e:  # warehouse refused (bytes cap, permissions...)
                    self.audit.write("sql.error", user=user, sql=res.sql, error=str(e))
                    out.error = str(e)
                    return out
                self.audit.write("sql.run", user=user, sql=res.sql, rows=len(qr.rows),
                                 bytes=qr.bytes_processed)
                return SqlAnswer(True, res.sql, qr, out.attempts)
            if any(e.startswith(("forbidden", "only SELECT", "exactly one")) for e in res.errors):
                out.error = "; ".join(res.errors)   # policy violations are not repaired
                return out
            messages += [{"role": "assistant", "content": sql},
                         {"role": "user", "content": self.guard.repair_hint(res)}]
        out.error = "could not produce a valid query: " + "; ".join(out.attempts[-1]["errors"])
        return out


def claude_generate(model: str = "claude-opus-5-5", client=None):
    import anthropic
    client = client or anthropic.Anthropic()

    def gen(system: str, messages: list[dict]) -> str:
        msg = client.messages.create(model=model, max_tokens=2048, system=system,
                                     output_config={"effort": "low"}, messages=messages)
        if msg.stop_reason == "refusal":
            return ""
        return next((b.text for b in msg.content if b.type == "text"), "")
    return gen
