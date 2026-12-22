from pathlib import Path

from copilot.audit import AuditLog
from copilot.nl2sql import Nl2Sql
from copilot.warehouse import DuckDBWarehouse

DB = str(Path(__file__).resolve().parent.parent / "data" / "warehouse.duckdb")


def fake(responses):
    it = iter(responses)
    return lambda system, messages: next(it)


def test_repairs_guessed_column(tmp_path):
    n = Nl2Sql(DuckDBWarehouse(DB), AuditLog(tmp_path / "a.jsonl"),
               fake(["SELECT avg(days_opened) FROM rfis", "SELECT avg(days_open) FROM rfis"]))
    out = n.ask("average days an RFI stays open")
    assert out.ok and len(out.attempts) == 2 and out.result.rows[0][0] > 0


def test_policy_violation_is_not_retried(tmp_path):
    n = Nl2Sql(DuckDBWarehouse(DB), AuditLog(tmp_path / "a.jsonl"), fake(["DELETE FROM rfis"]))
    out = n.ask("clean up closed rfis")
    assert not out.ok and len(out.attempts) == 1 and "DELETE" in out.error
