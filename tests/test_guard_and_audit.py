import json

import pytest

from copilot.answer import Answer, verify
from copilot.audit import AuditLog
from copilot.corpus import Chunk
from copilot.sql_guard import SqlGuard

SCHEMA = {"rfis": ["rfi_id", "status", "days_open"], "projects": ["project_id", "name"]}


@pytest.mark.parametrize("sql", [
    "DELETE FROM rfis", "SELECT 1; DROP TABLE rfis", "SELECT * FROM read_csv_auto('/etc/passwd')",
    "SELECT * FROM secret", "SELECT * FROM other.rfis", "WITH x AS (DELETE FROM rfis RETURNING *) SELECT * FROM x",
])
def test_blocks(sql):
    assert not SqlGuard(SCHEMA).check(sql).ok


def test_adds_limit_and_caps_it():
    g = SqlGuard(SCHEMA, max_rows=100)
    assert g.check("SELECT status FROM rfis").sql.endswith("LIMIT 100")
    assert g.check("SELECT status FROM rfis LIMIT 5000").sql.endswith("LIMIT 100")
    assert g.check("SELECT status FROM rfis LIMIT 5").sql.endswith("LIMIT 5")


def test_repair_hint_for_guessed_column():
    g = SqlGuard(SCHEMA)
    res = g.check("SELECT avg(days_opened) FROM rfis")
    assert not res.ok and res.suggestions == {"days_opened": "days_open"}
    assert "did you mean `days_open`" in g.repair_hint(res)


def test_verify_rejects_ungrounded_numbers_and_foreign_citations():
    ctx = {"c1": Chunk("c1", "d", "Cure concrete for 7 days.", "", ["s1"])}
    assert not verify(Answer("Cure for 7 days", ["c1"]), ctx).abstained
    assert verify(Answer("Cure for 10 days", ["c1"]), ctx).abstained
    assert verify(Answer("Cure for 7 days", ["c9"]), ctx).abstained
    assert verify(Answer("Cure for 7 days", []), ctx).abstained


def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.write("sql.run", sql="select 1")
    log.write("sql.run", sql="select 2")
    assert log.verify()
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    rec = json.loads(lines[0]); rec["sql"] = "select 666"
    (tmp_path / "a.jsonl").write_text("\n".join([json.dumps(rec, sort_keys=True)] + lines[1:]) + "\n")
    assert not AuditLog(tmp_path / "a.jsonl").verify()
