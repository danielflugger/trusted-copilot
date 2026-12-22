"""Command line entry point.

  python -m copilot.cli ask "How long must slabs cure?"          # offline extractive
  python -m copilot.cli ask --live "..."                         # Claude, verified citations
  python -m copilot.cli sql --raw "SELECT status, count(*) FROM rfis GROUP BY 1"
  python -m copilot.cli sql "Which trade has the slowest RFIs?"  # Claude writes SQL (live)
  python -m copilot.cli agent "Find slab RFIs older than 10 days and open an RFI to follow up"
  python -m copilot.cli approvals
  python -m copilot.cli approve <run_id> --by you@company.com [--reject --note "..."]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from .agent import Agent, ClaudePlanner, RunStore, Tool
from .answer import ClaudeCitationsAnswerer, ExtractiveAnswerer
from .audit import AuditLog
from .corpus import CHUNKERS, load_sentences
from .nl2sql import Nl2Sql, claude_generate
from .retrieve import BM25
from .sql_guard import SqlGuard
from .warehouse import DuckDBWarehouse

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "var"


def index() -> BM25:
    return BM25(CHUNKERS["sentence+context"](load_sentences(ROOT / "data" / "docs")))


def build_agent() -> Agent:
    STATE.mkdir(exist_ok=True)
    audit = AuditLog(STATE / "audit.jsonl")
    wh = DuckDBWarehouse(str(ROOT / "data" / "warehouse.duckdb"))
    guard = SqlGuard(wh.schema())
    idx = index()
    ops = sqlite3.connect(STATE / "ops.db")
    ops.execute("create table if not exists rfi_drafts(id integer primary key, subject text, body text, created real)")

    def search_docs(query: str):
        return [{"id": h.chunk.cid, "text": h.chunk.text} for h in idx.search(query, 5)]

    def query_warehouse(sql: str):
        res = guard.check(sql)
        audit.write("sql.check", sql=sql, ok=res.ok, errors=res.errors, via="agent")
        if not res.ok:
            raise ValueError(guard.repair_hint(res))
        qr = wh.run(res.sql)
        return {"columns": qr.columns, "rows": qr.rows[:50]}

    def create_rfi(subject: str, body: str):
        cur = ops.execute("insert into rfi_drafts(subject, body, created) values (?,?,?)",
                          (subject, body, time.time()))
        ops.commit()
        return f"RFI draft {cur.lastrowid} created"

    tools = [
        Tool("search_docs", "Search project specs and meeting minutes. Returns citable sentence ids.",
             {"type": "object", "properties": {"query": {"type": "string", "maxLength": 500}},
              "required": ["query"], "additionalProperties": False}, search_docs),
        Tool("query_warehouse", "Run one read-only SELECT against tables: " +
             "; ".join(f"{t}({', '.join(c)})" for t, c in guard.schema.items()),
             {"type": "object", "properties": {"sql": {"type": "string", "maxLength": 4000}},
              "required": ["sql"], "additionalProperties": False}, query_warehouse),
        Tool("create_rfi", "Create an RFI draft in the project system.",
             {"type": "object", "properties": {"subject": {"type": "string", "maxLength": 200},
                                   "body": {"type": "string", "maxLength": 5000}},
              "required": ["subject", "body"], "additionalProperties": False}, create_rfi, writes=True),
    ]
    system = ("You are a construction project copilot. Cite sentence ids from search_docs for any "
              "claim about the documents. Use query_warehouse for numbers. If you lack the data, say so.")
    return Agent(ClaudePlanner(), tools, RunStore(str(STATE / "runs.db")), audit, system)


def main():
    ap = argparse.ArgumentParser(prog="copilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--live", action="store_true")
    s = sub.add_parser("sql"); s.add_argument("text"); s.add_argument("--raw", action="store_true")
    g = sub.add_parser("agent"); g.add_argument("task")
    sub.add_parser("approvals")
    p = sub.add_parser("approve"); p.add_argument("run"); p.add_argument("--by", required=True)
    p.add_argument("--reject", action="store_true"); p.add_argument("--note", default="")
    args = ap.parse_args()

    if args.cmd == "ask":
        ans = (ClaudeCitationsAnswerer if args.live else ExtractiveAnswerer)(index()).answer(args.question)
        print(json.dumps(ans.__dict__, indent=2))
    elif args.cmd == "sql":
        STATE.mkdir(exist_ok=True)
        wh = DuckDBWarehouse(str(ROOT / "data" / "warehouse.duckdb"))
        gen = (lambda system, messages: args.text) if args.raw else claude_generate()
        out = Nl2Sql(wh, AuditLog(STATE / "audit.jsonl"), gen).ask(args.text, user="cli")
        print(json.dumps({"ok": out.ok, "sql": out.sql, "error": out.error,
                          "columns": out.result.columns if out.result else None,
                          "rows": out.result.rows[:20] if out.result else None}, indent=2, default=str))
    elif args.cmd == "agent":
        print(json.dumps(build_agent().start(args.task, user="cli"), indent=2, default=str))
    elif args.cmd == "approvals":
        print(json.dumps(RunStore(str(STATE / "runs.db")).pending(), indent=2))
    elif args.cmd == "approve":
        print(json.dumps(build_agent().resume(args.run, not args.reject, args.by, args.note), indent=2, default=str))


if __name__ == "__main__":
    main()
