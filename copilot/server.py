"""Minimal HTTP API for Cloud Run (stdlib only).

  POST /ask        {"question": "...", "live": false}
  POST /sql        {"sql": "..."}                      guarded, read-only
  POST /agent      {"task": "...", "user": "..."}      live (Claude)
  GET  /approvals
  POST /approve    {"run": "...", "by": "...", "reject": false, "note": ""}

Auth: when COPILOT_API_TOKEN is set, every route except /healthz needs
`Authorization: Bearer <token>`. In production also keep Cloud Run's IAM
(roles/run.invoker) or IAP in front of it. Bodies over 64 KB are refused.
"""
from __future__ import annotations

import hmac
import json
import os
from wsgiref.simple_server import make_server

from .agent import RunStore
from .answer import ClaudeCitationsAnswerer, ExtractiveAnswerer
from .audit import AuditLog
from .cli import ROOT, STATE, build_agent, index
from .nl2sql import Nl2Sql
from .warehouse import DuckDBWarehouse

_IDX = index()
MAX_BODY = 64 * 1024


def _authorized(environ) -> bool:
    token = os.environ.get("COPILOT_API_TOKEN")
    if not token:
        return True
    got = environ.get("HTTP_AUTHORIZATION", "").removeprefix("Bearer ").strip()
    return hmac.compare_digest(got.encode(), token.encode())


def _wh():
    return DuckDBWarehouse(str(ROOT / "data" / "warehouse.duckdb"))


def app(environ, start_response):
    method, path = environ["REQUEST_METHOD"], environ.get("PATH_INFO", "/")
    try:
        size = int(environ.get("CONTENT_LENGTH") or 0)
        if path != "/healthz" and not _authorized(environ):
            out, code = {"error": "unauthorized"}, 401
        elif size > MAX_BODY:
            out, code = {"error": "request body too large"}, 413
        else:
            out, code = _route(method, path, json.loads(environ["wsgi.input"].read(size) or b"{}") if size else {})
    except (KeyError, ValueError, TypeError) as e:
        out, code = {"error": f"bad request: {e}"}, 400
    data = json.dumps(out, default=str).encode()
    start_response(f"{code} {'OK' if code < 400 else 'ERROR'}",
                   [("content-type", "application/json"), ("content-length", str(len(data)))])
    return [data]


def _route(method: str, path: str, body: dict):
    if method == "GET" and path == "/healthz":
        out, code = {"ok": True}, 200
    elif method == "POST" and path == "/ask":
        ans = (ClaudeCitationsAnswerer if body.get("live") else ExtractiveAnswerer)(_IDX).answer(body["question"])
        out, code = ans.__dict__, 200
    elif method == "POST" and path == "/sql":
        STATE.mkdir(exist_ok=True)
        r = Nl2Sql(_wh(), AuditLog(STATE / "audit.jsonl"), lambda s, m: body["sql"]).ask(body["sql"], user=body.get("user", "api"))
        out = {"ok": r.ok, "sql": r.sql, "error": r.error,
               "columns": r.result.columns if r.result else None, "rows": r.result.rows[:200] if r.result else None}
        code = 200 if r.ok else 422
    elif method == "POST" and path == "/agent":
        out, code = build_agent().start(body["task"], user=body.get("user", "api")), 200
    elif method == "GET" and path == "/approvals":
        out, code = RunStore(str(STATE / "runs.db")).pending(), 200
    elif method == "POST" and path == "/approve":
        out = build_agent().resume(body["run"], not body.get("reject"), body["by"], body.get("note", ""))
        code = 200
    else:
        out, code = {"error": "not found"}, 404
    return out, code


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"listening on :{port}")
    make_server("", port, app).serve_forever()
