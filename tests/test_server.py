import io
import json

import pytest

from copilot import server


def call(method, path, body=None, token=None):
    raw = json.dumps(body).encode() if body is not None else b""
    env = {"REQUEST_METHOD": method, "PATH_INFO": path, "CONTENT_LENGTH": str(len(raw)), "wsgi.input": io.BytesIO(raw)}
    if token:
        env["HTTP_AUTHORIZATION"] = f"Bearer {token}"
    status = {}
    out = server.app(env, lambda s, h: status.setdefault("s", s))
    return int(status["s"].split()[0]), json.loads(b"".join(out))


@pytest.fixture(autouse=True)
def tmp_state(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE", tmp_path)


def test_ask_and_guarded_sql():
    code, body = call("POST", "/ask", {"question": "What is the maximum free fall of concrete?"})
    assert code == 200 and "5 feet" in body["text"] and body["citations"]
    code, body = call("POST", "/sql", {"sql": "DROP TABLE rfis"})
    assert code == 422 and "DROP" in body["error"]


def test_token_auth_and_limits(monkeypatch):
    monkeypatch.setenv("COPILOT_API_TOKEN", "s3cret")
    assert call("POST", "/ask", {"question": "x"})[0] == 401
    assert call("POST", "/ask", {"question": "x"}, token="wrong")[0] == 401
    assert call("GET", "/healthz")[0] == 200
    assert call("POST", "/ask", {"question": "x" * 70000}, token="s3cret")[0] == 413
    assert call("POST", "/ask", {}, token="s3cret")[0] == 400
    assert call("GET", "/nope", token="s3cret")[0] == 404
