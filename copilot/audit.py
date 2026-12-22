"""Append-only, hash-chained JSONL audit log. Editing any line breaks the chain."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._prev = self._last_hash()

    def _last_hash(self) -> str:
        if not self.path.exists():
            return "0" * 64
        last = "0" * 64
        for line in self.path.read_text().splitlines():
            if line.strip():
                last = json.loads(line)["hash"]
        return last

    def write(self, event: str, **data) -> dict:
        rec = {"ts": time.time(), "event": event, **data, "prev": self._prev}
        body = json.dumps(rec, sort_keys=True, default=str)
        rec["hash"] = hashlib.sha256(body.encode()).hexdigest()
        with self.path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        self._prev = rec["hash"]
        return rec

    def verify(self) -> bool:
        prev = "0" * 64
        for line in self.path.read_text().splitlines():
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec["prev"] != prev:
                return False
            if hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest() != h:
                return False
            prev = h
        return True
