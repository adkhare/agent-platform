"""Tiny append-only JSONL stores. Enough for a laptop; swap for a real store later."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from aiplat.common.settings import DATA_DIR


class JsonlLog:
    def __init__(self, name: str) -> None:
        self.path: Path = DATA_DIR / name
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        record = {"ts": round(time.time(), 3), **record}
        line = json.dumps(record, default=str)
        with self._lock:
            with self.path.open("a") as f:
                f.write(line + "\n")
        return record

    def read(self) -> Iterable[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self.read())[-limit:]


def shape(value: Any) -> Any:
    """Describe a value without revealing it: types and sizes only.

    Audit and trace logs record this instead of raw arguments, so a customer
    name or an email address typed into a tool call never lands in a log.
    """
    if isinstance(value, dict):
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return f"list[{len(value)}]"
    if isinstance(value, str):
        return f"str[{len(value)}]"
    if value is None:
        return "null"
    return type(value).__name__
