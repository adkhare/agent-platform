"""Start (or stop) every service for local development.

    python scripts/dev.py            start all five services, Ctrl+C stops them
    python scripts/dev.py start -d   start in the background and return
    python scripts/dev.py stop       stop background services
    python scripts/dev.py status     show which ports answer
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aiplat.common import settings as s  # noqa: E402

PIDS = s.DATA_DIR / "dev.pids"
LOGS = s.DATA_DIR / "logs"

# Order matters: tool servers, then the gateways, then the agent that needs both.
SERVICES = [
    ("crm-mcp", "aiplat.mcp_servers.crm:app", s.CRM_PORT, "/mcp"),
    ("tickets-mcp", "aiplat.mcp_servers.tickets:app", s.TICKETS_PORT, "/mcp"),
    ("llm-gateway", "aiplat.llm_gateway.app:app", s.LLM_GATEWAY_PORT, "/health"),
    ("mcp-gateway", "aiplat.mcp_gateway.app:app", s.MCP_GATEWAY_PORT, "/health"),
    ("agent", "aiplat.agent.app:app", s.AGENT_PORT, "/health"),
]


def _up(port: int, path: str) -> bool:
    try:
        urllib.request.urlopen(f"http://{s.HOST}:{port}{path}", timeout=1)
        return True
    except urllib.error.HTTPError:
        return True  # the port answered; an MCP endpoint rejects a bare GET
    except Exception:
        return False


def start(detach: bool) -> list[subprocess.Popen]:
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    procs = []
    for name, target, port, path in SERVICES:
        if _up(port, path):
            print(f"  {name:12} already running on :{port}")
            continue
        log = (LOGS / f"{name}.log").open("w")
        p = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", target, "--host", s.HOST, "--port", str(port), "--log-level", "warning"],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=detach,
        )
        procs.append(p)
        for _ in range(100):
            if _up(port, path):
                break
            if p.poll() is not None:
                print(f"  {name:12} FAILED to start, see {LOGS / (name + '.log')}")
                break
            time.sleep(0.2)
        else:
            print(f"  {name:12} did not answer on :{port}, see {LOGS / (name + '.log')}")
            continue
        if p.poll() is None:
            print(f"  {name:12} http://{s.HOST}:{port}")
    PIDS.write_text("\n".join(str(p.pid) for p in procs))
    return procs


def stop() -> None:
    if not PIDS.exists():
        print("nothing to stop")
        return
    for pid in PIDS.read_text().split():
        try:
            os.kill(int(pid), signal.SIGTERM)
        except (ProcessLookupError, ValueError):
            pass
    PIDS.unlink()
    print("stopped")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    if cmd == "stop":
        return stop()
    if cmd == "status":
        for name, _, port, path in SERVICES:
            print(f"  {name:12} :{port}  {'up' if _up(port, path) else 'down'}")
        return
    detach = "-d" in sys.argv
    print("Starting services:")
    procs = start(detach)
    print(f"\nOpen the chat UI:  http://{s.HOST}:{s.AGENT_PORT}/\nLogs: {LOGS}")
    if detach:
        return
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        if PIDS.exists():
            PIDS.unlink()
        print("\nstopped")


if __name__ == "__main__":
    main()
