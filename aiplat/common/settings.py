"""One place for ports, URLs, paths and dev secrets.

Every value has a local default so `python scripts/dev.py` works with no setup.
A `.env` file in the project root overrides them.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

CONFIG_DIR = ROOT / "config"
KNOWLEDGE_DIR = ROOT / "knowledge"
UI_DIR = ROOT / "ui"
DATA_DIR = Path(os.environ.get("AIPLAT_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

HOST = "127.0.0.1"
AGENT_PORT = int(os.environ.get("AGENT_PORT", 8000))
LLM_GATEWAY_PORT = int(os.environ.get("LLM_GATEWAY_PORT", 8001))
MCP_GATEWAY_PORT = int(os.environ.get("MCP_GATEWAY_PORT", 8002))
CRM_PORT = int(os.environ.get("CRM_PORT", 8011))
TICKETS_PORT = int(os.environ.get("TICKETS_PORT", 8012))

LLM_GATEWAY_URL = os.environ.get("LLM_GATEWAY_URL", f"http://{HOST}:{LLM_GATEWAY_PORT}")
MCP_GATEWAY_URL = os.environ.get("MCP_GATEWAY_URL", f"http://{HOST}:{MCP_GATEWAY_PORT}/mcp")

# The agent service's own credentials (a non-human identity for each platform).
AGENT_ID = os.environ.get("AGENT_ID", "support-assistant")
AGENT_MCP_KEY = os.environ.get("AGENT_MCP_KEY", "dev-support-agent-key")
AGENT_LLM_KEY = os.environ.get("AGENT_LLM_KEY", "dev-support-llm-key")
AGENT_MODEL = os.environ.get("AGENT_MODEL", "default")

# Shared by the MCP gateway (signs) and the MCP servers (verify).
GATEWAY_SIGNING_SECRET = os.environ.get("GATEWAY_SIGNING_SECRET", "dev-signing-secret")

MAX_MODEL_CALLS_PER_RUN = int(os.environ.get("MAX_MODEL_CALLS_PER_RUN", 12))
MAX_TOOL_CALLS_PER_RUN = int(os.environ.get("MAX_TOOL_CALLS_PER_RUN", 20))
TOOL_TIMEOUT_SECONDS = float(os.environ.get("TOOL_TIMEOUT_SECONDS", 30))
MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", 8000))
