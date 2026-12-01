"""Price table shared by the LLM gateway (attribution) and the agent (cost per request)."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

import yaml

from aiplat.common.settings import CONFIG_DIR


def _expand(text: str) -> str:
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), text)


@lru_cache
def routes_config() -> dict[str, Any]:
    return yaml.safe_load(_expand((CONFIG_DIR / "routes.yaml").read_text()))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = routes_config()["prices"]
    p = prices.get(model) or prices["*"]
    return round((input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000, 6)


def estimate_tokens(text: str) -> int:
    """Rough count for providers that report no usage (about 4 characters per token)."""
    return max(1, len(text) // 4)
