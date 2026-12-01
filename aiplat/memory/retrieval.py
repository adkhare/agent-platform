"""Shared knowledge for agents: a small TF-IDF index over markdown files.

No vector database and no embedding model, so it runs anywhere. The interface
(`search(query, k) -> passages with a source`) is the part worth keeping; the
scoring behind it can be swapped for embeddings without touching the agent.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from how in is it of on or that the this to was what when with do does".split())


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    score: float


class KnowledgeIndex:
    def __init__(self, folder: Path) -> None:
        self.chunks: list[tuple[str, str, Counter]] = []
        for path in sorted(folder.glob("*.md")):
            for block in re.split(r"\n\s*\n", path.read_text()):
                block = block.strip()
                if block and not block.startswith("#"):
                    self.chunks.append((path.name, block, Counter(_tokens(block))))
        df: Counter = Counter()
        for _, _, tf in self.chunks:
            df.update(tf.keys())
        n = max(1, len(self.chunks))
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}

    def search(self, query: str, k: int = 3) -> list[Passage]:
        q = _tokens(query)
        scored = []
        for source, text, tf in self.chunks:
            norm = math.sqrt(sum(v * v for v in tf.values())) or 1.0
            score = sum(tf[w] * self.idf.get(w, 0.0) for w in q) / norm
            if score > 0:
                scored.append(Passage(source, text, round(score, 4)))
        return sorted(scored, key=lambda p: -p.score)[:k]
