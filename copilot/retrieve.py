"""BM25 retriever (no external services) with light normalization.

Kept dependency-free on purpose: the same index runs in CI, on a laptop, or in a
Cloud Run job. Swap in a vector index behind the same ``search`` signature.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = set("""a an and are as at be by for from in into is it of on or per shall
should the their this to was were will with what which who how when does do
must any all than that these those there be been being may can where why
much many long often far fast quickly soon need needed has have had did goes go
used use get got under""".split())
_SYNONYMS = {
    "strength": "psi", "compressive": "psi", "temp": "temperature",
    "warranties": "warranty", "guarantee": "warranty", "w/c": "water-cement",
    "rfi": "rfis", "turnaround": "respond", "respond": "respond",
}


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text.lower().replace("-", " ")):
        if t in _STOP:
            continue
        t = _SYNONYMS.get(t, t)
        toks.append(stem(t))
    return toks


def stem(t: str) -> str:
    """Tiny suffix stripper: enough to match cure/cured/curing, thick/thickness."""
    if t[0].isdigit():
        return t
    for suf in ("ness", "ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf) and not t.endswith("ss"):
            t = t[: -len(suf)]
            break
    if len(t) > 4 and t.endswith("e"):
        t = t[:-1]
    return t


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.6):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.index_text)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            for t in q:
                tf = d.get(t)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [Hit(self.chunks[i], s) for s, i in scores[:k]]

    def coverage(self, query: str, chunk: Chunk) -> float:
        """Share of the query's IDF mass found in the chunk (0..1)."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        have = set(tokenize(chunk.index_text))
        # Terms the corpus has never seen are the strongest sign the answer is not here.
        unseen = max(self.idf.values(), default=1.0)
        tot = sum(self.idf.get(t, unseen) for t in q) or 1.0
        return sum(self.idf.get(t, unseen) for t in q & have) / tot


class Hierarchical:
    """Two-level retrieval: score sections first, then sentences inside them.

    A sentence's final score blends its own BM25 score with its section's, both
    normalized to the best hit. Sentences inherit evidence from their section, so
    "How thick is the membrane?" finds the materials paragraph even when the
    sentence itself never says "thick". Citations stay at sentence level.
    """

    def __init__(self, sentence_chunks: list[Chunk], section_of: dict[str, str], beta: float = 0.5):
        self.sent = BM25(sentence_chunks)
        self.chunks = sentence_chunks
        self.section_of = section_of           # sentence chunk id -> section key
        groups: dict[str, list[Chunk]] = {}
        for c in sentence_chunks:
            groups.setdefault(section_of[c.cid], []).append(c)
        self.sections = BM25([Chunk(k, cs[0].doc, " ".join(c.text for c in cs),
                                    " ".join(c.index_text for c in cs), [c.cid for c in cs])
                              for k, cs in groups.items()])
        self.beta = beta
        self.idf = self.sent.idf

    def search(self, query: str, k: int = 5) -> list[Hit]:
        sec = {h.chunk.cid: h.score for h in self.sections.search(query, 8)}
        hits = self.sent.search(query, 40)
        if not hits:
            return []
        top_s = hits[0].score or 1.0
        top_sec = max(sec.values(), default=1.0) or 1.0
        out = [Hit(h.chunk, h.score / top_s + self.beta * sec.get(self.section_of[h.chunk.cid], 0.0) / top_sec)
               for h in hits]
        out.sort(key=lambda h: h.score, reverse=True)
        return out[:k]

    def coverage(self, query: str, chunk: Chunk) -> float:
        return self.sent.coverage(query, chunk)
