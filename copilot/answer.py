"""Answer questions from retrieved units, with citations that must verify.

Two answerers share one contract:
* ``ExtractiveAnswerer`` - deterministic, offline; returns the best-supported unit
  verbatim or abstains. Used in CI and for the retrieval/chunking evals.
* ``ClaudeAnswerer`` - asks Claude for JSON {answer, citations, answerable} over
  the retrieved units only; every answer then goes through ``verify``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .corpus import Chunk
from .retrieve import BM25, Hit

_NUM = re.compile(r"\d[\d,./]*")
# Questions that ask for a quantity should be answered by a sentence that states one.
_QUANT_Q = re.compile(r"^(how (many|much|often|long|far|thick|fast|quickly|soon)|what (size|height|"
                      r"spacing|percentage|grade|pressure|tolerance|thickness|slump|strength|compressive)|"
                      r"at what|when)\b", re.I)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)   # chunk ids
    abstained: bool = False
    reason: str = ""


def verify(ans: Answer, context: dict[str, Chunk]) -> Answer:
    """Reject answers whose citations or numbers are not grounded in the context."""
    if ans.abstained:
        return ans
    if not ans.citations:
        return Answer("", [], True, "no citation")
    missing = [c for c in ans.citations if c not in context]
    if missing:
        return Answer("", [], True, f"cited ids not in context: {missing}")
    cited = " ".join(context[c].text for c in ans.citations)
    for n in _NUM.findall(ans.text):
        n = n.rstrip(".,")
        if n and n not in cited:
            return Answer("", [], True, f"number {n!r} not found in cited text")
    return ans


class ExtractiveAnswerer:
    def __init__(self, index: BM25, k: int = 5, min_coverage: float = 0.55):
        self.index, self.k, self.min_coverage = index, k, min_coverage

    def retrieve(self, q: str) -> list[Hit]:
        hits = self.index.search(q, self.k)
        if _QUANT_Q.search(q):  # answer-type prior, applied as a rerank of the top k
            for h in hits:
                if _NUM.search(h.chunk.text):
                    h.score *= 1.35
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def answer(self, q: str) -> Answer:
        hits = self.retrieve(q)
        if not hits:
            return Answer("", [], True, "no hits")
        top = hits[0].chunk
        cov = self.index.coverage(q, top)
        if cov < self.min_coverage:
            return Answer("", [], True, f"coverage {cov:.2f} below {self.min_coverage}")
        return verify(Answer(top.text, [top.cid]), {h.chunk.cid: h.chunk for h in hits})


SYSTEM = """You answer questions about construction documents using ONLY the numbered
context units provided. Cite the unit ids that directly state the answer; cite the
fewest units that fully support it. If the units do not state the answer, set
answerable to false and leave answer empty. Never infer values that are not written."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answerable", "answer", "citations"],
    "additionalProperties": False,
}


class ClaudeAnswerer(ExtractiveAnswerer):
    """Live mode. Needs Anthropic credentials (ANTHROPIC_API_KEY or `ant auth login`)."""

    def __init__(self, index: BM25, k: int = 8, model: str = "claude-opus-5-5", client=None):
        super().__init__(index, k)
        import anthropic
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def answer(self, q: str) -> Answer:
        hits = self.retrieve(q)
        ctx = {h.chunk.cid: h.chunk for h in hits}
        units = "\n".join(f"[{cid}] {c.text}" for cid, c in ctx.items())
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": f"Context units:\n{units}\n\nQuestion: {q}"}],
        )
        self.usage["input_tokens"] += msg.usage.input_tokens
        self.usage["output_tokens"] += msg.usage.output_tokens
        if msg.stop_reason == "refusal":
            return Answer("", [], True, "refusal")
        text = next((b.text for b in msg.content if b.type == "text"), "{}")
        data = json.loads(text)
        if not data.get("answerable"):
            return Answer("", [], True, "model abstained")
        return verify(Answer(data["answer"], data.get("citations", [])), ctx)
