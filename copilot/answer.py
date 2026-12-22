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


CITE_SYSTEM = """Answer questions about construction documents using only the provided document.
Quote or closely paraphrase the sentences that state the answer, and keep the answer short.
If the document does not state the answer, reply with exactly NOT_IN_DOCUMENTS and nothing else."""


class ClaudeCitationsAnswerer(ExtractiveAnswerer):
    """Live mode using the Messages API's built-in citations.

    Retrieved sentences are sent as one custom-content document, one content block
    per sentence. Claude's citations come back as ``content_block_location`` ranges,
    which map straight back to sentence ids, so a citation can never point at text
    that wasn't retrieved. The answer then goes through the same ``verify`` check.
    """

    def __init__(self, index, k: int = 8, model: str = "claude-opus-5-5", client=None):
        super().__init__(index, k)
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def answer(self, q: str) -> Answer:
        hits = self.retrieve(q)
        if not hits:
            return Answer("", [], True, "no hits")
        ctx = {h.chunk.cid: h.chunk for h in hits}
        order = list(ctx)
        doc = {
            "type": "document",
            "source": {"type": "content", "content": [{"type": "text", "text": ctx[c].text} for c in order]},
            "title": "Retrieved project document sentences",
            "citations": {"enabled": True},
        }
        msg = self.client.messages.create(
            model=self.model, max_tokens=1024, system=CITE_SYSTEM,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": [doc, {"type": "text", "text": q}]}],
        )
        self.usage["input_tokens"] += msg.usage.input_tokens
        self.usage["output_tokens"] += msg.usage.output_tokens
        if msg.stop_reason == "refusal":
            return Answer("", [], True, "refusal")
        text, cites = "", []
        for b in msg.content:
            if getattr(b, "type", "") != "text":
                continue
            text += b.text
            for c in getattr(b, "citations", None) or []:
                if getattr(c, "type", "") == "content_block_location":
                    for i in range(c.start_block_index, c.end_block_index):
                        if 0 <= i < len(order) and order[i] not in cites:
                            cites.append(order[i])
        if "NOT_IN_DOCUMENTS" in text:
            return Answer("", [], True, "model abstained")
        return verify(Answer(text.strip(), cites), ctx)
