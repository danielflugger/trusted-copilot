"""Load markdown specs/records and split them into addressable citation units.

Every sentence gets a stable id ``<doc>:<section>:<n>`` so an answer can cite the
exact sentence instead of a multi-page blob. Chunkers decide what the *citable
unit* is; the eval harness compares them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SENT_SPLIT = re.compile(r"(?<!\bNo\.)(?<=[.;])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class Sentence:
    sid: str
    doc: str
    doc_title: str
    section: str
    text: str


@dataclass
class Chunk:
    cid: str
    doc: str
    text: str            # text shown to the model / cited
    index_text: str      # text the retriever indexes (may add headings)
    sids: list[str] = field(default_factory=list)


def load_sentences(doc_dir: str | Path) -> list[Sentence]:
    out: list[Sentence] = []
    for path in sorted(Path(doc_dir).glob("*.md")):
        doc = path.stem
        title, section, n = doc, "0", 0
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("# "):
                title = line[2:].strip()
                continue
            if line.startswith("## "):
                section = line[3:].strip()
                n = 0
                continue
            for sent in _SENT_SPLIT.split(line):
                sent = sent.strip()
                if not sent:
                    continue
                n += 1
                sec_key = section.split(" ")[0] if section[0].isdigit() else _slug(section)
                out.append(Sentence(f"{doc}:{sec_key}:{n}", doc, title, section, sent))
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# ---------------------------------------------------------------- chunkers
def chunk_sentence(sents: list[Sentence], with_context: bool = True) -> list[Chunk]:
    """One chunk per sentence. With context, headings are indexed but not cited."""
    chunks = []
    for s in sents:
        idx = f"{s.doc_title} | {s.section} | {s.text}" if with_context else s.text
        chunks.append(Chunk(s.sid, s.doc, s.text, idx, [s.sid]))
    return chunks


def chunk_fixed(sents: list[Sentence], max_chars: int = 600) -> list[Chunk]:
    """Naive fixed-size windows that ignore document structure (baseline)."""
    chunks: list[Chunk] = []
    by_doc: dict[str, list[Sentence]] = {}
    for s in sents:
        by_doc.setdefault(s.doc, []).append(s)
    for doc, ss in by_doc.items():
        buf: list[Sentence] = []
        size = 0
        for s in ss:
            if buf and size + len(s.text) > max_chars:
                chunks.append(_mk(doc, len(chunks), buf))
                buf, size = [], 0
            buf.append(s)
            size += len(s.text) + 1
        if buf:
            chunks.append(_mk(doc, len(chunks), buf))
    return chunks


def chunk_document(sents: list[Sentence]) -> list[Chunk]:
    """Whole document as one chunk: the 'vague 3-page blob' baseline."""
    by_doc: dict[str, list[Sentence]] = {}
    for s in sents:
        by_doc.setdefault(s.doc, []).append(s)
    return [_mk(doc, i, ss) for i, (doc, ss) in enumerate(by_doc.items())]


def _mk(doc: str, i: int, ss: list[Sentence]) -> Chunk:
    text = " ".join(s.text for s in ss)
    return Chunk(f"{doc}#{i}", doc, text, f"{ss[0].doc_title} | {text}", [s.sid for s in ss])


def section_key(sid: str) -> str:
    """'doc:3.1:2' -> 'doc:3.1'"""
    return sid.rsplit(":", 1)[0]


CHUNKERS = {
    "sentence+context": lambda s: chunk_sentence(s, True),
    "sentence": lambda s: chunk_sentence(s, False),
    "fixed-600": chunk_fixed,
    "document": chunk_document,
}
