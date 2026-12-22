"""Live answerers exercised against a fake Messages API client (no network, no key)."""
from types import SimpleNamespace as NS

from copilot.answer import ClaudeCitationsAnswerer
from copilot.corpus import CHUNKERS, Sentence
from copilot.retrieve import BM25

SENTS = [
    Sentence("spec:3.3:1", "spec", "Curing", "3.3 CURING", "Cure concrete for a minimum of 7 days."),
    Sentence("spec:3.3:2", "spec", "Curing", "3.3 CURING", "Curing compound is not permitted under adhered flooring."),
]


class FakeClient:
    def __init__(self, content, stop="end_turn"):
        self.sent = None
        self.messages = NS(create=self._create)
        self._content, self._stop = content, stop

    def _create(self, **kw):
        self.sent = kw
        return NS(content=self._content, stop_reason=self._stop, usage=NS(input_tokens=100, output_tokens=20))


def answerer(content, stop="end_turn"):
    client = FakeClient(content, stop)
    return ClaudeCitationsAnswerer(BM25(CHUNKERS["sentence+context"](SENTS)), client=client), client


def test_block_citations_map_back_to_sentence_ids():
    a, client = answerer([NS(type="text", text="Cure for at least 7 days.",
                             citations=[NS(type="content_block_location", start_block_index=0, end_block_index=1)])])
    ans = a.answer("How many days must concrete cure?")
    assert not ans.abstained
    doc = client.sent["messages"][0]["content"][0]
    first_block = doc["source"]["content"][0]["text"]
    assert ans.citations and ans.citations[0] in {s.sid for s in SENTS}
    assert next(s.text for s in SENTS if s.sid == ans.citations[0]) == first_block
    assert doc["citations"] == {"enabled": True}


def test_answer_with_ungrounded_number_is_withheld():
    a, _ = answerer([NS(type="text", text="Cure for 14 days.",
                        citations=[NS(type="content_block_location", start_block_index=0, end_block_index=1)])])
    assert a.answer("How many days must concrete cure?").abstained


def test_abstention_and_refusal():
    a, _ = answerer([NS(type="text", text="NOT_IN_DOCUMENTS", citations=None)])
    assert a.answer("What is the slab color?").abstained
    a, _ = answerer([], stop="refusal")
    assert a.answer("How many days must concrete cure?").abstained


def test_uncited_answer_is_withheld():
    a, _ = answerer([NS(type="text", text="Seven days.", citations=None)])
    assert a.answer("How many days must concrete cure?").abstained
