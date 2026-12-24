"""Offline tests: a stub retriever and a stub client replace FAISS, the
embedding model and the API, so no key, network or model download is needed."""
import unittest
from types import SimpleNamespace

from src.rag import NO_EVIDENCE_ANSWER, ClinicalRAG, Hit, cited_pages, format_context

HITS = [Hit("Use a thiazide or a CCB.", "aha-2017.pdf", 42, 0.81),
        Hit("Two agents for stage 2.", "nice-ng136.pdf", 7, 0.64)]


class StubClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=self.reply)])


def rag_with(hits, reply="unused"):
    client = StubClient(reply)
    return ClinicalRAG(retriever=lambda question, k: hits[:k], client=client), client


class CitationFormatTests(unittest.TestCase):
    def test_each_excerpt_is_labelled_with_source_and_page(self):
        context = format_context(HITS)
        self.assertEqual(context.split("\n\n")[0],
                         "[aha-2017.pdf, p. 42] (relevance 0.81)\nUse a thiazide or a CCB.")
        self.assertIn("[nice-ng136.pdf, p. 7] (relevance 0.64)", context)

    def test_cited_pages_are_read_from_the_answer(self):
        text = "Thiazides [aha-2017.pdf, p. 42]; two agents [nice-ng136.pdf, p. 7] [aha-2017.pdf, p.42]."
        self.assertEqual(cited_pages(text), {("aha-2017.pdf", 42), ("nice-ng136.pdf", 7)})

    def test_the_context_sent_to_the_model_uses_the_same_labels(self):
        rag, client = rag_with(HITS, reply="ok [aha-2017.pdf, p. 42]")
        rag.answer("first-line therapy?")
        sent = client.calls[0]["messages"][0]["content"]
        self.assertIn(format_context(HITS), sent)
        self.assertTrue(sent.endswith("Question: first-line therapy?"))


class GroundingTests(unittest.TestCase):
    def test_no_retrieved_excerpt_means_refusal_without_calling_the_model(self):
        rag, client = rag_with([])
        result = rag.answer("anything")
        self.assertEqual(result["answer"], NO_EVIDENCE_ANSWER)
        self.assertEqual(result["sources"], [])
        self.assertEqual(client.calls, [])

    def test_citations_to_pages_that_were_not_retrieved_are_flagged(self):
        reply = "Thiazide [aha-2017.pdf, p. 42]; beta blocker [esc-2024.pdf, p. 3]; [aha-2017.pdf, p. 43]."
        rag, _ = rag_with(HITS, reply=reply)
        result = rag.answer("q")
        self.assertEqual(result["unsupported_citations"],
                         [("aha-2017.pdf", 43), ("esc-2024.pdf", 3)])

    def test_an_answer_citing_only_retrieved_pages_has_no_flags(self):
        rag, _ = rag_with(HITS, reply="Thiazide [aha-2017.pdf, p. 42], two agents [nice-ng136.pdf, p. 7].")
        self.assertEqual(rag.answer("q")["unsupported_citations"], [])

    def test_k_is_passed_to_the_retriever(self):
        seen = []
        rag = ClinicalRAG(retriever=lambda q, k: seen.append(k) or HITS, client=StubClient("x"))
        rag.answer("q", k=3)
        self.assertEqual(seen, [3])


if __name__ == "__main__":
    unittest.main()
