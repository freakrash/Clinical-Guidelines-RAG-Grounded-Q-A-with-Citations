"""Offline tests for the retrieval evaluation: a stub retriever stands in for
FAISS and the embedding model, and no API client may be created."""
import sys
import unittest
from unittest import mock

from src.evaluate import score
from src.rag import ClinicalRAG, Hit


def hit(source, page):
    return Hit("text", source, page, 0.5)


RESULTS = {
    "q1": [hit("a.pdf", 1), hit("a.pdf", 2)],          # relevant at rank 1
    "q2": [hit("b.pdf", 9), hit("a.pdf", 3), hit("b.pdf", 4)],  # relevant at rank 3
    "q3": [hit("c.pdf", 5)],                           # relevant page not retrieved
}
EVAL_SET = [
    {"question": "q1", "relevant": [{"source": "a.pdf", "page": 1}]},
    {"question": "q2", "relevant": [{"source": "b.pdf", "page": 4}, {"source": "a.pdf", "page": 3}]},
    {"question": "q3", "relevant": [{"source": "c.pdf", "page": 6}]},
]


def retrieve(question, k):
    return RESULTS[question][:k]


class ScoreTests(unittest.TestCase):
    def test_recall_and_mrr_on_a_hand_worked_set(self):
        # q1 rank 1, q2 first relevant at rank 2, q3 missed.
        result = score(EVAL_SET, retrieve, k=6)
        self.assertEqual(result["questions"], 3)
        self.assertAlmostEqual(result["recall_at_k"], 2 / 3)
        self.assertAlmostEqual(result["mrr"], (1 + 1 / 2 + 0) / 3)

    def test_k_cuts_the_ranking_before_scoring(self):
        result = score(EVAL_SET, retrieve, k=1)
        self.assertAlmostEqual(result["recall_at_k"], 1 / 3)
        self.assertAlmostEqual(result["mrr"], 1 / 3)

    def test_an_empty_eval_set_is_refused(self):
        with self.assertRaises(ValueError):
            score([], retrieve, k=6)

    def test_an_item_without_relevant_pages_is_refused(self):
        with self.assertRaises(ValueError):
            score([{"question": "q1", "relevant": []}], retrieve, k=6)


class NoApiClientForRetrievalTests(unittest.TestCase):
    def test_retrieval_works_without_the_anthropic_package(self):
        # A None entry in sys.modules makes `import anthropic` raise ImportError.
        with mock.patch.dict(sys.modules, {"anthropic": None}):
            rag = ClinicalRAG(retriever=retrieve)
            self.assertEqual(rag.retrieve("q1", 1), RESULTS["q1"][:1])

    def test_the_no_evidence_refusal_needs_no_client_either(self):
        with mock.patch.dict(sys.modules, {"anthropic": None}):
            rag = ClinicalRAG(retriever=lambda question, k: [])
            self.assertEqual(rag.answer("anything")["sources"], [])


if __name__ == "__main__":
    unittest.main()
