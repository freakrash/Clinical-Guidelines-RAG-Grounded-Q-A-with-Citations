"""Retrieval + grounded answer generation with page-level citations.

Usage:
    export ANTHROPIC_API_KEY=...
    python -m src.rag --index ./index --question "First-line therapy for stage 2 hypertension?"
"""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

SYSTEM_PROMPT = """You are a clinical evidence assistant. Answer ONLY from the provided guideline excerpts.
Rules:
- Cite every claim as [source, p. N].
- If the excerpts don't contain the answer, say so explicitly — never guess.
- Note guideline disagreements when excerpts conflict.
- End with: "For clinical decision support only — verify against the full guideline."
"""


@dataclass
class Hit:
    text: str
    source: str
    page: int
    score: float


# Returned without calling the model when retrieval finds nothing, so the
# refusal does not depend on the model following the system prompt.
NO_EVIDENCE_ANSWER = ("No guideline excerpt was retrieved for this question, so it cannot be "
                      "answered from the indexed guidelines.")

CITATION = re.compile(r"\[([^\[\],]+),\s*p\.\s*(\d+)\]")


def format_context(hits: list[Hit]) -> str:
    """Label every excerpt with the citation the model is told to use: [source, p. N]."""
    return "\n\n".join(f"[{h.source}, p. {h.page}] (relevance {h.score:.2f})\n{h.text}" for h in hits)


def cited_pages(text: str) -> set[tuple[str, int]]:
    """Every (source, page) cited in the form [source, p. N]."""
    return {(m.group(1).strip(), int(m.group(2))) for m in CITATION.finditer(text)}


class ClinicalRAG:
    """Retrieve guideline excerpts and ask the model for a cited answer.

    With `index_dir` it loads the FAISS index and the embedding model. The API
    client is created only when an answer is generated, so retrieval alone
    (src/evaluate.py) needs no API key. Tests pass `retriever` (a function of
    question and k returning Hits) and `client` instead, so nothing is
    downloaded and no API call is made.
    """

    def __init__(self, index_dir: str | None = None, *, retriever=None, client=None):
        self._retriever = retriever
        if retriever is None:
            import faiss
            from sentence_transformers import SentenceTransformer

            from .ingest import EMBED_MODEL

            idx = Path(index_dir)
            self.index = faiss.read_index(str(idx / "chunks.faiss"))
            self.records = json.load(open(idx / "records.json"))
            self.embedder = SentenceTransformer(EMBED_MODEL)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from anthropic import Anthropic
            self._client = Anthropic()
        return self._client

    def retrieve(self, question: str, k: int = 6) -> list[Hit]:
        if self._retriever is not None:
            return self._retriever(question, k)
        import numpy as np

        q = self.embedder.encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype=np.float32), k)
        return [
            Hit(self.records[i]["text"], self.records[i]["source"],
                self.records[i]["page"], float(s))
            for s, i in zip(scores[0], ids[0]) if i != -1
        ]

    def answer(self, question: str, k: int = 6) -> dict:
        hits = self.retrieve(question, k)
        if not hits:
            return {"answer": NO_EVIDENCE_ANSWER, "sources": [], "unsupported_citations": []}
        context = format_context(hits)
        msg = self.client.messages.create(
            model="claude-sonnet-5",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user",
                       "content": f"Guideline excerpts:\n\n{context}\n\nQuestion: {question}"}],
        )
        text = msg.content[0].text
        retrieved = {(h.source, h.page) for h in hits}
        # Citations to pages that were not among the excerpts the model was given.
        unsupported = sorted(cited_pages(text) - retrieved)
        return {"answer": text, "sources": hits, "unsupported_citations": unsupported}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index")
    p.add_argument("--question", required=True)
    p.add_argument("--k", type=int, default=6)
    args = p.parse_args()

    rag = ClinicalRAG(args.index)
    result = rag.answer(args.question, args.k)
    print(result["answer"])
    print("\n--- Retrieved sources ---")
    for h in result["sources"]:
        print(f"  {h.source} p.{h.page} (score {h.score:.2f})")
    if result["unsupported_citations"]:
        print("\nWARNING: the answer cites pages that were not retrieved:")
        for source, page in result["unsupported_citations"]:
            print(f"  {source} p.{page}")


if __name__ == "__main__":
    main()
