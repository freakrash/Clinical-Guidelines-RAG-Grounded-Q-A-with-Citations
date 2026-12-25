"""Retrieval evaluation: recall@k and MRR against a hand-labeled question set.

Only retrieval is measured: no answer is generated, so no API key is needed.

Create eval_set.json like:
[
  {"question": "First-line therapy for stage 2 hypertension?",
   "relevant": [{"source": "jnc8.pdf", "page": 12}]}
]

Usage:
    python -m src.evaluate --index ./index --eval-set eval_set.json
"""

import argparse
import json


def score(eval_set: list[dict], retrieve, k: int) -> dict:
    """Recall@k and MRR of `retrieve(question, k)` over a labelled set.

    A question counts as a hit when any of its relevant (source, page) pairs is
    among the top k results; its reciprocal rank is 1 / rank of the first such
    result, or 0 when none is retrieved.
    """
    if not eval_set:
        raise ValueError("the eval set is empty")
    hits_at_k, reciprocal_ranks = 0, []
    for item in eval_set:
        relevant = {(r["source"], r["page"]) for r in item["relevant"]}
        if not relevant:
            raise ValueError(f"no relevant pages listed for: {item['question']!r}")
        results = retrieve(item["question"], k)[:k]
        rank = next((i + 1 for i, h in enumerate(results)
                     if (h.source, h.page) in relevant), None)
        if rank is not None:
            hits_at_k += 1
        reciprocal_ranks.append(0.0 if rank is None else 1 / rank)
    n = len(eval_set)
    return {"questions": n, "recall_at_k": hits_at_k / n, "mrr": sum(reciprocal_ranks) / n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index")
    p.add_argument("--eval-set", required=True)
    p.add_argument("--k", type=int, default=6)
    args = p.parse_args()

    from .rag import ClinicalRAG

    rag = ClinicalRAG(args.index)
    with open(args.eval_set) as f:
        eval_set = json.load(f)

    result = score(eval_set, rag.retrieve, args.k)
    print(f"Questions: {result['questions']}")
    print(f"Recall@{args.k}: {result['recall_at_k']:.3f}")
    print(f"MRR: {result['mrr']:.3f}")


if __name__ == "__main__":
    main()
