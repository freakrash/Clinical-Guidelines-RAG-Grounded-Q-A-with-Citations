# Clinical Guidelines RAG — Grounded Q&A with Citations

Retrieval-augmented generation over clinical guideline PDFs (e.g., WHO, NICE, AHA). Every answer is grounded in retrieved excerpts and cited to source and page — the model is instructed to refuse rather than guess when evidence is missing.

Example interaction (illustrative — regenerate with your own guideline set):

**Question:** *"What is the first-line pharmacological therapy for stage 2 hypertension?"*

**Answer:** Thiazide-type diuretics, CCBs, ACE inhibitors, or ARBs are recommended as initial therapy; stage 2 typically warrants two first-line agents from different classes [aha-hypertension-2017.pdf, p. 42]. *For clinical decision support only — verify against the full guideline.*

## Why this design matters for medical use

- **Page-level citations** — clinicians can verify every claim against the source PDF
- **Refusal over hallucination** — if retrieval returns no excerpt, the code returns a fixed refusal without calling the model; otherwise the system prompt forbids answering beyond the retrieved evidence
- **Citation check** — every `[source, p. N]` in the answer is compared with the pages that were actually retrieved, and citations to any other page are returned as `unsupported_citations` and printed as a warning
- **Conflict surfacing** — flags when guidelines disagree instead of silently picking one
- **Measurable retrieval quality** — recall@k and MRR evaluation against a labeled question set

## Stack

Sentence-Transformers embeddings (all-MiniLM-L6-v2) → FAISS cosine index → Claude for grounded synthesis. Sentence-boundary chunking with overlap, page-level metadata carried through the pipeline.

## Usage

```bash
pip install -r requirements.txt

# 1. Build the index from a folder of guideline PDFs
python -m src.ingest --docs ./guidelines --index ./index

# 2. Ask a question (needs an API key)
export ANTHROPIC_API_KEY=sk-...
python -m src.rag --index ./index --question "First-line therapy for stage 2 hypertension?"

# 3. Evaluate retrieval on a labeled set (no API key needed)
python -m src.evaluate --index ./index --eval-set eval_set.json
```

## Evaluating retrieval

`src/evaluate.py` measures only the retrieval step: whether the guideline pages that answer a question are among the `k` excerpts passed to the model. It generates no answers, makes no API call and needs no key. It does not judge whether an answer is correct or well cited.

You write the labelled set yourself, one entry per question, listing every page that holds the answer:

```json
[
  {"question": "First-line therapy for stage 2 hypertension?",
   "relevant": [{"source": "aha-hypertension-2017.pdf", "page": 42}]}
]
```

`source` is the PDF file name and `page` is the page's position in the PDF counted from 1, as `src.ingest` stores it. This can differ from the number printed on the page when a guideline has front matter. For each question the script takes the top `k` results (`--k`, default 6, the same default the answer step uses) and prints:

- **Recall@k**: the share of questions with at least one relevant page in the top `k`.
- **MRR**: the mean of 1 / rank of the first relevant page, counting 0 when none is retrieved. 1.0 means the relevant page always came first.

An empty set, or a question with no relevant pages listed, is refused rather than scored. No labelled set or scores ship with this repo: the numbers depend on the guidelines you index and the questions you write.

## Tests

```bash
python -m unittest discover -s tests -v
```

The 13 tests in `tests/` use a stub retriever and a stub API client, so they need no API key, no index, no network and no installed packages. They check:

- that each excerpt is labelled `[source, p. N] (relevance x.xx)` and the model receives exactly that context;
- that citations are read back from an answer;
- that an answer citing a page that was not retrieved is flagged, and one citing only retrieved pages is not;
- that a question with no retrieved excerpt gets the fixed refusal and the model is never called;
- recall@k and MRR on a small hand-worked set, including the cut at `k`, and that an empty set is refused;
- that retrieval and the no-evidence refusal work with the `anthropic` package unavailable, so evaluation never creates an API client.

They do not run FAISS or the embedding model, and they say nothing about retrieval quality on real guidelines, which `src/evaluate.py` measures on your labelled set. CI runs them on every push.

## Structure

```
src/
  ingest.py    # PDF → chunks → embeddings → FAISS
  rag.py       # Retrieval + cited answer generation
  evaluate.py  # recall@k, MRR
tests/
  test_rag.py       # citation format, citation check, no-evidence refusal (stubs, no API)
  test_evaluate.py  # recall@k and MRR, retrieval without an API client
```

## Notes

Decision-support demo on public guidelines — not a medical device; outputs must be verified by a qualified clinician.
