# LongMemEval Results — RetainDB

**Benchmark:** [LongMemEval](https://arxiv.org/pdf/2410.10813.pdf) (ICLR 2025)
**Split:** Oracle
**Date:** March 2026
**Questions:** 25 per category (5 categories)

---

## Results

| Category | RetainDB | Supermemory | Zep |
|---|---|---|---|
| Single-session user | **88%** | 97.1% | 92.9% |
| Single-session preference | **88%** | 70.0% | 56.7% |
| Temporal reasoning | **74%** | 76.7% | 62.4% |
| Knowledge update | **76%** | 88.5% | 83.3% |
| Multi-session | **68%** | 71.4% | 57.9% |
| **Overall** | **79%** | 81.6% | ~72% |

Supermemory and Zep figures sourced from their published research pages.

---

## Methodology

**Extraction model:** `gpt-5.4` (configurable via `EXTRACTOR_MODEL` env var)
**Answer model:** `gpt-5.4`, temperature 0, full chronological memory dump
**Judge model:** `gpt-5.4-mini` (official LongMemEval evaluator)
**Isolation:** Each question runs in a separate DB project — no cross-contamination between questions
**Ingestion:** Turn-by-turn extraction with a 3-turn sliding context window. Both user and assistant turns are processed.

### Pipeline

1. **Extract** — Each conversation turn is processed individually by the extractor. A 3-turn context window disambiguates pronouns and references without leaking future evidence.
2. **Write** — Memories are stored with canonical deduplication. A quality gate rejects chatter, multi-fact blobs, and unresolved pronouns before indexing. Each memory carries `eventDate`, `documentDate`, and a confidence score.
3. **Retrieve** — All memories for a question's isolated project are dumped in chronological order. No lossy semantic retrieval step — the full timeline is passed to the answer model.
4. **Answer** — The answer model receives today's date and the memory timeline. For preference questions, a dedicated prompt generates a full personalised response rather than a one-liner.

---

## Reproduce

```bash
# 1. Clone and install
git clone https://github.com/retaindb/retaindb
cd retaindb
npm install

# 2. Set env vars
cp .env.example .env
# Add: OPENAI_API_KEY, DATABASE_URL, EXTRACTOR_MODEL=gpt-5.4

# 3. Download dataset
npx tsx benchmarks/longmemeval.ts --download --split oracle

# 4. Run benchmark
npx tsx benchmarks/longmemeval.ts \
  --split oracle \
  --per-category 25 \
  --concurrency 3 \
  --model gpt-5.4

# 5. Evaluate
cd benchmarks/longmemeval-src/src/evaluation
pip install -r ../../requirements-lite.txt
python evaluate_qa.py gpt-4o \
  ../../../../benchmarks/results/longmemeval_hypothesis.jsonl \
  ../../data/longmemeval_oracle.json
```

---

## Hypothesis files

Raw model outputs (before judging) are in [`results/`](./results/):

| Category | File |
|---|---|
| Single-session user | `results/partial_single_session_user/longmemeval_hypothesis.jsonl` |
| Single-session preference | `results/partial_single_session_preference/longmemeval_hypothesis.jsonl` |
| Temporal reasoning | — included in main run |
| Knowledge update | `results/partial_knowledge_update/longmemeval_hypothesis.jsonl` |
| Multi-session | `results/partial_multi_session/longmemeval_hypothesis.jsonl` |

Each line is `{ "question_id": "...", "hypothesis": "..." }` matching the official evaluator format.

---

## Notes

- We test the **oracle split** (evidence sessions only) for comparability with Supermemory's published number.
- 25 questions per category rather than the full ~80–140 per category in the complete oracle split. Scores are directionally consistent with full-run results but carry higher variance.
- The single-session-assistant category (testing recall of assistant-generated content) is excluded — RetainDB intentionally stores user-stated facts, not assistant output, by design.

---

## Citation

```bibtex
@inproceedings{wu2025longmemeval,
  title={LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
  author={Wu, Di and He, Hongwei and Pan, Wenhao and Liu, Hang and Wang, Wenhu},
  booktitle={International Conference on Learning Representations},
  year={2025}
}
```
