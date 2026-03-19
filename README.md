# RetainDB Benchmark

Public benchmark results for [RetainDB](https://retaindb.com) — persistent memory infrastructure for AI agents.

## LongMemEval

[LongMemEval](https://arxiv.org/pdf/2410.10813.pdf) (ICLR 2025) is the academic standard for evaluating personal memory systems. It tests recall, reasoning, and personalisation across realistic multi-session conversations.

### Results

| Category | RetainDB | Supermemory | Zep |
|---|---|---|---|
| Single-session user | 88% | 97.1% | 92.9% |
| **Single-session preference** | **88%** | 70.0% | 56.7% |
| Temporal reasoning | 74% | 76.7% | 62.4% |
| Knowledge update | 76% | 88.5% | 83.3% |
| Multi-session | 68% | 71.4% | 57.9% |
| **Overall** | **79%** | 81.6% | ~72% |

> RetainDB holds **SOTA on preference recall** — 88% vs Supermemory's 70% (+18pp).

Supermemory and Zep figures sourced from their published research pages.
Full methodology and raw outputs in [`RESULTS.md`](./RESULTS.md).

---

## Reproduce

```bash
# 1. Clone RetainDB and install
git clone https://github.com/retaindb/retaindb
cd retaindb && npm install

# 2. Configure env
cp .env.example .env
# Set: OPENAI_API_KEY, DATABASE_URL

# 3. Download dataset
npx tsx benchmarks/longmemeval.ts --download --split oracle

# 4. Run
npx tsx benchmarks/longmemeval.ts \
  --split oracle --per-category 25 --concurrency 3 --model gpt-5.4

# 5. Evaluate
cd benchmarks/longmemeval-src/src/evaluation
pip install -r ../../requirements-lite.txt
python evaluate_qa.py gpt-4o \
  ../../../../benchmarks/results/longmemeval_hypothesis.jsonl \
  ../../data/longmemeval_oracle.json
```

Raw hypothesis files from our runs are in [`results/`](./results/).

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
