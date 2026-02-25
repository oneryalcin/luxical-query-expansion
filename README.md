# Luxical Query Expansion (Finance / Filings / ESG)

This repo packages a CPU-friendly query expansion system built on top of `datologyai/luxical-one` with domain priors mined from a large local corpus of filings and earnings transcripts.

## What This Does

Pipeline:
1. Load Luxical model from native artifact (`luxical_one_rc4.npz`)
2. Build candidate phrase vocabulary from model n-grams
3. Score candidate terms against query embedding
4. Re-rank with domain prior + lexical quality
5. Apply policy gates to prevent noisy expansions
6. Return expansion terms + calibrated `es_boost`

Core scoring signal per candidate:
- `sim`: calibrated semantic similarity (z-sigmoid over query-candidate scores)
- `prior`: domain prior weight from mined TF/DF/IDF lexicon
- `lex`: lexical quality penalty/bonus

Output includes:
- `term`, `raw`, `sim`, `prior`, `lex`, `final`, `es_boost`, `bucket`

## Policies

- `baseline`: minimal gating
- `agreement`: keep terms when 2/3 signals agree
- `intent`: query-intent bucket routing for priors
- `combined` (default): agreement + intent
- `conservative`: strict filtering + confidence fallback

## Why This Design

A single global formula overfits quickly. We use a policy layer inspired by ensemble systems:
- Agreement across independent weak signals
- Intent-specific prior routing
- Confidence-aware fallback for low-margin queries

This made results much more stable than pure similarity or pure priors.

## Repo Layout

- `src/luxical_qe/expander.py`: reusable expansion engine
- `scripts/run_expansion.py`: CLI to test expansions
- `scripts/mine_priors_v2.py`: prior miner from local corpus
- `data/finance_priors_v2.tsv`: mined prior table
- `data/queries_eval_finance_esg.json`: benchmark query set
- `benchmarks/policy_quality_benchmark.py`: quality benchmark
- `benchmarks/latency_benchmark.py`: latency benchmark
- `results/`: benchmark outputs

## Quickstart

```bash
cd /tmp/luxical-query-expansion
uv run --with luxical --with pyarrow --with huggingface_hub --with tokenizers -- \
python scripts/run_expansion.py \
  --queries "adjusted ebitda margin guidance" "capital allocation buyback dividend" \
  --policy combined --top-k 8
```

## Benchmarks

### 1) Expansion Quality (weak-label benchmark)

```bash
uv run --with luxical --with pyarrow --with huggingface_hub --with tokenizers -- \
python benchmarks/policy_quality_benchmark.py
```

Produces `results/quality_benchmark.json`.

Metrics:
- `precision`: avg relevant expansion fraction
- `hit_rate`: queries with >=1 relevant expansion
- `avg_terms`: average number of returned terms
- `bad_top1`: fraction of queries with irrelevant top expansion

### 2) Latency (CPU, warm process)

```bash
uv run --with luxical --with pyarrow --with huggingface_hub --with tokenizers -- \
python benchmarks/latency_benchmark.py --policy combined --repeats 5
```

Produces `results/latency_benchmark.json` with:
- cold start latency
- batch p50/p95 latency (for eval query set)
- per-query p50/p95 latency

Current measured snapshot:
- Warm latency: ~`15-17 ms/query` (CPU, 12-query batch benchmark)
- Cold start: ~`10.5s` (model + candidates load)

## Production Notes

- Keep expander process warm to amortize model/candidate load cost.
- Use `combined` by default; `conservative` for high-precision endpoints.
- Re-mine priors from fresh corpus snapshots to avoid drift.
- A/B test expansion vs no-expansion before full rollout.

See `docs/DEPLOYMENT.md` for operational guidance.
See `docs/BENCHMARKS.md` for interpreted benchmark results.

## Data Availability

- Priors are released as derived artifacts (for example `data/finance_priors_v2.tsv`).
- Full raw-data reproducibility is limited by data access to the underlying local corpus.
- Public reproducibility artifacts are mirrored via the Hugging Face dataset package for this project.
