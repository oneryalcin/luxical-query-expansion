# Benchmarks (Current Snapshot)

Date: 2026-02-24

## Environment Notes
- CPU-only execution.
- Model and candidate embeddings are preloaded in-process for warm-latency measurement.
- Corpus priors from `data/finance_priors_v2.tsv`.
- Eval set: `data/queries_eval_finance_esg.json` (12 finance/filings/ESG-style queries).

## Quality Benchmark
Source: `results/quality_benchmark.json`

| Policy | Precision | Hit Rate | Avg Terms | Bad Top1 |
|---|---:|---:|---:|---:|
| baseline | 0.9063 | 0.9167 | 7.08 | 0.1667 |
| agreement | 0.8438 | 0.9167 | 6.67 | 0.2500 |
| intent | 0.8438 | 0.9167 | 7.25 | 0.1667 |
| combined | 0.8333 | 0.9167 | 6.67 | 0.1667 |
| conservative | 0.8646 | 0.9167 | 3.42 | 0.1667 |

Interpretation:
- `conservative` returns fewer expansions while keeping hit-rate high.
- `combined` gives a balanced output size and stable top-1 risk.
- `baseline` appears strong on this weak-label set; this likely reflects label/coarse scoring effects and should be validated with stronger relevance judgments.

## Latency Benchmark
Source: `results/latency_benchmark_combined.json`, `results/latency_benchmark_conservative.json`

### Combined Policy
- Cold start: `10472.68 ms`
- Batch (12 queries):
  - mean: `188.36 ms`
  - p50: `184.53 ms`
  - p95: `202.67 ms`
- Per query (warm):
  - mean: `15.70 ms`
  - p50: `15.38 ms`
  - p95: `16.89 ms`

### Conservative Policy
- Cold start: `10541.75 ms`
- Batch (12 queries):
  - mean: `193.09 ms`
  - p50: `195.25 ms`
  - p95: `195.53 ms`
- Per query (warm):
  - mean: `16.09 ms`
  - p50: `16.27 ms`
  - p95: `16.29 ms`

Interpretation:
- Warm expansion is ~`15-17 ms/query` on CPU for this setup.
- Cold start is ~`10.5s`; deploy as a warm resident service.

## Production Readiness Checklist
1. Replace weak labels with human-judged relevance for final offline selection.
2. Add online guardrail: no-expansion fallback when confidence margin is low.
3. Track click/retrieval delta by policy in A/B tests.
4. Recompute priors periodically and rerun both benchmarks before promotion.
