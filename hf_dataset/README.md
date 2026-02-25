---
pretty_name: Luxical Query Expansion Financial/ESG Dataset
tags:
- information-retrieval
- query-expansion
- finance
- esg
- benchmarking
- reproducibility
license: mit
language:
- en
size_categories:
- 100K<n<1M
---

# Luxical Query Expansion Financial/ESG Dataset (Preliminary)

This dataset package is designed to reproduce the experiments in this repository.

## Included Files
- `finance_priors_v2.tsv`: Mined term priors from local financial corpus.
- `queries_eval_finance_esg.json`: 12-query weak-label benchmark set.
- `quality_benchmark.json`: Policy quality benchmark outputs.
- `latency_benchmark_combined.json`: Combined-policy latency benchmark.
- `latency_benchmark_conservative.json`: Conservative-policy latency benchmark.
- `example_expansions_combined.txt`: Sample expansion outputs.

## Notes
This is a preliminary research artifact. Weak-label query benchmarks are provided for rapid iteration and should not be treated as a substitute for expert relevance judgments.

## Data Availability
Priors are released as derived artifacts. Full raw-data reproducibility is limited by data access to the underlying local corpus used for mining.
