# Preliminary Paper Plan

## Working Title
CPU-Efficient Domain-Aware Query Expansion for Financial Retrieval with Luxical and Corpus-Mined Priors

## Objective
Document a practical, deployable query expansion system for filings/transcripts/ESG retrieval that:
1. uses Luxical as a CPU-friendly semantic engine,
2. augments it with corpus-mined domain priors,
3. applies policy-based reranking and calibration,
4. reports preliminary quality and latency benchmarks.

## Core Claims (Preliminary)
1. A pure semantic score or pure prior score is unstable for heterogeneous financial/ESG queries.
2. A policy layer combining semantic similarity, corpus priors, and lexical quality is more robust.
3. Warm-process CPU latency is suitable for online query expansion.
4. Domain priors mined from real corpus data improve control and interpretability.

## Paper Structure
1. Abstract
2. Introduction
3. Background and Related Work
4. Problem Formulation
5. Method
   - 5.1 Luxical semantic expansion
   - 5.2 Domain prior mining from corpus
   - 5.3 Score calibration
   - 5.4 Policy layer (baseline/agreement/intent/combined/conservative)
6. Experimental Setup
   - Data sources
   - Query benchmark set
   - Weak-label relevance protocol
   - Metrics
7. Results
   - Policy quality table
   - Latency table
   - Qualitative examples
8. Deployment Considerations
9. Limitations and Threats to Validity
10. Conclusion

## Key Equations to Include
- Calibrated semantic score via z-sigmoid
- Prior mining score from TF/DF/IDF with source-balance adjustment
- Final scoring equations per policy
- OpenSearch boost mapping

## Artifacts to Cite from Repo
- src/luxical_qe/expander.py
- scripts/mine_priors_v2.py
- benchmarks/policy_quality_benchmark.py
- benchmarks/latency_benchmark.py
- results/*.json

## Open Risks to State Explicitly
- Weak-label benchmark may overestimate quality.
- Prior table still has residual noise.
- Small benchmark query set.
- No full human relevance judgments yet.

## Iterative Drafting Plan
1. Create full v1 manuscript with complete methods + current benchmark numbers.
2. Add appendix with exact run commands and reproducibility details.
3. Mark all claims as preliminary and bounded by current protocol.
