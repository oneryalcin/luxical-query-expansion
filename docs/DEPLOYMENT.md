# Deployment Notes

## Recommended Policy
- Default: `combined`
- High-precision endpoints: `conservative`

## Runtime Model
- Load `LuxicalQueryExpander` once per process (warm resident memory)
- Reuse cached candidate embeddings
- Run expansion per request with policy gating

## Production Guardrails
1. Max expansion terms: `top_k <= 10`
2. Min confidence margin for conservative mode: keep top-2 if margin low
3. Log each expansion with score components: `sim`, `prior`, `lex`, `final`
4. Add online A/B against no-expansion baseline

## OpenSearch Integration
For each expansion term, use `es_boost` from output:
```json
{"match": {"chunk_text": {"query": "operating margin", "boost": 4.2}}}
```

Keep original query terms with strongest boosts.

## Update Cycle
- Re-mine priors weekly/monthly from latest corpus
- Re-run quality + latency benchmarks before rollout
- Compare against previous benchmark artifacts in `results/`
