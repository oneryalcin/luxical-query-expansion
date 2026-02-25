#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from luxical_qe import LuxicalQueryExpander


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    k = (len(vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[f]
    return vals[f] * (c - k) + vals[c] * (k - f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries-json", default=str(Path(__file__).resolve().parents[1] / "data" / "queries_eval_finance_esg.json"))
    ap.add_argument("--prior-file", default=str(Path(__file__).resolve().parents[1] / "data" / "finance_priors_v2.tsv"))
    ap.add_argument("--policy", default="combined", choices=["baseline", "agreement", "intent", "combined", "conservative"])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-candidates", type=int, default=30000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "latency_benchmark.json"))
    args = ap.parse_args()

    with open(args.queries_json) as f:
        queries = [x["query"] for x in json.load(f)]

    t0 = time.perf_counter()
    expander = LuxicalQueryExpander(prior_file=args.prior_file, max_candidates=args.max_candidates)
    t1 = time.perf_counter()

    warm_times = []
    for _ in range(args.repeats):
        s = time.perf_counter()
        _ = expander.expand(queries, top_k=args.top_k, policy=args.policy)
        e = time.perf_counter()
        warm_times.append((e - s) * 1000.0)

    per_query = [x / len(queries) for x in warm_times]
    warm_times_sorted = sorted(warm_times)
    per_query_sorted = sorted(per_query)

    out = {
        "policy": args.policy,
        "num_queries": len(queries),
        "cold_start_ms": (t1 - t0) * 1000.0,
        "batch_ms": {
            "mean": statistics.mean(warm_times),
            "p50": percentile(warm_times_sorted, 0.50),
            "p95": percentile(warm_times_sorted, 0.95),
            "min": min(warm_times),
            "max": max(warm_times),
        },
        "per_query_ms": {
            "mean": statistics.mean(per_query),
            "p50": percentile(per_query_sorted, 0.50),
            "p95": percentile(per_query_sorted, 0.95),
            "min": min(per_query),
            "max": max(per_query),
        },
    }

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
