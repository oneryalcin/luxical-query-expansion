#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from luxical_qe import LuxicalQueryExpander


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--policy", default="combined", choices=["baseline", "intent", "combined", "conservative", "agreement"])
    ap.add_argument("--prior-file", default=str(Path(__file__).resolve().parents[1] / "data" / "finance_priors_v2.tsv"))
    ap.add_argument("--max-candidates", type=int, default=30000)
    ap.add_argument("--w-sim", type=float, default=0.70)
    ap.add_argument("--w-prior", type=float, default=0.20)
    ap.add_argument("--w-lex", type=float, default=0.10)
    args = ap.parse_args()

    expander = LuxicalQueryExpander(
        prior_file=args.prior_file,
        max_candidates=args.max_candidates,
    )
    results = expander.expand(
        queries=args.queries,
        top_k=args.top_k,
        policy=args.policy,
        w_sim=args.w_sim,
        w_prior=args.w_prior,
        w_lex=args.w_lex,
    )

    print(f"Policy: {args.policy}")
    print(f"Queries: {len(args.queries)}")
    print("---")
    for q, items in results.items():
        print(f"Query: {q}")
        if not items:
            print("  (no expansion terms passed policy filters)")
        for it in items:
            print(
                f"  - {it.term:<28} raw={it.raw:.4f} sim={it.sim:.4f} prior={it.prior:.4f} "
                f"lex={it.lex:.4f} final={it.final:.4f} es_boost={it.es_boost:.3f} bucket={it.bucket}"
            )
        print("---")


if __name__ == "__main__":
    main()
