#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from luxical_qe import LuxicalQueryExpander


@dataclass
class QueryLabel:
    query: str
    positives: set[str]
    negatives: set[str]


def _tokset(text: str) -> set[str]:
    import re

    return set(re.findall(r"[a-z]{3,}", text.lower()))


def weak_relevance(term: str, q: QueryLabel) -> int:
    toks = _tokset(term)
    if toks & q.negatives:
        return 0
    return 1 if (toks & q.positives) else 0


def run(labels: list[QueryLabel], policy: str, expander: LuxicalQueryExpander, top_k: int) -> dict[str, float]:
    results = expander.expand([q.query for q in labels], policy=policy, top_k=top_k)

    total_p = 0.0
    total_hit = 0
    total_n = 0
    bad_top1 = 0

    for q in labels:
        items = results[q.query]
        rels = [weak_relevance(it.term, q) for it in items]
        p = (sum(rels) / len(rels)) if rels else 0.0
        total_p += p
        total_hit += int(any(rels))
        total_n += len(items)
        if rels and rels[0] == 0:
            bad_top1 += 1

    n = len(labels)
    return {
        "precision": total_p / n,
        "hit_rate": total_hit / n,
        "avg_terms": total_n / n,
        "bad_top1": bad_top1 / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries-json", default=str(Path(__file__).resolve().parents[1] / "data" / "queries_eval_finance_esg.json"))
    ap.add_argument("--prior-file", default=str(Path(__file__).resolve().parents[1] / "data" / "finance_priors_v2.tsv"))
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-candidates", type=int, default=30000)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "quality_benchmark.json"))
    args = ap.parse_args()

    with open(args.queries_json) as f:
        raw = json.load(f)
    labels = [QueryLabel(x["query"], set(x["positives"]), set(x["negatives"])) for x in raw]

    expander = LuxicalQueryExpander(
        prior_file=args.prior_file,
        max_candidates=args.max_candidates,
    )

    modes = ["baseline", "agreement", "intent", "combined", "conservative"]
    out = {}
    for m in modes:
        out[m] = run(labels, m, expander, args.top_k)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
