#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z][a-z0-9]{2,}")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
    "not", "but", "all", "any", "can", "our", "their", "there", "been", "into", "about", "over", "under",
    "your", "you", "its", "than", "then", "them", "they", "also", "may", "will", "would", "could", "should",
    "just", "very", "much", "many", "more", "most", "less", "across", "after", "before", "during", "between",
    "inc", "llc", "ltd", "plc", "corp", "corporation", "company", "group", "limited", "holdings", "international",
    "section", "exhibit", "signature", "signatures", "officer", "chief", "principal", "accounting", "financial",
    "table", "contents", "index", "report", "reports", "form", "item", "page", "pages", "quarter", "year", "years",
    "operator", "question", "answer", "thanks", "thank", "joining", "conference", "call", "calls", "presentation",
}

DOC_NOISE_SNIPPETS = (
    "all rights reserved",
    "spglobal.com/marketintelligence",
    "copyright",
    "pursuant to the requirements of",
    "principal financial officer",
    "you may now disconnect",
    "conference has now concluded",
)

PHRASE_BLOCKLIST = {
    "forward looking",
    "looking statements",
    "all rights",
    "rights reserved",
    "table contents",
    "chief executive",
    "chief financial",
    "safe harbor",
    "operator instructions",
}

TERM_NOISE_WORDS = {
    "stroke",
    "width",
    "fill",
    "style",
    "svg",
    "chart",
    "charts",
    "slide",
    "slides",
    "operator",
    "conference",
    "transcript",
    "spglobal",
    "marketintelligence",
    "copyright",
    "reserved",
    "signature",
    "signatures",
    "exhibit",
}

DOMAIN_BUCKETS = {
    "profitability": {
        "ebitda", "ebit", "margin", "margins", "earnings", "profit", "profits", "income", "eps", "diluted",
        "operating", "gaap", "noninterest", "expense", "expenses",
    },
    "liquidity_leverage": {
        "cash", "liquidity", "debt", "leverage", "covenant", "refinancing", "maturity", "interest", "coverage",
        "capex", "free", "flow", "working", "capital", "net", "borrowings",
    },
    "guidance_outlook": {
        "guidance", "outlook", "forecast", "expect", "expects", "expected", "target", "targets", "assumption",
        "assumptions", "headwind", "tailwind",
    },
    "credit_risk": {
        "provision", "allowance", "charge", "chargeoff", "delinquency", "delinquencies", "default", "nonperforming",
        "loan", "loans", "npl", "losses", "write", "writeoff",
    },
    "banking_metrics": {
        "deposit", "deposits", "nim", "nII", "loan", "loans", "book", "yield", "spread", "originations",
        "balances", "balance", "account", "accounts",
    },
    "operations_growth": {
        "volume", "volumes", "backlog", "orders", "shipments", "pricing", "demand", "utilization", "occupancy",
        "same", "store", "comparable", "growth",
    },
    "corporate_actions": {
        "dividend", "buyback", "repurchase", "acquisition", "acquisitions", "merger", "spin", "restructuring",
        "guidance", "authorization",
    },
    "macro_fx": {
        "inflation", "rate", "rates", "currency", "foreign", "exchange", "fx", "recession", "tariff", "commodity",
    },
}


@dataclass
class TermStats:
    tf: int
    df_total: int
    df_filing: int
    df_transcript: int
    idf: float
    score_raw: float
    score_final: float
    source_balance: float
    bucket: str


def keep_doc(text: str) -> bool:
    low = text.lower()
    for s in DOC_NOISE_SNIPPETS:
        if s in low:
            return False
    return True


def tokenize(text: str) -> list[str]:
    toks = [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
    return toks


def deterministic_sample(key: str, sample_rate: float) -> bool:
    h = zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF
    return (h / 0xFFFFFFFF) < sample_rate


def looks_like_good_term(term: str) -> bool:
    if term in PHRASE_BLOCKLIST:
        return False
    if len(term) < 4 or len(term) > 44:
        return False
    words = term.split()
    if not (1 <= len(words) <= 2):
        return False
    if any(w in TERM_NOISE_WORDS for w in words):
        return False
    if any(w in STOPWORDS for w in words):
        return False
    if any(w.isdigit() for w in words):
        return False
    if any(len(w) <= 2 for w in words):
        return False
    # avoid odd ticker-ish/abbrev-only terms
    if len(words) == 1 and len(words[0]) <= 3:
        return False
    # avoid terms with repeated punctuation artifacts
    if "--" in term or "__" in term:
        return False
    return True


def assign_bucket(term: str) -> str:
    toks = set(term.split())
    best_bucket = "general"
    best_overlap = 0
    for bucket, vocab in DOMAIN_BUCKETS.items():
        overlap = len(toks & {v.lower() for v in vocab})
        if overlap > best_overlap:
            best_overlap = overlap
            best_bucket = bucket
    return best_bucket


def mine(
    filing_path: Path,
    transcript_path: Path,
    sample_rate: float,
    max_docs_per_file: int,
) -> tuple[Counter[str], Counter[str], Counter[str], Counter[str], int]:
    tf = Counter()
    df_total = Counter()
    df_filing = Counter()
    df_transcript = Counter()

    total_docs = 0

    for source, path in (("filing", filing_path), ("transcript", transcript_path)):
        seen = kept = 0
        with path.open() as f:
            for line in f:
                seen += 1
                if max_docs_per_file and kept >= max_docs_per_file:
                    break

                rec = json.loads(line)
                rid = rec.get("r", "")
                text = rec.get("t", "")
                if not rid or not text:
                    continue
                if not deterministic_sample(rid, sample_rate):
                    continue
                if not keep_doc(text):
                    continue

                toks = tokenize(text)
                if len(toks) < 10:
                    continue
                toks = toks[:800]

                unigrams = toks
                bigrams = [f"{a} {b}" for a, b in zip(toks, toks[1:]) if a != b]
                terms = unigrams + bigrams
                terms = [t for t in terms if looks_like_good_term(t)]
                if not terms:
                    continue

                tf.update(terms)
                uniq = set(terms)
                for t in uniq:
                    df_total[t] += 1
                    if source == "filing":
                        df_filing[t] += 1
                    else:
                        df_transcript[t] += 1

                kept += 1
                total_docs += 1

        print(f"processed {path.name}: seen={seen:,} kept={kept:,}")

    return tf, df_total, df_filing, df_transcript, total_docs


def build_rows(
    tf: Counter[str],
    df_total: Counter[str],
    df_filing: Counter[str],
    df_transcript: Counter[str],
    total_docs: int,
    min_df: int,
    min_tf: int,
) -> list[tuple[str, TermStats]]:
    rows: list[tuple[str, TermStats]] = []
    for term, term_tf in tf.items():
        if term_tf < min_tf:
            continue
        dft = df_total.get(term, 0)
        if dft < min_df:
            continue

        idf = math.log((total_docs + 1) / (dft + 1)) + 1.0
        df_f = df_filing.get(term, 0)
        df_t = df_transcript.get(term, 0)

        # source balance favors terms seen in both sources.
        source_balance = min(df_f, df_t) / max(1, (df_f + df_t))

        score_raw = math.log1p(term_tf) * idf

        # keep IDF in a useful range; over-common and ultra-rare terms get downweighted.
        if idf < 2.0:
            idf_penalty = 0.4
        elif idf > 8.8:
            idf_penalty = 0.7
        else:
            idf_penalty = 1.0

        # bucket boost to surface finance-relevant concepts.
        bucket = assign_bucket(term)
        bucket_boost = 1.10 if bucket != "general" else 1.0

        score_final = score_raw * (0.65 + 0.70 * source_balance) * idf_penalty * bucket_boost

        rows.append(
            (
                term,
                TermStats(
                    tf=term_tf,
                    df_total=dft,
                    df_filing=df_f,
                    df_transcript=df_t,
                    idf=idf,
                    score_raw=score_raw,
                    score_final=score_final,
                    source_balance=source_balance,
                    bucket=bucket,
                ),
            )
        )

    rows.sort(key=lambda x: x[1].score_final, reverse=True)
    return rows


def write_rows(rows: list[tuple[str, TermStats]], out_path: Path) -> None:
    if not rows:
        out_path.write_text("term\tngram\tbucket\ttf\tdf_total\tdf_filing\tdf_transcript\tidf\tscore_raw\tscore_final\tprior_weight\n")
        return

    # robust normalization from 95th to max to keep weights meaningful in top tail.
    scores = [r[1].score_final for r in rows]
    hi = max(scores)
    lo = sorted(scores)[int(0.95 * (len(scores) - 1))]

    with out_path.open("w") as w:
        w.write("term\tngram\tbucket\ttf\tdf_total\tdf_filing\tdf_transcript\tidf\tscore_raw\tscore_final\tprior_weight\n")
        for term, s in rows:
            ngram = 2 if " " in term else 1
            if hi > lo:
                pw = (s.score_final - lo) / (hi - lo)
                pw = min(1.0, max(0.0, pw))
            else:
                pw = 0.5
            w.write(
                f"{term}\t{ngram}\t{s.bucket}\t{s.tf}\t{s.df_total}\t{s.df_filing}\t{s.df_transcript}\t"
                f"{s.idf:.6f}\t{s.score_raw:.6f}\t{s.score_final:.6f}\t{pw:.6f}\n"
            )


def print_preview(rows: list[tuple[str, TermStats]]) -> None:
    def show(title: str, predicate) -> None:
        print(f"\n{title}")
        count = 0
        for term, s in rows:
            if not predicate(term, s):
                continue
            print(
                f"  {term:<28} bucket={s.bucket:<18} tf={s.tf:>6} df={s.df_total:>6} "
                f"idf={s.idf:.2f} bal={s.source_balance:.2f} score={s.score_final:.2f}"
            )
            count += 1
            if count >= 25:
                break

    show("Top unigrams", lambda t, s: " " not in t)
    show("Top bigrams", lambda t, s: " " in t)
    show("Top bucket=banking_metrics", lambda t, s: s.bucket == "banking_metrics")
    show("Top bucket=guidance_outlook", lambda t, s: s.bucket == "guidance_outlook")


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine finance domain priors from local corpus (v2).")
    ap.add_argument("--filing", default="/tmp/training_v2/corpus/filing.jsonl")
    ap.add_argument("--transcript", default="/tmp/training_v2/corpus/transcript.jsonl")
    ap.add_argument("--sample-rate", type=float, default=0.22)
    ap.add_argument("--max-docs-per-file", type=int, default=140000)
    ap.add_argument("--min-df", type=int, default=55)
    ap.add_argument("--min-tf", type=int, default=90)
    ap.add_argument("--out", default="/tmp/finance_priors_v2.tsv")
    args = ap.parse_args()

    tf, df_total, df_filing, df_transcript, total_docs = mine(
        filing_path=Path(args.filing),
        transcript_path=Path(args.transcript),
        sample_rate=args.sample_rate,
        max_docs_per_file=args.max_docs_per_file,
    )

    print(f"total_kept_docs={total_docs:,}")

    rows = build_rows(
        tf=tf,
        df_total=df_total,
        df_filing=df_filing,
        df_transcript=df_transcript,
        total_docs=total_docs,
        min_df=args.min_df,
        min_tf=args.min_tf,
    )

    out_path = Path(args.out)
    write_rows(rows, out_path)
    print(f"wrote {len(rows):,} terms -> {out_path}")

    print_preview(rows)


if __name__ == "__main__":
    main()
