from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from huggingface_hub import hf_hub_download
from luxical.embedder import Embedder
from tokenizers import Tokenizer

SENTINEL = np.uint32(2**32 - 1)
HAS_ALPHA_RE = re.compile(r"[a-z]")
PHRASE_RE = re.compile(r"^[a-z]+(?: [a-z]+)?$")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "to", "with", "your",
}
BAD_EXPANSION_WORDS = {
    "they", "them", "their", "this", "that", "these", "those", "when", "which", "will", "would", "could", "should", "also", "other",
    "many", "really", "honestly", "here", "there", "into", "over", "under",
}
INTENT_BUCKET_KEYWORDS = {
    "profitability": {"ebitda", "ebit", "margin", "earnings", "eps", "income", "profit"},
    "liquidity_leverage": {"cash", "flow", "leverage", "debt", "liquidity", "capital"},
    "guidance_outlook": {"guidance", "outlook", "target", "forecast", "expectation", "headwind", "visibility"},
    "credit_risk": {"allowance", "credit", "losses", "delinquency", "default", "provision"},
    "banking_metrics": {"deposit", "loan", "nim", "yield", "originations", "account", "interest"},
    "operations_growth": {"sales", "growth", "backlog", "orders", "demand", "store"},
    "corporate_actions": {"buyback", "dividend", "allocation", "acquisition", "repurchase"},
    "macro_fx": {"inflation", "currency", "fx", "rates", "tariff"},
    "esg": {"scope", "emissions", "decarbonization", "sustainability", "climate", "esg", "bond"},
}


@dataclass
class PriorEntry:
    prior_weight: float
    bucket: str


@dataclass
class ExpansionItem:
    term: str
    raw: float
    sim: float
    prior: float
    lex: float
    final: float
    es_boost: float
    bucket: str


def _decode_ngram(tokenizer: Tokenizer, ids_row: np.ndarray) -> str:
    ids = [int(x) for x in ids_row if x != SENTINEL]
    if not ids:
        return ""
    return tokenizer.decode(ids, skip_special_tokens=True).strip().lower()


def _is_good_candidate(text: str) -> bool:
    if not text:
        return False
    if len(text) < 3 or len(text) > 48:
        return False
    if not HAS_ALPHA_RE.search(text):
        return False
    if "  " in text:
        return False
    text = " ".join(text.split())
    if not PHRASE_RE.fullmatch(text):
        return False
    words = text.split()
    if len(words) > 2:
        return False
    if any(w in STOPWORDS for w in words):
        return False
    if max(len(w) for w in words) < 4:
        return False
    if text.startswith("##"):
        return False
    if "#" in text:
        return False
    return True


def _zsigmoid(scores: np.ndarray) -> np.ndarray:
    mu = float(np.mean(scores))
    sd = float(np.std(scores)) + 1e-8
    z = (scores - mu) / sd
    return 1.0 / (1.0 + np.exp(-z))


def _lexical_quality(term: str) -> float:
    words = term.split()
    quality = 1.0
    if len(words) == 2:
        quality -= 0.08
    if any(len(w) <= 3 for w in words):
        quality -= 0.10
    if re.search(r"(.)\1\1", term):
        quality -= 0.20
    return float(max(0.0, min(1.0, quality)))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def _infer_query_buckets(query: str) -> set[str]:
    qt = _tokens(query)
    matched = set()
    for bucket, kws in INTENT_BUCKET_KEYWORDS.items():
        if qt & kws:
            matched.add(bucket)
    return matched


def _is_bad_expansion_term(term: str) -> bool:
    words = set(term.split())
    if words & BAD_EXPANSION_WORDS:
        return True
    if re.search(r"\b[a-z]{1,2}\b", term):
        return True
    return False


class LuxicalQueryExpander:
    def __init__(
        self,
        prior_file: str | Path,
        max_candidates: int = 30000,
        idf_min_quantile: float = 0.30,
        idf_max_quantile: float = 0.95,
    ) -> None:
        artifact = hf_hub_download("datologyai/luxical-one", "luxical_one_rc4.npz")
        self.embedder = Embedder.load(artifact)
        self.tokenizer = Tokenizer.from_str(self.embedder.tokenizer.to_str())
        self.priors = self._load_priors(prior_file)
        self.candidates = self._build_candidates(max_candidates, idf_min_quantile, idf_max_quantile)
        self.cand_emb = self.embedder(self.candidates, batch_size=2048, progress_bars=False)
        self.prior_arr, self.prior_bucket_arr = self._build_prior_arrays()
        self.lex_arr = np.array([_lexical_quality(c) for c in self.candidates], dtype=np.float32)
        self.cand_tokens = [_tokens(c) for c in self.candidates]

    def _load_priors(self, prior_path: str | Path) -> dict[str, PriorEntry]:
        priors: dict[str, PriorEntry] = {}
        with open(prior_path) as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                term = row["term"].strip().lower()
                prior_weight = float(row.get("prior_weight", 0.0))
                bucket = row.get("bucket", "general")
                priors[term] = PriorEntry(prior_weight=prior_weight, bucket=bucket)
        return priors

    def _build_candidates(self, max_candidates: int, idf_min_quantile: float, idf_max_quantile: float) -> list[str]:
        idf = self.embedder.idf_values
        low = float(np.quantile(idf, idf_min_quantile))
        high = float(np.quantile(idf, idf_max_quantile))
        keep_mask = (idf >= low) & (idf <= high)
        idxs = np.nonzero(keep_mask)[0]
        idxs = idxs[np.argsort(idf[idxs])]

        seen: set[str] = set()
        candidates: list[str] = []
        for i in idxs:
            text = _decode_ngram(self.tokenizer, self.embedder.recognized_ngrams[i])
            if not _is_good_candidate(text):
                continue
            if text in seen:
                continue
            seen.add(text)
            candidates.append(text)
            if len(candidates) >= max_candidates:
                break
        return candidates

    def _build_prior_arrays(self) -> tuple[np.ndarray, list[str]]:
        unigram_priors = {t: e.prior_weight for t, e in self.priors.items() if " " not in t}
        unigram_buckets = {t: e.bucket for t, e in self.priors.items() if " " not in t}
        arr = np.zeros(len(self.candidates), dtype=np.float32)
        buckets = ["general"] * len(self.candidates)
        for i, c in enumerate(self.candidates):
            if c in self.priors:
                arr[i] = self.priors[c].prior_weight
                buckets[i] = self.priors[c].bucket
                continue
            words = c.split()
            vals = [unigram_priors.get(w, 0.0) for w in words]
            bvals = [(unigram_priors.get(w, 0.0), unigram_buckets.get(w, "general")) for w in words]
            if vals:
                arr[i] = float(sum(vals) / len(vals))
                best = max(bvals, key=lambda x: x[0])
                buckets[i] = best[1]
        return arr, buckets

    def expand(
        self,
        queries: Iterable[str],
        top_k: int = 8,
        policy: str = "combined",
        w_sim: float = 0.70,
        w_prior: float = 0.20,
        w_lex: float = 0.10,
    ) -> dict[str, list[ExpansionItem]]:
        q_list = list(queries)
        query_emb = self.embedder(q_list, batch_size=128, progress_bars=False)
        out: dict[str, list[ExpansionItem]] = {}

        for q, qv in zip(q_list, query_emb):
            scores_raw = self.cand_emb @ qv
            sim_cal = _zsigmoid(scores_raw)
            q_norm = q.strip().lower()
            q_tokens = _tokens(q_norm)
            q_buckets = _infer_query_buckets(q_norm)

            if policy == "baseline":
                scores_final = w_sim * sim_cal + w_prior * self.prior_arr + w_lex * self.lex_arr
            elif policy == "intent":
                prior_eff = np.array(
                    [pw if b in q_buckets else 0.2 * pw for pw, b in zip(self.prior_arr, self.prior_bucket_arr)],
                    dtype=np.float32,
                )
                scores_final = 0.75 * sim_cal + 0.15 * prior_eff + 0.10 * self.lex_arr
            elif policy == "combined":
                prior_eff = np.array(
                    [pw if b in q_buckets else 0.2 * pw for pw, b in zip(self.prior_arr, self.prior_bucket_arr)],
                    dtype=np.float32,
                )
                scores_final = 0.80 * sim_cal + 0.10 * prior_eff + 0.10 * self.lex_arr
            elif policy == "conservative":
                prior_eff = np.array(
                    [pw if b in q_buckets else 0.2 * pw for pw, b in zip(self.prior_arr, self.prior_bucket_arr)],
                    dtype=np.float32,
                )
                scores_final = 0.85 * sim_cal + 0.05 * prior_eff + 0.10 * self.lex_arr
            elif policy == "agreement":
                scores_final = 0.85 * sim_cal + 0.05 * self.prior_arr + 0.10 * self.lex_arr
            else:
                raise ValueError(f"Unsupported policy: {policy}")

            order = np.argsort(scores_final)[::-1]
            items: list[ExpansionItem] = []
            for idx in order:
                term = self.candidates[int(idx)]
                if term == q_norm or q_norm in term:
                    continue
                if _is_bad_expansion_term(term):
                    continue

                term_tokens = self.cand_tokens[int(idx)]
                overlap = len(q_tokens & term_tokens) > 0
                bucket_match = self.prior_bucket_arr[int(idx)] in q_buckets if q_buckets else False
                very_high_sim = float(sim_cal[idx]) >= 0.995
                agreement = int(float(sim_cal[idx]) >= 0.93) + int(float(self.prior_arr[idx]) >= 0.20) + int(overlap or bucket_match)

                if policy in {"agreement", "combined"}:
                    if not (agreement >= 2 or very_high_sim):
                        continue
                elif policy in {"intent", "conservative"}:
                    if not (overlap or bucket_match or very_high_sim):
                        continue
                else:
                    if not (overlap or very_high_sim):
                        continue

                if policy == "conservative" and float(sim_cal[idx]) < 0.90 and not bucket_match:
                    continue

                final = float(scores_final[idx])
                items.append(
                    ExpansionItem(
                        term=term,
                        raw=float(scores_raw[idx]),
                        sim=float(sim_cal[idx]),
                        prior=float(self.prior_arr[idx]),
                        lex=float(self.lex_arr[idx]),
                        final=final,
                        es_boost=1.0 + 4.0 * final,
                        bucket=self.prior_bucket_arr[int(idx)],
                    )
                )
                if len(items) >= top_k:
                    break

            if policy == "conservative" and items:
                if len(items) > 1:
                    margin = items[0].final - items[min(len(items) - 1, 4)].final
                else:
                    margin = 1.0
                if margin < 0.02:
                    items = items[:2]

            out[q] = items

        return out
