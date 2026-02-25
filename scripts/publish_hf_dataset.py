#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="e.g. username/luxical-query-expansion-finance")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--token", default=os.getenv("HF_TOKEN"))
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    package_dir = root / "hf_dataset"
    data_dir = root / "data"
    results_dir = root / "results"

    staging = root / "hf_dataset" / "_upload"
    staging.mkdir(parents=True, exist_ok=True)

    # Copy selected artifacts into staging for a clean dataset upload.
    files = [
        data_dir / "finance_priors_v2.tsv",
        data_dir / "queries_eval_finance_esg.json",
        results_dir / "quality_benchmark.json",
        results_dir / "latency_benchmark_combined.json",
        results_dir / "latency_benchmark_conservative.json",
        results_dir / "example_expansions_combined.txt",
        package_dir / "README.md",
    ]

    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"Missing artifact: {f}")
        target = staging / f.name
        target.write_bytes(f.read_bytes())

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Add reproducibility dataset artifacts",
    )
    print(f"Uploaded dataset artifacts to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
