#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="List Hugging Face dataset repo files quickly.")
    parser.add_argument("repo_ids", nargs="+")
    parser.add_argument("--repo-type", default="dataset", choices=["dataset", "model", "space"])
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()

    endpoint = "https://hf-mirror.com" if args.mirror else None
    if args.mirror:
        os.environ["HF_ENDPOINT"] = endpoint or ""
    api = HfApi(endpoint=endpoint)

    for dataset_id in args.repo_ids:
        print(f"## {dataset_id}")
        try:
            files = api.list_repo_files(dataset_id, repo_type=args.repo_type)
            for file_name in files:
                print(f"- {file_name}")
        except Exception as exc:
            print(f"ERROR {type(exc).__name__}: {exc}")
        print()


if __name__ == "__main__":
    main()
