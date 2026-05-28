#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download one dataset file and print the first N lines.")
    parser.add_argument("dataset_id")
    parser.add_argument("filename")
    parser.add_argument("--lines", type=int, default=3)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    endpoint = "https://hf-mirror.com" if args.mirror else None
    if args.mirror:
        os.environ["HF_ENDPOINT"] = endpoint or ""

    local_path = hf_hub_download(
        repo_id=args.dataset_id,
        filename=args.filename,
        repo_type="dataset",
        endpoint=endpoint,
    )

    output = args.output
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_handle = output.open("w", encoding="utf-8")
    else:
        out_handle = None

    try:
        with open(local_path, "r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index >= args.lines:
                    break
                if out_handle:
                    out_handle.write(line)
                else:
                    print(line.rstrip("\n"))
    finally:
        if out_handle:
            out_handle.close()

    if output:
        print(f"wrote {min(args.lines, sum(1 for _ in open(output, 'r', encoding='utf-8')))} lines to {output}")


if __name__ == "__main__":
    main()
