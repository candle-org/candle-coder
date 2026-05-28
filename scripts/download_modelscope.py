#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from modelscope import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a ModelScope model snapshot.")
    parser.add_argument("model_id")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(args.model_id, local_dir=str(args.output_dir))
    print(path)


if __name__ == "__main__":
    main()
