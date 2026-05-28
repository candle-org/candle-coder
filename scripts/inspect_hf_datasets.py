#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from itertools import islice
from typing import Any

from datasets import get_dataset_config_names, get_dataset_infos, get_dataset_split_names, load_dataset
from huggingface_hub import HfApi


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(flatten_text(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(flatten_text(v) for v in value)
    return str(value)


def inspect_dataset(dataset_id: str, sample_size: int) -> dict[str, Any]:
    report: dict[str, Any] = {"id": dataset_id}
    api = HfApi()

    try:
        info = api.dataset_info(dataset_id)
        report["card_data"] = dict(info.card_data) if info.card_data else {}
        report["tags"] = info.tags or []
        report["downloads"] = getattr(info, "downloads", None)
        report["likes"] = getattr(info, "likes", None)
    except Exception as exc:
        report["dataset_info_error"] = repr(exc)

    try:
        configs = get_dataset_config_names(dataset_id)
    except Exception as exc:
        report["configs_error"] = repr(exc)
        configs = ["default"]
    report["configs"] = configs

    config_reports = []
    for config in configs[:5]:
        config_report: dict[str, Any] = {"config": config}
        load_kwargs = {"path": dataset_id, "streaming": True}
        if config != "default":
            load_kwargs["name"] = config

        try:
            splits = get_dataset_split_names(dataset_id, config if config != "default" else None)
        except Exception as exc:
            config_report["splits_error"] = repr(exc)
            splits = ["train"]
        config_report["splits"] = splits

        split_reports = []
        for split in splits[:5]:
            split_report: dict[str, Any] = {"split": split}
            try:
                dataset = load_dataset(**load_kwargs, split=split)
                rows = list(islice(dataset, sample_size))
                split_report["sample_count"] = len(rows)
                key_counts = Counter()
                type_counts = Counter()
                text_lengths = []
                samples = []
                for row in rows:
                    if isinstance(row, dict):
                        key_counts.update(row.keys())
                        type_counts.update({key: type(value).__name__ for key, value in row.items()})
                    text_lengths.append(len(flatten_text(row)))
                    if len(samples) < 2:
                        samples.append(row)
                split_report["keys"] = key_counts.most_common()
                split_report["field_types"] = type_counts.most_common()
                split_report["text_lengths"] = {
                    "min": min(text_lengths) if text_lengths else 0,
                    "max": max(text_lengths) if text_lengths else 0,
                    "avg": int(sum(text_lengths) / len(text_lengths)) if text_lengths else 0,
                }
                split_report["samples"] = samples
            except Exception as exc:
                split_report["error"] = repr(exc)
            split_reports.append(split_report)
        config_report["split_reports"] = split_reports
        config_reports.append(config_report)

    try:
        infos = get_dataset_infos(dataset_id)
        report["dataset_infos"] = {
            name: {
                "description": info.description[:500] if info.description else "",
                "features": str(info.features),
                "splits": str(info.splits),
                "license": getattr(info, "license", None),
            }
            for name, info in infos.items()
        }
    except Exception as exc:
        report["dataset_infos_error"] = repr(exc)

    report["config_reports"] = config_reports
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Hugging Face datasets using streaming samples.")
    parser.add_argument("dataset_ids", nargs="+")
    parser.add_argument("--sample-size", type=int, default=3)
    parser.add_argument("--mirror", action="store_true", help="Use https://hf-mirror.com as HF_ENDPOINT")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    reports = [inspect_dataset(dataset_id, args.sample_size) for dataset_id in args.dataset_ids]
    payload = json.dumps(reports, ensure_ascii=False, indent=2, default=str)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
