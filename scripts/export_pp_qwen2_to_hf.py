#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


COPY_FILES = [
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    "README.md",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Qwen2 DeepSpeed PP checkpoint shards to a Hugging Face checkpoint.")
    parser.add_argument("--base-model", required=True, type=Path, help="Base HF checkpoint directory with config/tokenizer/index files.")
    parser.add_argument("--pp-checkpoint", required=True, type=Path, help="DeepSpeed pipeline checkpoint tag directory, e.g. outputs/run/step1000.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output Hugging Face checkpoint directory.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def hf_to_pp_tensor(hf_name: str) -> tuple[int, str]:
    if hf_name == "model.embed_tokens.weight":
        return 0, "embed_tokens.weight"
    if hf_name == "model.norm.weight":
        return 29, "norm.weight"
    if hf_name == "lm_head.weight":
        return 29, "lm_head.weight"
    prefix = "model.layers."
    if hf_name.startswith(prefix):
        remainder = hf_name[len(prefix) :]
        layer_text, suffix = remainder.split(".", 1)
        return int(layer_text) + 1, f"layer.{suffix}"
    raise KeyError(f"Unsupported HF tensor name: {hf_name}")


def load_pp_layer(pp_checkpoint: Path, layer_idx: int) -> dict[str, torch.Tensor]:
    path = pp_checkpoint / f"layer_{layer_idx:02d}-model_states.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Expected dict in {path}, got {type(state).__name__}")
    return state


def copy_metadata_files(base_model: Path, output_dir: Path) -> None:
    for name in COPY_FILES:
        source = base_model / name
        if source.exists():
            shutil.copy2(source, output_dir / name)


def export_checkpoint(base_model: Path, pp_checkpoint: Path, output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite to replace files.")
        if any(output_dir.iterdir()):
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = base_model / "model.safetensors.index.json"
    with index_path.open("r", encoding="utf-8") as handle:
        index: dict[str, Any] = json.load(handle)
    weight_map: dict[str, str] = index["weight_map"]

    shard_to_names: dict[str, list[str]] = defaultdict(list)
    for tensor_name, shard_name in weight_map.items():
        shard_to_names[shard_name].append(tensor_name)

    for shard_name in sorted(shard_to_names):
        names = sorted(shard_to_names[shard_name])
        by_pp_layer: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for hf_name in names:
            layer_idx, pp_name = hf_to_pp_tensor(hf_name)
            by_pp_layer[layer_idx].append((hf_name, pp_name))

        shard_state: dict[str, torch.Tensor] = {}
        for layer_idx in sorted(by_pp_layer):
            pp_state = load_pp_layer(pp_checkpoint, layer_idx)
            for hf_name, pp_name in by_pp_layer[layer_idx]:
                if pp_name not in pp_state:
                    raise KeyError(f"Missing {pp_name} in layer_{layer_idx:02d}-model_states.pt for {hf_name}")
                shard_state[hf_name] = pp_state[pp_name].contiguous()

        save_file(shard_state, output_dir / shard_name, metadata={"format": "pt"})
        print(f"wrote {shard_name}: {len(shard_state)} tensors")

    with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2, sort_keys=True)
        handle.write("\n")
    copy_metadata_files(base_model, output_dir)
    print(f"exported Hugging Face checkpoint to {output_dir}")


def main() -> None:
    args = parse_args()
    export_checkpoint(args.base_model, args.pp_checkpoint, args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
