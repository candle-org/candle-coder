#!/usr/bin/env python3
"""Export Qwen3.5 text-only DeepSpeed PP checkpoint to Hugging Face CausalLM format.

The source Qwen3.5 base checkpoint is a conditional-generation/multimodal
artifact with language weights under `model.language_model.*`. This exporter
creates a text-only CausalLM artifact with `model.*` language keys and excludes
`model.visual.*` and `mtp.*` tensors.
"""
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
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    "README.md",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Qwen3.5 text-only DeepSpeed PP checkpoint to Hugging Face CausalLM format.")
    parser.add_argument("--base-model", required=True, type=Path, help="Base Qwen3.5 checkpoint directory.")
    parser.add_argument("--pp-checkpoint", required=True, type=Path, help="DeepSpeed pipeline checkpoint tag directory, e.g. outputs/run/step1_final.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output text-only Hugging Face checkpoint directory.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def text_config_from_base(base_model: Path) -> dict[str, Any]:
    raw_config = load_json(base_model / "config.json")
    if "text_config" not in raw_config:
        raise KeyError("Expected Qwen3.5 base config to contain text_config")
    text_config = dict(raw_config["text_config"])
    text_config["architectures"] = ["Qwen3_5ForCausalLM"]
    text_config["model_type"] = "qwen3_5_text"
    text_config["tie_word_embeddings"] = raw_config.get("tie_word_embeddings", text_config.get("tie_word_embeddings", False))
    if "transformers_version" in raw_config:
        text_config["transformers_version"] = raw_config["transformers_version"]
    return text_config


def rewrite_base_key_to_text_key(base_key: str) -> str | None:
    if base_key == "lm_head.weight":
        return base_key
    prefix = "model.language_model."
    if base_key.startswith(prefix):
        return "model." + base_key[len(prefix) :]
    return None


def pp_tensor_for_text_key(text_key: str, num_layers: int) -> tuple[int, str]:
    output_layer_idx = num_layers + 1
    if text_key == "model.embed_tokens.weight":
        return 0, "embed_tokens.weight"
    if text_key == "model.norm.weight":
        return output_layer_idx, "norm.weight"
    if text_key == "lm_head.weight":
        return output_layer_idx, "lm_head.weight"
    prefix = "model.layers."
    if text_key.startswith(prefix):
        remainder = text_key[len(prefix) :]
        layer_text, suffix = remainder.split(".", 1)
        layer_idx = int(layer_text)
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(f"Layer index {layer_idx} out of range for {num_layers} layers in {text_key}")
        return layer_idx + 1, f"layer.{suffix}"
    raise KeyError(f"Unsupported text-only tensor name: {text_key}")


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


def write_text_config(base_model: Path, output_dir: Path) -> dict[str, Any]:
    config = text_config_from_base(base_model)
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return config


def build_text_weight_map(base_index: dict[str, Any]) -> dict[str, str]:
    rewritten: dict[str, str] = {}
    for base_key, shard_name in base_index["weight_map"].items():
        text_key = rewrite_base_key_to_text_key(base_key)
        if text_key is None:
            continue
        rewritten[text_key] = shard_name
    return rewritten


def validate_text_weight_map(weight_map: dict[str, str], num_layers: int) -> None:
    required = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.input_layernorm.weight",
        f"model.layers.{num_layers - 1}.input_layernorm.weight",
    ]
    missing = [key for key in required if key not in weight_map]
    if missing:
        raise KeyError(f"Text-only weight_map missing required keys: {missing}")
    forbidden_prefixes = ("model.language_model.", "model.visual.", "mtp.")
    forbidden = [key for key in weight_map if key.startswith(forbidden_prefixes)]
    if forbidden:
        raise ValueError(f"Text-only weight_map contains forbidden keys: {forbidden[:10]}")


def export_checkpoint(base_model: Path, pp_checkpoint: Path, output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite to replace files.")
        if any(output_dir.iterdir()):
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text_config = write_text_config(base_model, output_dir)
    num_layers = int(text_config["num_hidden_layers"])
    output_layer_idx = num_layers + 1

    base_index = load_json(base_model / "model.safetensors.index.json")
    text_weight_map = build_text_weight_map(base_index)
    validate_text_weight_map(text_weight_map, num_layers)

    shard_to_names: dict[str, list[str]] = defaultdict(list)
    for tensor_name, shard_name in text_weight_map.items():
        shard_to_names[shard_name].append(tensor_name)

    total_size = 0
    for shard_name in sorted(shard_to_names):
        names = sorted(shard_to_names[shard_name])
        by_pp_layer: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for text_name in names:
            layer_idx, pp_name = pp_tensor_for_text_key(text_name, num_layers)
            by_pp_layer[layer_idx].append((text_name, pp_name))

        shard_state: dict[str, torch.Tensor] = {}
        for layer_idx in sorted(by_pp_layer):
            pp_state = load_pp_layer(pp_checkpoint, layer_idx)
            for text_name, pp_name in by_pp_layer[layer_idx]:
                if pp_name not in pp_state:
                    raise KeyError(f"Missing {pp_name} in layer_{layer_idx:02d}-model_states.pt for {text_name}")
                tensor = pp_state[pp_name].contiguous()
                shard_state[text_name] = tensor
                total_size += tensor.numel() * tensor.element_size()

        save_file(shard_state, output_dir / shard_name, metadata={"format": "pt"})
        print(f"wrote {shard_name}: {len(shard_state)} tensors")

    index = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(text_weight_map.items())),
    }
    with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2, sort_keys=True)
        handle.write("\n")

    copy_metadata_files(base_model, output_dir)
    print(f"exported Qwen3.5 text-only Hugging Face checkpoint to {output_dir}")
    print(f"num_layers={num_layers} output_pp_layer={output_layer_idx} tensors={len(text_weight_map)} total_size={total_size}")


def main() -> None:
    args = parse_args()
    export_checkpoint(args.base_model, args.pp_checkpoint, args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
