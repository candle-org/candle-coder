#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import safetensors
import transformers
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def nested_get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def child_names(module: torch.nn.Module) -> list[str]:
    return [name for name, _ in module.named_children()]


def strip_prefix(values: list[str], prefix: str) -> set[str]:
    return {value[len(prefix) :] for value in values if value.startswith(prefix)}


def layer_type_schedule(layer_types: list[str] | None) -> dict[str, Any]:
    if not layer_types:
        return {"present": False}
    counts = Counter(layer_types)
    indices: dict[str, list[int]] = {}
    for index, layer_type in enumerate(layer_types):
        indices.setdefault(layer_type, []).append(index)
    return {
        "present": True,
        "length": len(layer_types),
        "counts": dict(sorted(counts.items())),
        "first_full_attention": next((i for i, t in enumerate(layer_types) if t == "full_attention"), None),
        "indices_preview": {key: value[:8] for key, value in sorted(indices.items())},
    }


def shard_shapes(model_dir: Path, weight_map: dict[str, str], keys: list[str]) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    by_shard: dict[str, list[str]] = {}
    for key in keys:
        shard = weight_map.get(key)
        if shard:
            by_shard.setdefault(shard, []).append(key)
    for shard, shard_keys in by_shard.items():
        with safe_open(model_dir / shard, framework="pt") as handle:
            available = set(handle.keys())
            for key in shard_keys:
                if key in available:
                    shapes[key] = list(handle.get_slice(key).get_shape())
    return shapes


def summarize_keys(weight_map: dict[str, str]) -> dict[str, Any]:
    top_counts = Counter(key.split(".", 1)[0] for key in weight_map)
    prefix_counts = Counter()
    for key in weight_map:
        parts = key.split(".")
        if len(parts) >= 2:
            prefix_counts[".".join(parts[:2])] += 1
        else:
            prefix_counts[key] += 1
    return {
        "total_tensors": len(weight_map),
        "top_counts": dict(sorted(top_counts.items())),
        "prefix_counts": dict(sorted(prefix_counts.items())),
        "has_visual": any(key.startswith("model.visual.") for key in weight_map),
        "has_mtp": any(key.startswith("mtp.") for key in weight_map),
        "has_language_model": any(key.startswith("model.language_model.") for key in weight_map),
    }


def find_language_model(model: torch.nn.Module) -> tuple[torch.nn.Module, str]:
    root = getattr(model, "model", model)
    language_model = getattr(root, "language_model", None)
    if language_model is not None:
        return language_model, "model.language_model"
    if hasattr(root, "layers") and hasattr(root, "embed_tokens"):
        return root, "model"
    if hasattr(model, "language_model"):
        return getattr(model, "language_model"), "language_model"
    raise RuntimeError("Could not find language model submodule as model.language_model or model.layers")


def compare_layer_keys(model: torch.nn.Module, weight_keys: list[str], weight_map: dict[str, str], model_dir: Path, layer_idx: int) -> dict[str, Any]:
    language_model, module_prefix = find_language_model(model)
    layers = getattr(language_model, "layers", None)
    if layers is None:
        raise RuntimeError("Could not find model.language_model.layers in loaded model")
    layer = layers[layer_idx]
    state = layer.state_dict()
    state_suffixes = set(state.keys())
    candidate_prefixes = [
        f"model.language_model.layers.{layer_idx}.",
        f"model.layers.{layer_idx}.",
        f"language_model.layers.{layer_idx}.",
    ]
    checkpoint_prefix = next((prefix for prefix in candidate_prefixes if any(key.startswith(prefix) for key in weight_keys)), candidate_prefixes[0])
    checkpoint_suffixes = strip_prefix(weight_keys, checkpoint_prefix)
    checkpoint_keys = sorted(key for key in weight_keys if key.startswith(checkpoint_prefix))
    checkpoint_shapes = shard_shapes(model_dir, weight_map, checkpoint_keys)
    missing_in_module = sorted(checkpoint_suffixes - state_suffixes)
    missing_in_checkpoint = sorted(state_suffixes - checkpoint_suffixes)
    common = sorted(state_suffixes & checkpoint_suffixes)
    shape_mismatches = []
    for suffix in common:
        module_shape = list(state[suffix].shape)
        checkpoint_shape = checkpoint_shapes.get(checkpoint_prefix + suffix)
        if checkpoint_shape is not None and checkpoint_shape != module_shape:
            shape_mismatches.append({"suffix": suffix, "module": module_shape, "checkpoint": checkpoint_shape})
    return {
        "layer_idx": layer_idx,
        "class": layer.__class__.__name__,
        "children": child_names(layer),
        "checkpoint_prefix": checkpoint_prefix,
        "module_prefix": module_prefix,
        "state_suffix_count": len(state_suffixes),
        "checkpoint_suffix_count": len(checkpoint_suffixes),
        "common_suffix_count": len(common),
        "missing_in_module": missing_in_module,
        "missing_in_checkpoint": missing_in_checkpoint,
        "shape_mismatches": shape_mismatches,
        "sample_state_suffixes": sorted(state_suffixes)[:20],
        "sample_checkpoint_suffixes": sorted(checkpoint_suffixes)[:20],
        "sample_shapes": {
            suffix: {
                "module": list(state[suffix].shape),
                "checkpoint": checkpoint_shapes.get(checkpoint_prefix + suffix),
            }
            for suffix in common[:12]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Qwen3.5 text stack before PP trainer adaptation.")
    parser.add_argument("--model", type=Path, default=Path("checkpoints/Qwen3.5-9B-Base"))
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 3])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-load-model", action="store_true", help="Skip AutoModel load; only inspect config and weight map.")
    args = parser.parse_args()

    config_path = args.model / "config.json"
    index_path = args.model / "model.safetensors.index.json"
    raw_config = load_json(config_path)
    index = load_json(index_path)
    weight_map = index["weight_map"]
    weight_keys = sorted(weight_map)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    auto_config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    text_config = getattr(auto_config, "text_config", None)
    raw_text_config = raw_config.get("text_config", {})

    report: dict[str, Any] = {
        "model": str(args.model),
        "versions": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "safetensors": safetensors.__version__,
        },
        "auto_config_class": auto_config.__class__.__name__,
        "tokenizer": {
            "class": tokenizer.__class__.__name__,
            "vocab_size": len(tokenizer),
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "im_end_id": tokenizer.convert_tokens_to_ids("<|im_end|>"),
            "has_chat_template": bool(getattr(tokenizer, "chat_template", None)),
        },
        "top_level": {
            "architectures": raw_config.get("architectures"),
            "model_type": raw_config.get("model_type"),
            "has_text_config": "text_config" in raw_config,
            "has_vision_config": "vision_config" in raw_config,
            "keys": sorted(raw_config.keys()),
        },
        "text_config": {
            "class": text_config.__class__.__name__ if text_config is not None else None,
            "model_type": nested_get(text_config, "model_type", raw_text_config.get("model_type")),
            "num_hidden_layers": nested_get(text_config, "num_hidden_layers", raw_text_config.get("num_hidden_layers")),
            "hidden_size": nested_get(text_config, "hidden_size", raw_text_config.get("hidden_size")),
            "vocab_size": nested_get(text_config, "vocab_size", raw_text_config.get("vocab_size")),
            "max_position_embeddings": nested_get(text_config, "max_position_embeddings", raw_text_config.get("max_position_embeddings")),
            "eos_token_id": nested_get(text_config, "eos_token_id", raw_text_config.get("eos_token_id")),
            "layer_types": nested_get(text_config, "layer_types", raw_text_config.get("layer_types")),
            "layer_schedule": layer_type_schedule(nested_get(text_config, "layer_types", raw_text_config.get("layer_types"))),
            "rope_parameters": nested_get(text_config, "rope_parameters", raw_text_config.get("rope_parameters")),
            "mtp_num_hidden_layers": nested_get(text_config, "mtp_num_hidden_layers", raw_text_config.get("mtp_num_hidden_layers")),
        },
        "weight_map_summary": summarize_keys(weight_map),
        "language_prefix_examples": [key for key in weight_keys if key.startswith("model.language_model.")][:20],
        "visual_prefix_examples": [key for key in weight_keys if key.startswith("model.visual.")][:10],
        "mtp_prefix_examples": [key for key in weight_keys if key.startswith("mtp.")][:10],
    }

    if not args.no_load_model:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        root_model = getattr(model, "model", model)
        try:
            language_model, language_module_prefix = find_language_model(model)
        except RuntimeError:
            language_model = None
            language_module_prefix = None
        report["model_load"] = {
            "class": model.__class__.__name__,
            "root_model_class": root_model.__class__.__name__,
            "root_children": child_names(root_model),
            "has_language_model": language_model is not None,
            "language_module_prefix": language_module_prefix,
            "language_model_class": language_model.__class__.__name__ if language_model is not None else None,
            "language_model_children": child_names(language_model) if language_model is not None else [],
        }
        report["layer_checks"] = [compare_layer_keys(model, weight_keys, weight_map, args.model, layer_idx) for layer_idx in args.layers]
        report["embedding_key_check"] = {
            "module_has_embed_tokens": language_model is not None and hasattr(language_model, "embed_tokens"),
            "checkpoint_has_language_embed": "model.language_model.embed_tokens.weight" in weight_map,
            "checkpoint_has_qwen2_style_embed": "model.embed_tokens.weight" in weight_map,
            "checkpoint_has_language_norm": "model.language_model.norm.weight" in weight_map,
            "checkpoint_has_qwen2_style_norm": "model.norm.weight" in weight_map,
            "checkpoint_has_lm_head": "lm_head.weight" in weight_map,
        }

    text_layers = report["text_config"].get("num_hidden_layers")
    report["pp_text_topology_suggestion"] = {
        "input_layer_idx": 0,
        "decoder_layer_range": [1, int(text_layers)] if text_layers is not None else None,
        "output_layer_idx": int(text_layers) + 1 if text_layers is not None else None,
        "scope": "text-only language_model unless exporter explicitly passes through visual/MTP tensors",
    }

    failures = []
    warnings = []
    if report["top_level"]["model_type"] != "qwen3_5":
        failures.append("top-level model_type is not qwen3_5")
    if report["text_config"]["model_type"] != "qwen3_5_text":
        failures.append("text_config model_type is not qwen3_5_text")
    if report["text_config"].get("layer_schedule", {}).get("length") != report["text_config"].get("num_hidden_layers"):
        failures.append("layer_types length does not match num_hidden_layers")
    if not report["weight_map_summary"]["has_language_model"]:
        failures.append("checkpoint has no model.language_model.* tensors")
    if not report["weight_map_summary"]["has_visual"]:
        warnings.append("checkpoint has no model.visual.* tensors; export policy may be text-only already")
    if not report["weight_map_summary"]["has_mtp"]:
        warnings.append("checkpoint has no mtp.* tensors")
    if not args.no_load_model:
        if not report.get("model_load", {}).get("has_language_model"):
            failures.append("loaded model has no model.language_model submodule")
        for layer_check in report.get("layer_checks", []):
            if layer_check["missing_in_module"] or layer_check["missing_in_checkpoint"] or layer_check["shape_mismatches"]:
                failures.append(f"layer {layer_check['layer_idx']} state_dict does not match checkpoint suffixes/shapes")
        embed_check = report.get("embedding_key_check", {})
        for required, message in [
            ("checkpoint_has_language_embed", "missing model.language_model.embed_tokens.weight"),
            ("checkpoint_has_language_norm", "missing model.language_model.norm.weight"),
            ("checkpoint_has_lm_head", "missing lm_head.weight"),
        ]:
            if not embed_check.get(required):
                failures.append(message)
    report["preflight_summary"] = {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "exporter_policy_required": "choose text-only config rewrite or full conditional-generation pass-through for model.visual.* and mtp.* tensors",
    }

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
