from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.modules.setdefault("deepspeed", types.ModuleType("deepspeed"))
qwen35_package = types.ModuleType("transformers.models.qwen3_5")
qwen35_modeling = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
qwen35_modeling.Qwen3_5DecoderLayer = type("Qwen3_5DecoderLayer", (torch.nn.Module,), {})
qwen35_modeling.Qwen3_5RMSNorm = type("Qwen3_5RMSNorm", (torch.nn.Module,), {})
qwen35_modeling.Qwen3_5TextRotaryEmbedding = type("Qwen3_5TextRotaryEmbedding", (torch.nn.Module,), {})
sys.modules.setdefault("transformers.models.qwen3_5", qwen35_package)
sys.modules.setdefault("transformers.models.qwen3_5.modeling_qwen3_5", qwen35_modeling)

from training.pp_qwen35_text_full_zero1 import DataCollator  # noqa: E402


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self, *, padding_side: str = "right") -> None:
        self.padding_side = padding_side

    def pad(
        self,
        encoded: dict[str, list[torch.Tensor]],
        *,
        padding: bool | str,
        max_length: int | None = None,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        input_rows = encoded["input_ids"]
        mask_rows = encoded["attention_mask"]
        if padding == "max_length":
            assert max_length is not None
            target_length = max_length
        else:
            assert padding is True
            target_length = max(int(row.shape[0]) for row in input_rows)

        def pad_row(row: torch.Tensor, value: int) -> torch.Tensor:
            pad_length = target_length - int(row.shape[0])
            if pad_length < 0:
                raise ValueError("row exceeds target length")
            if pad_length == 0:
                return row
            pad = torch.full((pad_length,), value, dtype=row.dtype)
            if self.padding_side == "left":
                return torch.cat([pad, row])
            return torch.cat([row, pad])

        return {
            "input_ids": torch.stack([pad_row(row, self.pad_token_id) for row in input_rows]),
            "attention_mask": torch.stack([pad_row(row, 0) for row in mask_rows]),
        }


def _feature(tokens: list[int], labels: list[int] | None = None) -> dict[str, torch.Tensor]:
    input_ids = torch.tensor(tokens, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": torch.tensor(tokens if labels is None else labels, dtype=torch.long),
    }


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_pp_data_collator_keeps_labels_aligned_with_padding_side(padding_side: str) -> None:
    tokenizer = FakeTokenizer(padding_side=padding_side)
    features = [_feature([10, 11, 12]), _feature([20])]

    (input_ids, attention_mask), labels = DataCollator(tokenizer)(features)

    assert tuple(input_ids.shape) == (2, 3)
    assert tuple(labels.shape) == tuple(input_ids.shape)
    trainable = labels != -100
    assert torch.equal(trainable, attention_mask.bool())
    assert torch.equal(labels[trainable], input_ids[trainable])
    assert torch.all(input_ids[~trainable] == tokenizer.pad_token_id)


def test_pp_data_collator_max_length_keeps_left_padded_labels_aligned() -> None:
    tokenizer = FakeTokenizer(padding_side="left")
    features = [_feature([10, 11, 12]), _feature([20])]

    (input_ids, attention_mask), labels = DataCollator(tokenizer, max_length=5)(features)

    assert tuple(input_ids.shape) == (2, 5)
    assert tuple(labels.shape) == tuple(input_ids.shape)
    trainable = labels != -100
    assert torch.equal(trainable, attention_mask.bool())
    assert torch.equal(labels[trainable], input_ids[trainable])
    assert torch.all(input_ids[~trainable] == tokenizer.pad_token_id)


def test_pp_data_collator_preserves_existing_ignore_labels() -> None:
    tokenizer = FakeTokenizer(padding_side="left")
    features = [_feature([10, 11, 12], labels=[-100, 11, 12]), _feature([20])]

    (_, attention_mask), labels = DataCollator(tokenizer)(features)

    assert labels[0].tolist() == [-100, 11, 12]
    assert labels[1].tolist() == [-100, -100, 20]
    assert torch.all(labels[attention_mask == 0] == -100)
