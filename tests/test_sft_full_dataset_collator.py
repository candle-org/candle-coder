from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.sft_full import DataCollator, TextDataset  # noqa: E402


class FakeTokenizer:
    pad_token_id = 0
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __init__(self, *, padding_side: str = "right") -> None:
        self.padding_side = padding_side

    def __call__(self, text: str, *args: Any, **kwargs: Any) -> dict[str, list[int]]:
        del args, kwargs
        return {"input_ids": self._encode(text)}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str | list[int]:
        del add_generation_prompt
        text = "".join(f"<{message.get('role', 'unknown')}>{message.get('content', '')}\n" for message in messages)
        return self._encode(text) if tokenize else text

    def pad(
        self,
        encoded: dict[str, list[torch.Tensor]],
        *,
        padding: bool,
        pad_to_multiple_of: int | None = None,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        assert padding is True
        assert return_tensors == "pt"
        input_rows = encoded["input_ids"]
        mask_rows = encoded["attention_mask"]
        max_length = max(int(row.shape[0]) for row in input_rows)
        if pad_to_multiple_of is not None and max_length % pad_to_multiple_of:
            max_length = ((max_length + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        def pad_row(row: torch.Tensor, value: int) -> torch.Tensor:
            pad_length = max_length - int(row.shape[0])
            if pad_length <= 0:
                return row
            pad = torch.full((pad_length,), value, dtype=row.dtype)
            if self.padding_side == "left":
                return torch.cat([pad, row])
            return torch.cat([row, pad])

        return {
            "input_ids": torch.stack([pad_row(row, self.pad_token_id) for row in input_rows]),
            "attention_mask": torch.stack([pad_row(row, 0) for row in mask_rows]),
        }

    @staticmethod
    def _encode(text: str) -> list[int]:
        return [ord(ch) % 251 + 1 for ch in text]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_text_dataset_text_only_labels_match_input_ids(tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    _write_jsonl(data_path, [{"text": "abc"}])
    tokenizer = FakeTokenizer()

    dataset = TextDataset(data_path, tokenizer, max_length=16, overlength_strategy="error")
    item = dataset[0]

    assert torch.equal(item["labels"], item["input_ids"])
    assert torch.equal(item["attention_mask"], torch.ones_like(item["input_ids"]))


def test_text_dataset_chat_masks_non_assistant_tokens(tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]
    _write_jsonl(data_path, [{"messages": messages}])
    tokenizer = FakeTokenizer()

    dataset = TextDataset(data_path, tokenizer, max_length=128, overlength_strategy="error")
    item = dataset[0]
    user_piece = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=False)
    user_len = len(tokenizer(user_piece, add_special_tokens=False)["input_ids"])

    assert torch.all(item["labels"][:user_len] == -100)
    assert torch.equal(item["labels"][user_len:], item["input_ids"][user_len:])
    assert torch.any(item["labels"] != -100)


def test_data_collator_pads_labels_with_ignore_index(tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    _write_jsonl(data_path, [{"text": "abc"}, {"text": "abcdef"}])
    tokenizer = FakeTokenizer()
    dataset = TextDataset(data_path, tokenizer, max_length=16, overlength_strategy="error")

    batch = DataCollator(tokenizer)([dataset[0], dataset[1]])

    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert tuple(batch["input_ids"].shape) == (2, 6)
    assert torch.all(batch["labels"][0, 3:] == -100)
    assert torch.all(batch["attention_mask"][0, 3:] == 0)
    assert torch.all(batch["input_ids"][0, 3:] == tokenizer.pad_token_id)


def test_data_collator_pad_to_multiple_of_extends_all_rows(tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    _write_jsonl(data_path, [{"text": "abc"}, {"text": "abcdef"}])
    tokenizer = FakeTokenizer()
    dataset = TextDataset(data_path, tokenizer, max_length=16, overlength_strategy="error")

    batch = DataCollator(tokenizer, pad_to_multiple_of=128)([dataset[0], dataset[1]])

    assert tuple(batch["input_ids"].shape) == (2, 128)
    assert tuple(batch["attention_mask"].shape) == (2, 128)
    assert tuple(batch["labels"].shape) == (2, 128)
    assert torch.all(batch["labels"][:, 6:] == -100)


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_data_collator_keeps_labels_aligned_with_tokenizer_padding_side(
    padding_side: str,
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "train.jsonl"
    _write_jsonl(data_path, [{"text": "abc"}, {"text": "z"}])
    tokenizer = FakeTokenizer(padding_side=padding_side)
    dataset = TextDataset(data_path, tokenizer, max_length=16, overlength_strategy="error")

    batch = DataCollator(tokenizer)([dataset[0], dataset[1]])

    assert tuple(batch["input_ids"].shape) == (2, 3)
    assert tuple(batch["labels"].shape) == tuple(batch["input_ids"].shape)
    trainable = batch["labels"] != -100
    assert torch.equal(trainable, batch["attention_mask"].bool())
    assert torch.equal(batch["labels"][trainable], batch["input_ids"][trainable])
    assert torch.all(batch["input_ids"][~trainable] == tokenizer.pad_token_id)


def test_text_dataset_truncate_right_keeps_labels_aligned(tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    _write_jsonl(data_path, [{"text": "abcdefgh"}])
    tokenizer = FakeTokenizer()

    dataset = TextDataset(data_path, tokenizer, max_length=4, overlength_strategy="truncate_right")
    item = dataset[0]

    assert tuple(item["input_ids"].shape) == (4,)
    assert torch.equal(item["labels"], item["input_ids"])
    assert torch.equal(item["attention_mask"], torch.ones(4, dtype=torch.long))


def test_text_dataset_drop_overlength_rows(tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    _write_jsonl(data_path, [{"text": "abcdefgh"}, {"text": "ok"}])
    tokenizer = FakeTokenizer()

    dataset = TextDataset(data_path, tokenizer, max_length=4, overlength_strategy="drop")

    assert dataset.total_rows == 2
    assert dataset.dropped_overlength == 1
    assert len(dataset) == 1
    assert torch.equal(dataset[0]["input_ids"], torch.tensor(tokenizer("ok")["input_ids"], dtype=torch.long))
