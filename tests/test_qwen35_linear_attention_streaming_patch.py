from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_qwen35_linear_attention_sequence_shard import (  # noqa: E402
    _hidden_states,
    _qwen35_modules,
    _seed_module,
    _tiny_qwen35_linear_text_wrapper,
)
from training.long_context_qwen35 import patch_qwen35_linear_attention_for_streaming  # noqa: E402


_STREAM_SEGMENT_TOKENS = 64
_STREAM_SEQ_LEN = 130
_QWEN35_LINEAR_LAYER_COUNT = 4


def _linear_attn_layers(model: nn.Module) -> list[nn.Module]:
    return [layer.linear_attn for layer in model.model.layers]


def _first_linear_attn(model: nn.Module) -> nn.Module:
    return _linear_attn_layers(model)[0]


def test_qwen35_linear_stream_patch_rejects_invalid_segment_tokens() -> None:
    dummy = nn.Module()

    with pytest.raises(ValueError, match="positive"):
        patch_qwen35_linear_attention_for_streaming(dummy, segment_tokens=0)
    with pytest.raises(ValueError, match="positive"):
        patch_qwen35_linear_attention_for_streaming(dummy, segment_tokens=-64)
    with pytest.raises(ValueError, match="multiple of 64"):
        patch_qwen35_linear_attention_for_streaming(dummy, segment_tokens=96)


def test_qwen35_linear_stream_patch_matches_original_forward_and_is_idempotent() -> None:
    _qwen35_modules()
    model = _tiny_qwen35_linear_text_wrapper()
    _seed_module(model)
    linear_attn = _first_linear_attn(model)
    hidden = _hidden_states(_STREAM_SEQ_LEN)

    reference = linear_attn(hidden)
    patched = patch_qwen35_linear_attention_for_streaming(model, segment_tokens=_STREAM_SEGMENT_TOKENS)

    assert patched == list(range(_QWEN35_LINEAR_LAYER_COUNT))
    for module in _linear_attn_layers(model):
        assert module._qwen35_linear_stream_enabled is True
        assert module._qwen35_linear_stream_segment_tokens == _STREAM_SEGMENT_TOKENS
        assert hasattr(module, "_qwen35_linear_stream_original_forward")

    original_forward = linear_attn._qwen35_linear_stream_original_forward
    streamed = linear_attn(hidden)
    torch.testing.assert_close(streamed, reference, rtol=1e-5, atol=1e-5)

    patched_again = patch_qwen35_linear_attention_for_streaming(model, segment_tokens=_STREAM_SEGMENT_TOKENS)
    assert patched_again == patched
    assert linear_attn._qwen35_linear_stream_original_forward is original_forward


def test_qwen35_linear_stream_patch_falls_back_to_original_for_short_sequences() -> None:
    _qwen35_modules()
    model = _tiny_qwen35_linear_text_wrapper()
    _seed_module(model)
    linear_attn = _first_linear_attn(model)
    hidden = _hidden_states(_STREAM_SEGMENT_TOKENS)

    reference = linear_attn(hidden)
    patch_qwen35_linear_attention_for_streaming(model, segment_tokens=_STREAM_SEGMENT_TOKENS)
    patched = linear_attn(hidden)

    torch.testing.assert_close(patched, reference, rtol=0.0, atol=0.0)


def test_qwen35_linear_stream_patch_backward_matches_original_forward() -> None:
    _qwen35_modules()
    reference_model = _tiny_qwen35_linear_text_wrapper()
    _seed_module(reference_model)
    streamed_model = _tiny_qwen35_linear_text_wrapper()
    streamed_model.load_state_dict(reference_model.state_dict())

    reference_linear_attn = _first_linear_attn(reference_model)
    streamed_linear_attn = _first_linear_attn(streamed_model)
    patched = patch_qwen35_linear_attention_for_streaming(
        streamed_model, segment_tokens=_STREAM_SEGMENT_TOKENS
    )
    assert patched == list(range(_QWEN35_LINEAR_LAYER_COUNT))

    reference_hidden = _hidden_states(_STREAM_SEQ_LEN, requires_grad=True)
    streamed_hidden = reference_hidden.detach().clone().requires_grad_()

    reference_output = reference_linear_attn(reference_hidden)
    streamed_output = streamed_linear_attn(streamed_hidden)
    reference_loss = reference_output.square().mean()
    streamed_loss = streamed_output.square().mean()
    reference_loss.backward()
    streamed_loss.backward()

    torch.testing.assert_close(streamed_output, reference_output, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(streamed_hidden.grad, reference_hidden.grad, rtol=1e-4, atol=1e-5)

    names_to_check = [
        "in_proj_qkv.weight",
        "in_proj_z.weight",
        "in_proj_b.weight",
        "in_proj_a.weight",
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "norm.weight",
        "out_proj.weight",
    ]
    reference_params = dict(reference_linear_attn.named_parameters())
    streamed_params = dict(streamed_linear_attn.named_parameters())
    for name in names_to_check:
        assert reference_params[name].grad is not None, name
        assert streamed_params[name].grad is not None, name
        torch.testing.assert_close(
            streamed_params[name].grad,
            reference_params[name].grad,
            rtol=1e-4,
            atol=1e-5,
            msg=name,
        )


def test_qwen35_linear_stream_patch_matches_full_text_stack_forward_and_backward() -> None:
    _qwen35_modules()
    reference_model = _tiny_qwen35_linear_text_wrapper()
    _seed_module(reference_model)
    streamed_model = _tiny_qwen35_linear_text_wrapper()
    streamed_model.load_state_dict(reference_model.state_dict())

    patched = patch_qwen35_linear_attention_for_streaming(
        streamed_model, segment_tokens=_STREAM_SEGMENT_TOKENS
    )
    assert patched == list(range(_QWEN35_LINEAR_LAYER_COUNT))
    for layer in streamed_model.model.layers:
        assert layer.linear_attn._qwen35_linear_stream_enabled is True
        assert layer.linear_attn._qwen35_linear_stream_segment_tokens == _STREAM_SEGMENT_TOKENS

    reference_inputs = _hidden_states(_STREAM_SEQ_LEN, requires_grad=True)
    streamed_inputs = reference_inputs.detach().clone().requires_grad_()
    forward_kwargs = {
        "attention_mask": None,
        "use_cache": False,
        "output_attentions": False,
        "output_hidden_states": False,
        "return_dict": True,
    }

    reference_output = reference_model.model(inputs_embeds=reference_inputs, **forward_kwargs).last_hidden_state
    streamed_output = streamed_model.model(inputs_embeds=streamed_inputs, **forward_kwargs).last_hidden_state

    assert tuple(reference_output.shape) == (2, _STREAM_SEQ_LEN, 32)
    assert tuple(streamed_output.shape) == (2, _STREAM_SEQ_LEN, 32)
    torch.testing.assert_close(streamed_output, reference_output, rtol=2e-5, atol=2e-5)

    loss_weights = torch.linspace(
        -0.5,
        0.5,
        reference_output.numel(),
        dtype=reference_output.dtype,
        device=reference_output.device,
    ).reshape_as(reference_output)
    reference_loss = (reference_output * loss_weights).sum() / reference_output.numel()
    streamed_loss = (streamed_output * loss_weights).sum() / streamed_output.numel()
    reference_loss.backward()
    streamed_loss.backward()

    torch.testing.assert_close(streamed_inputs.grad, reference_inputs.grad, rtol=1e-4, atol=1e-5)

    reference_params = dict(reference_model.named_parameters())
    streamed_params = dict(streamed_model.named_parameters())
    assert reference_params.keys() == streamed_params.keys()
    for name, reference_param in reference_params.items():
        streamed_param = streamed_params[name]
        assert (streamed_param.grad is None) == (reference_param.grad is None), name
        if reference_param.grad is None:
            continue
        torch.testing.assert_close(
            streamed_param.grad,
            reference_param.grad,
            rtol=1e-4,
            atol=1e-5,
            msg=name,
        )
