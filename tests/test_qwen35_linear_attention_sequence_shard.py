from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# This module has two layers of linear-attention sharding parity tests:
#
# 1. An optional Qwen3Next GatedDeltaNet surrogate. Qwen3Next uses the *fused*
#    in_proj_qkvz/in_proj_ba layout, so it validates the shared linear-attention
#    ingredients (causal conv context, beta/a/g gates, chunked gated-delta
#    recurrent state, gated RMSNorm) only when its CPU-compatible reference path
#    is available. It does NOT validate the Qwen3.5 production projection layout.
# 2. Real Qwen3.5 GatedDeltaNet tests (skipped unless transformers.models.qwen3_5
#    is importable, e.g. the slm-coder-qwen35 env). These cover the production
#    *separate* in_proj_qkv/in_proj_z/in_proj_b/in_proj_a layout that
#    training/long_context_qwen35.py's streaming patch must match.


def _qwen3next_modules() -> tuple[Any, Any]:
    """Return Qwen3Next modules, skipping the surrogate tests if absent."""

    qwen_next = pytest.importorskip("transformers.models.qwen3_next.modeling_qwen3_next")
    qwen_next_config = pytest.importorskip("transformers.models.qwen3_next.configuration_qwen3_next")
    return qwen_next, qwen_next_config


def _skip_if_chunk_kernel_is_cpu_incompatible(module: torch.nn.Module) -> None:
    """Skip when the resolved torch chunk kernel rejects CPU tensors.

    In some transformers builds the *torch* gated-delta path is actually a
    Triton autograd function that raises on CPU inputs ("Pointer argument ...
    cannot be accessed from Triton (cpu tensor?)"). These layer-level parity
    tests run on CPU on purpose, so we skip cleanly rather than report a failure
    that is really an environment/kernel constraint, not a sharding bug.
    """

    probe = torch.zeros((1, 64, module.num_k_heads, module.head_k_dim), dtype=torch.float32)
    value = torch.zeros((1, 64, module.num_v_heads, module.head_v_dim), dtype=torch.float32)
    g = torch.zeros((1, 64, module.num_v_heads), dtype=torch.float32)
    beta = torch.zeros((1, 64, module.num_v_heads), dtype=torch.float32)
    query = probe.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    key = probe.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    try:
        module.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
    except (RuntimeError, ValueError, AssertionError) as exc:  # pragma: no cover - environment dependent
        message = str(exc).lower()
        if "triton" in message or "cpu tensor" in message or "cuda" in message:
            pytest.skip(f"Qwen3Next surrogate CPU chunk kernel is unavailable in this env: {exc}")
        raise


def _tiny_qwen3next_gated_delta_net() -> torch.nn.Module:
    """Instantiate a tiny CPU Qwen3Next GatedDeltaNet.

    Qwen3Next's GatedDeltaNet exercises the same linear-attention ingredients we
    need to validate (QKV causal conv context, beta/a/g gates, chunked
    gated-delta recurrent state, gated RMSNorm, and out projection) but with the
    *fused* in_proj_qkvz/in_proj_ba layout, not the Qwen3.5 production layout.
    """

    qwen_next, qwen_next_config = _qwen3next_modules()
    # Some environments expose a fused Triton gated RMSNorm for Qwen3Next that
    # cannot run on CPU tensors. Force the CPU reference norm for these CPU
    # layer-level parity tests.
    qwen_next.FusedRMSNormGated = None
    config = qwen_next_config.Qwen3NextConfig(
        hidden_size=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
    )
    module = qwen_next.Qwen3NextGatedDeltaNet(config, layer_idx=0).to(dtype=torch.float32)
    # Use the module's named reference chunk function when available. In some
    # environments that symbol still dispatches through a CPU-incompatible Triton
    # path, so Qwen3Next tests probe and skip narrowly if execution is impossible.
    module.causal_conv1d_fn = None
    module.chunk_gated_delta_rule = qwen_next.torch_chunk_gated_delta_rule
    module.recurrent_gated_delta_rule = qwen_next.torch_recurrent_gated_delta_rule
    module.eval()
    return module


def _qwen35_modules() -> tuple[Any, Any]:
    """Return real Qwen3.5 modules, skipping only Qwen3.5-specific tests if absent."""

    qwen35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    qwen35_config = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    return qwen35, qwen35_config


def _tiny_qwen35_gated_delta_net() -> torch.nn.Module:
    """Instantiate a tiny CPU real-layout Qwen3.5 GatedDeltaNet.

    Unlike the Qwen3Next surrogate above, this covers the production Qwen3.5
    separate projection layout used by training/long_context_qwen35.py:
    in_proj_qkv, in_proj_z, in_proj_b, and in_proj_a.
    """

    qwen35, qwen35_config = _qwen35_modules()
    # The optional fused gated RMSNorm path constructs on torch.cuda.current_device().
    # Force the CPU reference norm for layer-level parity tests.
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=1,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
    )
    module = qwen35.Qwen3_5GatedDeltaNet(config, layer_idx=0).to(dtype=torch.float32)
    _force_qwen35_cpu_reference_linear_attention(module, qwen35)
    module.eval()
    return module


def _force_qwen35_cpu_reference_linear_attention(module: torch.nn.Module, qwen35: Any) -> None:
    module.causal_conv1d_fn = None
    module.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
    module.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule


class _TinyQwen35Wrapper(torch.nn.Module):
    def __init__(self, text_model: torch.nn.Module) -> None:
        super().__init__()
        self.model = text_model


def _tiny_qwen35_linear_text_wrapper() -> torch.nn.Module:
    """Build a tiny real Qwen3.5 text model wrapper for production patch tests."""

    qwen35, qwen35_config = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        layer_types=["linear_attention"] * 4,
    )
    text_model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    for layer in text_model.layers:
        _force_qwen35_cpu_reference_linear_attention(layer.linear_attn, qwen35)
    text_model.eval()
    return _TinyQwen35Wrapper(text_model)


def _seed_module(module: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(123456)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("A_log"):
                param.copy_(torch.rand(param.shape, generator=gen, dtype=param.dtype) * 0.2 - 1.0)
            elif name.endswith("dt_bias"):
                param.copy_(torch.rand(param.shape, generator=gen, dtype=param.dtype) * 0.2)
            elif param.ndim == 1:
                param.copy_(torch.rand(param.shape, generator=gen, dtype=param.dtype) * 0.2 + 0.9)
            else:
                param.copy_((torch.rand(param.shape, generator=gen, dtype=param.dtype) - 0.5) * 0.25)


def _hidden_states(seq_len: int, *, requires_grad: bool = False) -> torch.Tensor:
    gen = torch.Generator().manual_seed(654321 + seq_len)
    hidden = (torch.rand((2, seq_len, 32), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.requires_grad_(requires_grad)


def _run_qwen3next_gated_delta_sharded_reference(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen_next: Any,
    shard_lengths: list[int],
    carry_conv_context: bool = True,
    carry_recurrent_state: bool = True,
) -> torch.Tensor:
    """Run real Qwen3Next GatedDeltaNet math over sequence shards.

    This intentionally mirrors the installed module's forward path, but carries
    the two stateful boundaries between shards:
    - raw pre-conv QKV context of length conv_kernel_size - 1;
    - chunked gated-delta recurrent state from output_final_state=True.

    Exact parity with the chunk kernel is only expected when shard boundaries are
    64-aligned, because torch_chunk_gated_delta_rule pads each call to 64.
    """

    assert sum(shard_lengths) == hidden_states.shape[1]
    hidden_states = qwen_next.apply_mask_to_padding_states(hidden_states, None)
    batch_size = hidden_states.shape[0]
    outputs: list[torch.Tensor] = []
    conv_context: torch.Tensor | None = None
    recurrent_state: torch.Tensor | None = None
    offset = 0

    for shard_len in shard_lengths:
        segment_hidden = hidden_states[:, offset : offset + shard_len, :]
        offset += shard_len

        projected_states_qkvz = module.in_proj_qkvz(segment_hidden)
        projected_states_ba = module.in_proj_ba(segment_hidden)
        query, key, value, z, b, a = module.fix_query_key_value_ordering(
            projected_states_qkvz,
            projected_states_ba,
        )
        query, key, value = (x.reshape(x.shape[0], x.shape[1], -1) for x in (query, key, value))

        mixed_qkv_input = torch.cat((query, key, value), dim=-1).transpose(1, 2)
        if carry_conv_context and conv_context is not None:
            mixed_qkv_for_conv = torch.cat([conv_context, mixed_qkv_input], dim=-1)
        else:
            mixed_qkv_for_conv = mixed_qkv_input

        mixed_qkv_segment = F.silu(module.conv1d(mixed_qkv_for_conv)[:, :, : mixed_qkv_for_conv.shape[-1]])
        if carry_conv_context and module.conv_kernel_size > 1:
            conv_context = mixed_qkv_for_conv[:, :, -(module.conv_kernel_size - 1) :]
        else:
            conv_context = None
        mixed_qkv_segment = mixed_qkv_segment[:, :, -shard_len:].transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv_segment,
            [module.key_dim, module.key_dim, module.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, shard_len, -1, module.head_k_dim)
        key = key.reshape(batch_size, shard_len, -1, module.head_k_dim)
        value = value.reshape(batch_size, shard_len, -1, module.head_v_dim)

        beta = b.sigmoid()
        g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
        if module.num_v_heads // module.num_k_heads > 1:
            query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
            key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)

        core_attn_out, next_recurrent_state = module.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state if carry_recurrent_state else None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        recurrent_state = next_recurrent_state if carry_recurrent_state else None

        z_shape_og = z.shape
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z_flat = z.reshape(-1, z.shape[-1])
        core_attn_out = module.norm(core_attn_out, z_flat)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1)
        outputs.append(module.out_proj(core_attn_out))

    return torch.cat(outputs, dim=1)


def _assert_active_backend_qwen3next(module: torch.nn.Module, qwen_next: Any) -> None:
    assert module.causal_conv1d_fn is None
    assert module.chunk_gated_delta_rule is qwen_next.torch_chunk_gated_delta_rule
    assert module.recurrent_gated_delta_rule is qwen_next.torch_recurrent_gated_delta_rule
    assert module.num_v_heads > module.num_k_heads


def test_qwen3next_gated_delta_sharded_forward_matches_full_on_chunk_boundary() -> None:
    qwen_next, _ = _qwen3next_modules()
    module = _tiny_qwen3next_gated_delta_net()
    _seed_module(module)
    _assert_active_backend_qwen3next(module, qwen_next)
    _skip_if_chunk_kernel_is_cpu_incompatible(module)
    hidden = _hidden_states(128)

    full = module(hidden)
    sharded = _run_qwen3next_gated_delta_sharded_reference(
        module, hidden, qwen_next=qwen_next, shard_lengths=[64, 64]
    )

    torch.testing.assert_close(sharded, full, rtol=1e-5, atol=1e-5)


def test_qwen3next_gated_delta_sharded_forward_matches_full_with_final_tail() -> None:
    qwen_next, _ = _qwen3next_modules()
    module = _tiny_qwen3next_gated_delta_net()
    _seed_module(module)
    _assert_active_backend_qwen3next(module, qwen_next)
    _skip_if_chunk_kernel_is_cpu_incompatible(module)
    hidden = _hidden_states(130)

    full = module(hidden)
    sharded = _run_qwen3next_gated_delta_sharded_reference(
        module, hidden, qwen_next=qwen_next, shard_lengths=[64, 64, 2]
    )

    torch.testing.assert_close(sharded, full, rtol=1e-5, atol=1e-5)


def test_qwen3next_gated_delta_sharded_forward_needs_conv_and_recurrent_context() -> None:
    qwen_next, _ = _qwen3next_modules()
    module = _tiny_qwen3next_gated_delta_net()
    _seed_module(module)
    _skip_if_chunk_kernel_is_cpu_incompatible(module)
    hidden = _hidden_states(128)
    full = module(hidden)

    without_conv = _run_qwen3next_gated_delta_sharded_reference(
        module,
        hidden,
        qwen_next=qwen_next,
        shard_lengths=[64, 64],
        carry_conv_context=False,
        carry_recurrent_state=True,
    )
    without_recurrent = _run_qwen3next_gated_delta_sharded_reference(
        module,
        hidden,
        qwen_next=qwen_next,
        shard_lengths=[64, 64],
        carry_conv_context=True,
        carry_recurrent_state=False,
    )

    assert (without_conv - full).abs().max() > 1e-7
    assert (without_recurrent - full).abs().max() > 1e-7


def test_qwen3next_gated_delta_sharded_backward_matches_full_on_chunk_boundary() -> None:
    qwen_next, _ = _qwen3next_modules()
    full_module = _tiny_qwen3next_gated_delta_net()
    _seed_module(full_module)
    _skip_if_chunk_kernel_is_cpu_incompatible(full_module)
    sharded_module = _tiny_qwen3next_gated_delta_net()
    sharded_module.load_state_dict(full_module.state_dict())

    full_hidden = _hidden_states(128, requires_grad=True)
    sharded_hidden = full_hidden.detach().clone().requires_grad_()

    full_output = full_module(full_hidden)
    sharded_output = _run_qwen3next_gated_delta_sharded_reference(
        sharded_module,
        sharded_hidden,
        qwen_next=qwen_next,
        shard_lengths=[64, 64],
    )

    full_loss = full_output.square().mean()
    sharded_loss = sharded_output.square().mean()
    full_loss.backward()
    sharded_loss.backward()

    torch.testing.assert_close(sharded_output, full_output, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sharded_hidden.grad, full_hidden.grad, rtol=1e-4, atol=1e-5)

    names_to_check = [
        "in_proj_qkvz.weight",
        "in_proj_ba.weight",
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "out_proj.weight",
    ]
    full_params = dict(full_module.named_parameters())
    sharded_params = dict(sharded_module.named_parameters())
    for name in names_to_check:
        assert full_params[name].grad is not None, name
        assert sharded_params[name].grad is not None, name
        torch.testing.assert_close(
            sharded_params[name].grad,
            full_params[name].grad,
            rtol=1e-4,
            atol=1e-5,
            msg=name,
        )


# ---------------------------------------------------------------------------
# Real Qwen3.5 production-layout tests.
#
# Unlike the Qwen3Next surrogate above, these exercise the actual Qwen3.5
# GatedDeltaNet with its *separate* projection layout (in_proj_qkv / in_proj_z /
# in_proj_b / in_proj_a) and the Qwen3.5 gated RMSNorm, which is the layout that
# training/long_context_qwen35.py's streaming patch must match. They skip
# cleanly when transformers.models.qwen3_5 is not importable.
# ---------------------------------------------------------------------------


def _run_qwen35_gated_delta_sharded_reference(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen35: Any,
    shard_lengths: list[int],
    carry_conv_context: bool = True,
    carry_recurrent_state: bool = True,
) -> torch.Tensor:
    """Run real Qwen3.5 GatedDeltaNet math over sequence shards.

    Mirrors Qwen3_5GatedDeltaNet.forward but carries the two stateful boundaries
    between shards (raw pre-conv QKV conv context and the chunked gated-delta
    recurrent state). The separate in_proj_qkv/in_proj_z/in_proj_b/in_proj_a
    projections are the key difference from the Qwen3Next surrogate.

    Exact parity with the chunk kernel is only expected when shard boundaries are
    64-aligned, because torch_chunk_gated_delta_rule pads each call to 64.
    """

    assert sum(shard_lengths) == hidden_states.shape[1]
    hidden_states = qwen35.apply_mask_to_padding_states(hidden_states, None)
    batch_size = hidden_states.shape[0]
    outputs: list[torch.Tensor] = []
    conv_context: torch.Tensor | None = None
    recurrent_state: torch.Tensor | None = None
    offset = 0

    for shard_len in shard_lengths:
        segment_hidden = hidden_states[:, offset : offset + shard_len, :]
        offset += shard_len

        mixed_qkv_input = module.in_proj_qkv(segment_hidden).transpose(1, 2)
        z = module.in_proj_z(segment_hidden).reshape(batch_size, shard_len, -1, module.head_v_dim)
        b = module.in_proj_b(segment_hidden)
        a = module.in_proj_a(segment_hidden)

        if carry_conv_context and conv_context is not None:
            mixed_qkv_for_conv = torch.cat([conv_context, mixed_qkv_input], dim=-1)
        else:
            mixed_qkv_for_conv = mixed_qkv_input

        mixed_qkv_segment = F.silu(module.conv1d(mixed_qkv_for_conv)[:, :, : mixed_qkv_for_conv.shape[-1]])
        if carry_conv_context and module.conv_kernel_size > 1:
            conv_context = mixed_qkv_for_conv[:, :, -(module.conv_kernel_size - 1) :]
        else:
            conv_context = None
        mixed_qkv_segment = mixed_qkv_segment[:, :, -shard_len:].transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv_segment,
            [module.key_dim, module.key_dim, module.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, shard_len, -1, module.head_k_dim)
        key = key.reshape(batch_size, shard_len, -1, module.head_k_dim)
        value = value.reshape(batch_size, shard_len, -1, module.head_v_dim)

        beta = b.sigmoid()
        g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
        if module.num_v_heads // module.num_k_heads > 1:
            query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
            key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)

        core_attn_out, next_recurrent_state = module.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state if carry_recurrent_state else None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        recurrent_state = next_recurrent_state if carry_recurrent_state else None

        core_attn_out = core_attn_out.reshape(-1, module.head_v_dim)
        z_flat = z.reshape(-1, module.head_v_dim)
        core_attn_out = module.norm(core_attn_out, z_flat)
        core_attn_out = core_attn_out.reshape(batch_size, shard_len, -1)
        outputs.append(module.out_proj(core_attn_out))

    return torch.cat(outputs, dim=1)


def _assert_active_backend_qwen35(module: torch.nn.Module, qwen35: Any) -> None:
    assert module.causal_conv1d_fn is None
    assert module.chunk_gated_delta_rule is qwen35.torch_chunk_gated_delta_rule
    assert module.recurrent_gated_delta_rule is qwen35.torch_recurrent_gated_delta_rule
    assert module.num_v_heads > module.num_k_heads
    # Confirm the production separate-projection layout is actually present.
    for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
        assert hasattr(module, proj), proj
    assert not hasattr(module, "in_proj_qkvz")


def test_qwen35_gated_delta_sharded_forward_matches_full_on_chunk_boundary() -> None:
    qwen35, _ = _qwen35_modules()
    module = _tiny_qwen35_gated_delta_net()
    _seed_module(module)
    _assert_active_backend_qwen35(module, qwen35)
    hidden = _hidden_states(128)

    full = module(hidden)
    sharded = _run_qwen35_gated_delta_sharded_reference(
        module, hidden, qwen35=qwen35, shard_lengths=[64, 64]
    )

    torch.testing.assert_close(sharded, full, rtol=1e-5, atol=1e-5)


def test_qwen35_gated_delta_sharded_forward_matches_full_with_final_tail() -> None:
    qwen35, _ = _qwen35_modules()
    module = _tiny_qwen35_gated_delta_net()
    _seed_module(module)
    _assert_active_backend_qwen35(module, qwen35)
    hidden = _hidden_states(130)

    full = module(hidden)
    sharded = _run_qwen35_gated_delta_sharded_reference(
        module, hidden, qwen35=qwen35, shard_lengths=[64, 64, 2]
    )

    torch.testing.assert_close(sharded, full, rtol=1e-5, atol=1e-5)


def test_qwen35_gated_delta_sharded_forward_needs_conv_and_recurrent_context() -> None:
    qwen35, _ = _qwen35_modules()
    module = _tiny_qwen35_gated_delta_net()
    _seed_module(module)
    hidden = _hidden_states(128)
    full = module(hidden)

    without_conv = _run_qwen35_gated_delta_sharded_reference(
        module,
        hidden,
        qwen35=qwen35,
        shard_lengths=[64, 64],
        carry_conv_context=False,
        carry_recurrent_state=True,
    )
    without_recurrent = _run_qwen35_gated_delta_sharded_reference(
        module,
        hidden,
        qwen35=qwen35,
        shard_lengths=[64, 64],
        carry_conv_context=True,
        carry_recurrent_state=False,
    )

    assert (without_conv - full).abs().max() > 1e-7
    assert (without_recurrent - full).abs().max() > 1e-7


def test_qwen35_gated_delta_sharded_backward_matches_full_on_chunk_boundary() -> None:
    qwen35, _ = _qwen35_modules()
    full_module = _tiny_qwen35_gated_delta_net()
    _seed_module(full_module)
    sharded_module = _tiny_qwen35_gated_delta_net()
    sharded_module.load_state_dict(full_module.state_dict())

    full_hidden = _hidden_states(128, requires_grad=True)
    sharded_hidden = full_hidden.detach().clone().requires_grad_()

    full_output = full_module(full_hidden)
    sharded_output = _run_qwen35_gated_delta_sharded_reference(
        sharded_module,
        sharded_hidden,
        qwen35=qwen35,
        shard_lengths=[64, 64],
    )

    full_loss = full_output.square().mean()
    sharded_loss = sharded_output.square().mean()
    full_loss.backward()
    sharded_loss.backward()

    torch.testing.assert_close(sharded_output, full_output, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sharded_hidden.grad, full_hidden.grad, rtol=1e-4, atol=1e-5)

    # The separate projections are the whole point of the real-layout test: each
    # of in_proj_qkv/in_proj_z/in_proj_b/in_proj_a plus the gated norm must
    # receive a gradient that matches the full forward.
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
    full_params = dict(full_module.named_parameters())
    sharded_params = dict(sharded_module.named_parameters())
    for name in names_to_check:
        assert full_params[name].grad is not None, name
        assert sharded_params[name].grad is not None, name
        torch.testing.assert_close(
            sharded_params[name].grad,
            full_params[name].grad,
            rtol=1e-4,
            atol=1e-5,
            msg=name,
        )
