from __future__ import annotations

import datetime as dt
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.qwen35_sequence_parallel import (  # noqa: E402
    Qwen35LayerPlanEntry,
    qwen35_stack_boundary_numel,
    run_qwen35_decoder_stack_causal_chain,
    run_qwen35_layer_plan_staged_backward,
)
from training.sequence_parallel_primitives import sequence_shard_for_rank  # noqa: E402
from tests.test_qwen35_linear_attention_sequence_shard import _qwen35_modules, _seed_module  # noqa: E402


_BATCH = 1
_HIDDEN = 32
_HANDOFF_ID = 91001
_GRAD_RTOL = 1e-4
_GRAD_ATOL = 1e-5


class _FakeLinearAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_dim = 4
        self.conv_kernel_size = 3
        self.num_v_heads = 4
        self.head_k_dim = 4
        self.head_v_dim = 4


class _FakeQwenLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = _FakeLinearAttention()


class _NotALayer(torch.nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # pragma: no cover - never reached
        return hidden


def _fake_layers() -> torch.nn.ModuleList:
    return torch.nn.ModuleList([_FakeQwenLayer()])


def _tiny_all_linear_qwen35_text_model(*, num_layers: int = 1) -> torch.nn.Module:
    qwen35, qwen35_config = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=num_layers,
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
        layer_types=["linear_attention"] * num_layers,
    )
    config._attn_implementation = "eager"
    model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    for layer in model.layers:
        linear_attn = layer.linear_attn
        linear_attn.causal_conv1d_fn = None
        linear_attn.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
        linear_attn.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule
    model.eval()
    return model


def _hidden_states(seq_len: int, *, requires_grad: bool = False) -> torch.Tensor:
    gen = torch.Generator().manual_seed(271828 + seq_len)
    hidden = (torch.rand((_BATCH, seq_len, _HIDDEN), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.requires_grad_(requires_grad)


def _run_full_linear_stack(model: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    out = hidden
    for layer in model.layers:
        out = layer(
            out,
            position_embeddings=None,
            attention_mask=None,
            past_key_values=None,
        )
    return out


def _tensor_metadata(tensor: torch.Tensor | None) -> dict[str, Any] | None:
    if tensor is None:
        return None
    return {
        "shape": tuple(tensor.shape),
        "numel": tensor.numel(),
        "dtype": str(tensor.dtype),
        "device_type": tensor.device.type,
        "requires_grad": tensor.requires_grad,
    }


def _reference_result(*, seq_len: int, num_layers: int) -> dict[str, Any]:
    model = _tiny_all_linear_qwen35_text_model(num_layers=num_layers)
    _seed_module(model)
    hidden = _hidden_states(seq_len, requires_grad=True)
    output = _run_full_linear_stack(model, hidden)
    loss = output.square().sum() / output.numel()
    loss.backward()
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "input_grad": hidden.grad.detach(),
        "param_grads": {
            name: param.grad.detach() if param.grad is not None else torch.zeros_like(param.detach())
            for name, param in model.named_parameters()
        },
    }


def test_qwen35_causal_stack_executor_world_size_one_matches_full_linear_stack() -> None:
    qwen35, _ = _qwen35_modules()
    model = _tiny_all_linear_qwen35_text_model(num_layers=2)
    _seed_module(model)
    local_hidden = _hidden_states(64, requires_grad=True)

    result = run_qwen35_decoder_stack_causal_chain(
        model.layers,
        local_hidden,
        qwen35=qwen35,
        batch_size=_BATCH,
        rank=0,
        world_size=1,
        handoff_id=_HANDOFF_ID,
    )
    reference = _run_full_linear_stack(model, local_hidden)

    torch.testing.assert_close(result.local_hidden, reference, rtol=1e-5, atol=1e-5)
    assert result.received_boundary_states is None
    assert result.received_packed_boundary_state is None
    assert result.boundary_states is not None
    assert result.packed_boundary_state is not None
    assert result.packed_boundary_state.numel() == qwen35_stack_boundary_numel(model.layers, batch_size=_BATCH)
    assert result.backward_handoff.trigger is None
    assert result.backward_handoff.placeholder is None
    assert result.backward_handoff.triggers == ()
    assert result.backward_handoff.placeholders == ()


@pytest.mark.parametrize(
    ("layers", "local_hidden", "rank", "world_size", "batch_size", "message"),
    [
        (torch.nn.ModuleList([]), torch.empty((_BATCH, 64, _HIDDEN), requires_grad=True), 0, 1, _BATCH, "at least one"),
        (_fake_layers(), torch.empty((64, _HIDDEN), requires_grad=True), 0, 1, _BATCH, "local_hidden must have shape"),
        (_fake_layers(), torch.empty((_BATCH, 64, _HIDDEN), requires_grad=True), 0, 0, _BATCH, "world_size must be positive"),
        (_fake_layers(), torch.empty((_BATCH, 64, _HIDDEN), requires_grad=True), 1, 1, _BATCH, "rank must be in"),
        (_fake_layers(), torch.empty((_BATCH, 64, _HIDDEN), requires_grad=True), 0, 1, 0, "batch_size must be positive"),
        (_fake_layers(), torch.empty((_BATCH, 64, _HIDDEN), requires_grad=True), 0, 1, _BATCH + 1, "does not match"),
    ],
)
def test_qwen35_causal_stack_executor_rejects_invalid_inputs(
    layers: torch.nn.ModuleList,
    local_hidden: torch.Tensor,
    rank: int,
    world_size: int,
    batch_size: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        run_qwen35_decoder_stack_causal_chain(
            layers,
            local_hidden,
            qwen35=None,
            batch_size=batch_size,
            rank=rank,
            world_size=world_size,
            handoff_id=_HANDOFF_ID,
        )


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_three_rank_gloo_qwen35_causal_stack_executor_matches_full_reference() -> None:
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")
    _qwen35_modules()

    world_size = 3
    seq_len = 192
    num_layers = 1
    reference = _reference_result(seq_len=seq_len, num_layers=num_layers)
    with tempfile.TemporaryDirectory() as tmpdir:
        result_prefix = Path(tmpdir) / "qwen35_causal_stack"
        _run_distributed_causal_case(
            Path(tmpdir),
            result_prefix,
            world_size=world_size,
            seq_len=seq_len,
            num_layers=num_layers,
            timeout_seconds=180.0,
        )
        results = [torch.load(f"{result_prefix}.rank{rank}.pt", weights_only=False) for rank in range(world_size)]

    _assert_distributed_results(results, reference, seq_len=seq_len, num_layers=num_layers)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_four_rank_gloo_qwen35_causal_stack_executor_matches_full_reference() -> None:
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")
    _qwen35_modules()

    world_size = 4
    seq_len = 256
    num_layers = 1
    reference = _reference_result(seq_len=seq_len, num_layers=num_layers)
    with tempfile.TemporaryDirectory() as tmpdir:
        result_prefix = Path(tmpdir) / "qwen35_causal_stack"
        _run_distributed_causal_case(
            Path(tmpdir),
            result_prefix,
            world_size=world_size,
            seq_len=seq_len,
            num_layers=num_layers,
            timeout_seconds=240.0,
        )
        results = [torch.load(f"{result_prefix}.rank{rank}.pt", weights_only=False) for rank in range(world_size)]

    _assert_distributed_results(results, reference, seq_len=seq_len, num_layers=num_layers)


def _run_distributed_causal_case(
    tmpdir: Path,
    result_prefix: Path,
    *,
    world_size: int,
    seq_len: int,
    num_layers: int,
    timeout_seconds: float,
) -> None:
    init_method = f"file://{tmpdir / f'rdzv_qwen35_causal_stack_{world_size}'}"
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=_causal_worker,
            args=(rank, world_size, seq_len, num_layers, init_method, str(result_prefix)),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + timeout_seconds
    try:
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        alive = [process for process in processes if process.is_alive()]
        if alive:
            for process in alive:
                process.terminate()
            for process in alive:
                process.join(5.0)
            for process in alive:
                if process.is_alive():
                    process.kill()
                    process.join(5.0)
            pytest.fail(f"Qwen3.5 causal stack executor case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 causal stack executor case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5.0)


def _causal_worker(
    rank: int,
    world_size: int,
    seq_len: int,
    num_layers: int,
    init_method: str,
    result_prefix: str,
) -> None:
    torch.set_num_threads(1)
    initialized = False
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=90),
        )
        initialized = True
        qwen35, _ = _qwen35_modules()
        model = _tiny_all_linear_qwen35_text_model(num_layers=num_layers)
        _seed_module(model)
        params = dict(model.named_parameters())

        full_hidden = _hidden_states(seq_len)
        shard = sequence_shard_for_rank(seq_len, world_size, rank)
        local_hidden = full_hidden[:, shard.start : shard.end, :].contiguous().detach().requires_grad_()
        result = run_qwen35_decoder_stack_causal_chain(
            model.layers,
            local_hidden,
            qwen35=qwen35,
            batch_size=_BATCH,
            rank=rank,
            world_size=world_size,
            group=dist.group.WORLD,
            handoff_id=_HANDOFF_ID,
        )
        loss = result.local_hidden.square().sum() / (_BATCH * seq_len * _HIDDEN)
        input_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name=f"rank{rank}-causal-stack",
                    kind="linear_attention",
                    input=local_hidden,
                    output=None,
                    params=tuple(model.layers.parameters()),
                    handoff=result.backward_handoff,
                )
            ],
            loss=loss,
        )
        assert input_grad is not None
        param_grads = {
            name: param.grad.detach() if param.grad is not None else torch.zeros_like(param.detach())
            for name, param in params.items()
        }
        torch.save(
            {
                "rank": rank,
                "world_size": world_size,
                "seq_len": seq_len,
                "output": result.local_hidden.detach(),
                "loss": loss.detach(),
                "input_grad": input_grad.detach(),
                "param_grads": param_grads,
                "trigger": _tensor_metadata(result.backward_handoff.trigger),
                "placeholder": _tensor_metadata(result.backward_handoff.placeholder),
                "trigger_count": len(result.backward_handoff.triggers),
                "placeholder_count": len(result.backward_handoff.placeholders),
                "received_present": result.received_boundary_states is not None,
                "received_packed": result.received_packed_boundary_state.detach()
                if result.received_packed_boundary_state is not None
                else None,
                "packed": result.packed_boundary_state.detach() if result.packed_boundary_state is not None else None,
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if initialized:
            dist.destroy_process_group()


def _assert_distributed_results(
    results: list[dict[str, Any]],
    reference: dict[str, Any],
    *,
    seq_len: int,
    num_layers: int,
) -> None:
    del num_layers
    world_size = len(results)
    shard_len = seq_len // world_size
    boundary_numel = qwen35_stack_boundary_numel(_tiny_all_linear_qwen35_text_model(num_layers=1).layers, batch_size=_BATCH)
    for rank, result in enumerate(sorted(results, key=lambda item: item["rank"])):
        assert result["rank"] == rank
        assert result["world_size"] == world_size
        assert result["seq_len"] == seq_len
        assert result["trigger_count"] == 0
        assert result["placeholder_count"] == 0
        start = rank * shard_len
        end = start + shard_len
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["input_grad"], reference["input_grad"][:, start:end, :], rtol=_GRAD_RTOL, atol=_GRAD_ATOL)
        assert result["received_present"] is (rank > 0)
        _assert_role_metadata(result["trigger"], present=rank < world_size - 1, numel=boundary_numel)
        _assert_role_metadata(result["placeholder"], present=rank > 0, numel=boundary_numel)
        if rank == world_size - 1:
            assert result["packed"] is None
        else:
            assert result["packed"] is not None
            assert tuple(result["packed"].shape) == (boundary_numel,)
        if rank == 0:
            assert result["received_packed"] is None
        else:
            assert result["received_packed"] is not None
            assert tuple(result["received_packed"].shape) == (boundary_numel,)

    total_loss = sum(result["loss"] for result in results)
    torch.testing.assert_close(total_loss, reference["loss"], rtol=1e-5, atol=1e-5)
    for name, reference_grad in reference["param_grads"].items():
        summed = sum((result["param_grads"][name] for result in results), torch.zeros_like(reference_grad))
        torch.testing.assert_close(summed, reference_grad, rtol=_GRAD_RTOL, atol=_GRAD_ATOL, msg=name)


def _assert_role_metadata(metadata: dict[str, Any] | None, *, present: bool, numel: int) -> None:
    if not present:
        assert metadata is None
        return
    assert metadata is not None
    assert metadata["shape"] == (numel,)
    assert metadata["numel"] == numel
    assert metadata["dtype"] == "torch.float32"
    assert metadata["device_type"] == "cpu"
    assert metadata["requires_grad"] is True
