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
    pack_qwen35_stack_boundary_state,
    qwen35_stack_boundary_numel,
    qwen35_stack_previous_rank_chain_handoff,
    run_qwen35_layer_plan_staged_backward,
)


_BATCH = 2
_HANDOFF_ID = 88001


class _FakeLinearAttention(torch.nn.Module):
    def __init__(
        self,
        *,
        conv_dim: int,
        conv_kernel_size: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
    ) -> None:
        super().__init__()
        self.conv_dim = conv_dim
        self.conv_kernel_size = conv_kernel_size
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim


class _FakeQwenLayer(torch.nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.linear_attn = _FakeLinearAttention(
            conv_dim=3 + index,
            conv_kernel_size=3,
            num_v_heads=2,
            head_k_dim=2 + index,
            head_v_dim=3,
        )


def _fake_layers() -> torch.nn.ModuleList:
    return torch.nn.ModuleList([_FakeQwenLayer(0), _FakeQwenLayer(1)])


def _boundary_states_for_rank(
    rank: int,
    *,
    dtype: torch.dtype = torch.float64,
    requires_grad: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    layers = _fake_layers()
    states = []
    cursor = 1.0 + 100.0 * rank
    for layer_index, layer in enumerate(layers):
        conv_shape = (_BATCH, layer.linear_attn.conv_dim, layer.linear_attn.conv_kernel_size - 1)
        recurrent_shape = (
            _BATCH,
            layer.linear_attn.num_v_heads,
            layer.linear_attn.head_k_dim,
            layer.linear_attn.head_v_dim,
        )
        conv_numel = int(torch.tensor(conv_shape).prod().item())
        recurrent_numel = int(torch.tensor(recurrent_shape).prod().item())
        conv = torch.arange(cursor, cursor + conv_numel, dtype=dtype).reshape(conv_shape) / (10.0 + layer_index)
        cursor += conv_numel
        recurrent = torch.arange(cursor, cursor + recurrent_numel, dtype=dtype).reshape(recurrent_shape) / (20.0 + layer_index)
        cursor += recurrent_numel
        if requires_grad:
            conv = conv.clone().detach().requires_grad_()
            recurrent = recurrent.clone().detach().requires_grad_()
        states.append((conv, recurrent))
    return states


def _packed_boundary_for_rank(rank: int, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return pack_qwen35_stack_boundary_state(_boundary_states_for_rank(rank, dtype=dtype))


def _remote_weight_for_rank(rank: int, numel: int, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    base = torch.linspace(-0.75, 0.85, numel, dtype=dtype)
    return base + rank * 0.125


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


def _structured_state_payload(states: list[tuple[torch.Tensor, torch.Tensor]] | None) -> list[dict[str, Any]] | None:
    if states is None:
        return None
    payload = []
    for conv_context, recurrent_state in states:
        payload.append(
            {
                "conv": conv_context.detach(),
                "recurrent": recurrent_state.detach(),
                "conv_shape": tuple(conv_context.shape),
                "recurrent_shape": tuple(recurrent_state.shape),
                "conv_dtype": str(conv_context.dtype),
                "recurrent_dtype": str(recurrent_state.dtype),
                "conv_device_type": conv_context.device.type,
                "recurrent_device_type": recurrent_state.device.type,
                "conv_requires_grad": conv_context.requires_grad,
                "recurrent_requires_grad": recurrent_state.requires_grad,
            }
        )
    return payload


def _structured_grad_payload(states: list[tuple[torch.Tensor, torch.Tensor]]) -> list[dict[str, torch.Tensor | None]]:
    payload = []
    for conv_context, recurrent_state in states:
        payload.append(
            {
                "conv_grad": conv_context.grad.detach() if conv_context.grad is not None else None,
                "recurrent_grad": recurrent_state.grad.detach() if recurrent_state.grad is not None else None,
            }
        )
    return payload


def _split_flat_stack_tensor(flat: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    states = []
    offset = 0
    for layer in _fake_layers():
        conv_shape = (_BATCH, layer.linear_attn.conv_dim, layer.linear_attn.conv_kernel_size - 1)
        recurrent_shape = (
            _BATCH,
            layer.linear_attn.num_v_heads,
            layer.linear_attn.head_k_dim,
            layer.linear_attn.head_v_dim,
        )
        conv_numel = int(torch.tensor(conv_shape).prod().item())
        recurrent_numel = int(torch.tensor(recurrent_shape).prod().item())
        conv = flat[offset : offset + conv_numel].reshape(conv_shape)
        offset += conv_numel
        recurrent = flat[offset : offset + recurrent_numel].reshape(recurrent_shape)
        offset += recurrent_numel
        states.append((conv, recurrent))
    assert offset == flat.numel()
    return states


def _expected_boundary_grad_for_rank(rank: int, world_size: int, numel: int) -> torch.Tensor:
    expected = _remote_weight_for_rank(rank, numel)
    if rank < world_size - 1:
        expected = expected + _remote_weight_for_rank(rank + 1, numel)
    return expected


def test_qwen35_stack_chain_handoff_world_size_one_is_local_noop() -> None:
    layers = _fake_layers()
    boundary_states = _boundary_states_for_rank(0, requires_grad=True)

    result = qwen35_stack_previous_rank_chain_handoff(
        layers,
        boundary_states,
        batch_size=_BATCH,
        rank=0,
        world_size=1,
        handoff_id=_HANDOFF_ID,
    )

    assert result.received_boundary_states is None
    assert result.backward_handoff.trigger is None
    assert result.backward_handoff.placeholder is None
    assert result.backward_handoff.triggers == ()
    assert result.backward_handoff.placeholders == ()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda states: states.pop(), "got 1 boundary states"),
        (lambda states: states.__setitem__(0, (states[0][0].reshape(-1), states[0][1])), "conv_context shape"),
        (lambda states: states.__setitem__(0, (states[0][0], states[0][1].reshape(-1))), "recurrent_state shape"),
        (lambda states: states.__setitem__(0, (states[0][0].detach(), states[0][1])), "conv_context must require grad"),
        (lambda states: states.__setitem__(0, (states[0][0], states[0][1].detach())), "recurrent_state must require grad"),
        (lambda states: states.__setitem__(0, (states[0][0].detach().to(torch.float32).requires_grad_(), states[0][1])), "dtype mismatch"),
        (lambda states: states.__setitem__(0, [states[0][0], states[0][1]]), "must be a"),
    ],
)
def test_qwen35_stack_chain_handoff_rejects_bad_boundary_states(mutate: Any, message: str) -> None:
    states = _boundary_states_for_rank(0, requires_grad=True)
    mutate(states)

    with pytest.raises((TypeError, ValueError), match=message):
        qwen35_stack_previous_rank_chain_handoff(
            _fake_layers(),
            states,
            batch_size=_BATCH,
            rank=0,
            world_size=1,
            handoff_id=_HANDOFF_ID,
        )


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_three_rank_gloo_qwen35_stack_chain_handoff_maps_boundaries_and_staged_grads() -> None:
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_prefix = Path(tmpdir) / "qwen35_stack_chain"
        _run_stack_chain_case(Path(tmpdir), result_prefix, world_size=3, timeout_seconds=80.0)
        results = [torch.load(f"{result_prefix}.rank{rank}.pt", weights_only=False) for rank in range(3)]

    _assert_stack_chain_results(results)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_four_rank_gloo_qwen35_stack_chain_handoff_maps_boundaries_and_staged_grads() -> None:
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_prefix = Path(tmpdir) / "qwen35_stack_chain"
        _run_stack_chain_case(Path(tmpdir), result_prefix, world_size=4, timeout_seconds=90.0)
        results = [torch.load(f"{result_prefix}.rank{rank}.pt", weights_only=False) for rank in range(4)]

    _assert_stack_chain_results(results)


def _run_stack_chain_case(
    tmpdir: Path,
    result_prefix: Path,
    *,
    world_size: int,
    timeout_seconds: float,
) -> None:
    init_method = f"file://{tmpdir / f'rdzv_stack_chain_{world_size}'}"
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=_stack_chain_worker, args=(rank, world_size, init_method, str(result_prefix)))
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
            pytest.fail(f"Qwen3.5 stack chain handoff case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 stack chain handoff case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5.0)


def _stack_chain_worker(rank: int, world_size: int, init_method: str, result_prefix: str) -> None:
    torch.set_num_threads(1)
    initialized = False
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=30),
        )
        initialized = True
        layers = _fake_layers()
        boundary_states = _boundary_states_for_rank(rank, requires_grad=True)
        expected_local_packed = pack_qwen35_stack_boundary_state(boundary_states)
        result = qwen35_stack_previous_rank_chain_handoff(
            layers,
            boundary_states,
            batch_size=_BATCH,
            rank=rank,
            world_size=world_size,
            group=dist.group.WORLD,
            handoff_id=_HANDOFF_ID,
        )
        if result.received_boundary_states is not None:
            received_packed = pack_qwen35_stack_boundary_state(result.received_boundary_states)
        else:
            received_packed = None
        local_weight = _remote_weight_for_rank(rank, result.packed_boundary_state.numel())
        loss = (result.packed_boundary_state * local_weight).sum()
        if received_packed is not None:
            loss = loss + (received_packed * _remote_weight_for_rank(rank, received_packed.numel())).sum()
        input_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name=f"rank{rank}-stack-chain",
                    kind="linear_attention",
                    input=result.packed_boundary_state,
                    output=None,
                    handoff=result.backward_handoff,
                )
            ],
            loss=loss,
        )
        if input_grad is not None:
            torch.autograd.backward(result.packed_boundary_state, input_grad)
        torch.save(
            {
                "rank": rank,
                "world_size": world_size,
                "expected_local_packed": expected_local_packed.detach(),
                "packed": result.packed_boundary_state.detach(),
                "received_packed": received_packed.detach() if received_packed is not None else None,
                "received_states": _structured_state_payload(result.received_boundary_states),
                "local_boundary_grads": _structured_grad_payload(boundary_states),
                "input_grad": input_grad.detach() if input_grad is not None else None,
                "trigger": _tensor_metadata(result.backward_handoff.trigger),
                "placeholder": _tensor_metadata(result.backward_handoff.placeholder),
                "trigger_count": len(result.backward_handoff.triggers),
                "placeholder_count": len(result.backward_handoff.placeholders),
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if initialized:
            dist.destroy_process_group()


def _assert_stack_chain_results(results: list[dict[str, Any]]) -> None:
    world_size = len(results)
    numel = qwen35_stack_boundary_numel(_fake_layers(), batch_size=_BATCH)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        assert result["world_size"] == world_size
        assert result["trigger_count"] == 0
        assert result["placeholder_count"] == 0
        torch.testing.assert_close(result["expected_local_packed"], _packed_boundary_for_rank(rank), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(result["packed"], _packed_boundary_for_rank(rank), rtol=1e-12, atol=1e-12)

        expected_trigger = rank < world_size - 1
        expected_placeholder = rank > 0
        _assert_role_metadata(result["trigger"], present=expected_trigger, numel=numel)
        _assert_role_metadata(result["placeholder"], present=expected_placeholder, numel=numel)

        if rank == 0:
            assert result["received_states"] is None
            assert result["received_packed"] is None
        else:
            _assert_received_structured_states(result["received_states"], expected_rank=rank - 1)
            torch.testing.assert_close(result["received_packed"], _packed_boundary_for_rank(rank - 1), rtol=1e-12, atol=1e-12)

        expected_grad = _expected_boundary_grad_for_rank(rank, world_size, numel)
        assert result["input_grad"] is not None
        assert tuple(result["input_grad"].shape) == (numel,)
        assert result["input_grad"].dtype == torch.float64
        torch.testing.assert_close(result["input_grad"], expected_grad, rtol=1e-12, atol=1e-12)
        _assert_local_structured_grads(result["local_boundary_grads"], expected_grad)


def _assert_role_metadata(metadata: dict[str, Any] | None, *, present: bool, numel: int) -> None:
    if not present:
        assert metadata is None
        return
    assert metadata is not None
    assert metadata["shape"] == (numel,)
    assert metadata["numel"] == numel
    assert metadata["dtype"] == "torch.float64"
    assert metadata["device_type"] == "cpu"
    assert metadata["requires_grad"] is True


def _assert_received_structured_states(payload: list[dict[str, Any]] | None, *, expected_rank: int) -> None:
    assert payload is not None
    expected_states = _boundary_states_for_rank(expected_rank)
    assert len(payload) == len(expected_states)
    for saved, (expected_conv, expected_recurrent) in zip(payload, expected_states, strict=True):
        assert saved["conv_shape"] == tuple(expected_conv.shape)
        assert saved["recurrent_shape"] == tuple(expected_recurrent.shape)
        assert saved["conv_dtype"] == str(expected_conv.dtype)
        assert saved["recurrent_dtype"] == str(expected_recurrent.dtype)
        assert saved["conv_device_type"] == expected_conv.device.type
        assert saved["recurrent_device_type"] == expected_recurrent.device.type
        assert saved["conv_requires_grad"] is True
        assert saved["recurrent_requires_grad"] is True
        torch.testing.assert_close(saved["conv"], expected_conv, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(saved["recurrent"], expected_recurrent, rtol=1e-12, atol=1e-12)


def _assert_local_structured_grads(payload: list[dict[str, torch.Tensor | None]], expected_flat_grad: torch.Tensor) -> None:
    expected_states = _split_flat_stack_tensor(expected_flat_grad)
    assert len(payload) == len(expected_states)
    for saved, (expected_conv_grad, expected_recurrent_grad) in zip(payload, expected_states, strict=True):
        assert saved["conv_grad"] is not None
        assert saved["recurrent_grad"] is not None
        torch.testing.assert_close(saved["conv_grad"], expected_conv_grad, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(saved["recurrent_grad"], expected_recurrent_grad, rtol=1e-12, atol=1e-12)
