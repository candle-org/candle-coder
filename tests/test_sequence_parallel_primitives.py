from __future__ import annotations

import datetime as dt
import os
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import sequence_parallel_primitives as primitives  # noqa: E402
from training.sequence_parallel_primitives import (  # noqa: E402
    PreviousRankChainHandoff,
    collective_recurrent_state_handoff,
    collective_right_label_halo,
    concat_sequence_shards,
    exchange_right_label_halo,
    previous_rank_collective_chain_handoff,
    previous_rank_collective_handoff,
    previous_rank_handoff,
    recurrent_state_handoff,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
    sequence_shards,
    serial_recurrent_scan_reference,
    shard_sequence_tensor,
    shard_sequence_tensor_for_rank,
    shifted_labels_for_sequence_shard,
    toy_gated_delta_matrix_scan,
    toy_gated_delta_matrix_step,
    toy_sequence_sharded_decoder_layer,
)

RUN_NCCL_LABEL_HALO = os.environ.get("CANDLE_RUN_NCCL_LABEL_HALO_SMOKE") == "1"
REQUIRE_NCCL_LABEL_HALO = os.environ.get("CANDLE_REQUIRE_NCCL_LABEL_HALO_SMOKE") == "1"


def _require_or_skip_nccl_label_halo_smoke() -> None:
    if not RUN_NCCL_LABEL_HALO and not REQUIRE_NCCL_LABEL_HALO:
        pytest.skip("set CANDLE_RUN_NCCL_LABEL_HALO_SMOKE=1 to run the NCCL label-halo smoke")

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if torch.cuda.device_count() < 2:
            raise RuntimeError("NCCL label-halo smoke requires at least two CUDA devices")
        if not dist.is_available():
            raise RuntimeError("torch.distributed is unavailable")
        if not dist.is_nccl_available():
            raise RuntimeError("NCCL backend is unavailable")
    except RuntimeError as exc:
        if REQUIRE_NCCL_LABEL_HALO:
            raise
        pytest.skip(str(exc))


def test_sequence_shards_cover_sequence_with_balanced_lengths() -> None:
    shards = sequence_shards(seq_len=10, world_size=3)

    assert [(s.rank, s.start, s.end, s.local_len) for s in shards] == [
        (0, 0, 4, 4),
        (1, 4, 7, 3),
        (2, 7, 10, 3),
    ]
    assert [idx for shard in shards for idx in range(shard.start, shard.end)] == list(range(10))


def test_sequence_shard_validation() -> None:
    with pytest.raises(ValueError, match="seq_len"):
        sequence_shard_for_rank(-1, 2, 0)
    with pytest.raises(ValueError, match="world_size"):
        sequence_shard_for_rank(4, 0, 0)
    with pytest.raises(ValueError, match="rank"):
        sequence_shard_for_rank(4, 2, 2)


def test_sequence_shards_handle_padding_only_ranks() -> None:
    shards = sequence_shards(seq_len=2, world_size=4)

    assert [(s.start, s.end, s.local_len) for s in shards] == [
        (0, 1, 1),
        (1, 2, 1),
        (2, 2, 0),
        (2, 2, 0),
    ]


def test_shard_and_concat_sequence_tensor_preserve_gradients() -> None:
    base = torch.arange(2 * 7 * 3, dtype=torch.float32).reshape(2, 7, 3)
    tensor = base.clone().requires_grad_()
    local_shards = [shard_sequence_tensor(tensor, shard, seq_dim=1) for shard in sequence_shards(7, 3)]
    rebuilt = concat_sequence_shards(local_shards, seq_dim=1)

    assert torch.equal(rebuilt, tensor)
    loss = (rebuilt.square()).sum()
    loss.backward()
    assert torch.equal(tensor.grad, 2 * tensor.detach())


def test_shard_sequence_tensor_for_rank_supports_negative_dim() -> None:
    tensor = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)
    got = shard_sequence_tensor_for_rank(tensor, world_size=3, rank=2, seq_dim=-1)

    assert torch.equal(got, tensor[..., 6:8])


def test_serial_recurrent_scan_reference_matches_manual_loop_and_backpropagates() -> None:
    inputs = torch.randn(2, 5, 3, requires_grad=True)
    initial = torch.randn(2, 3, requires_grad=True)
    weight = torch.randn(3, 3, requires_grad=True)

    def step_fn(state: torch.Tensor, token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        next_state = torch.tanh(state + token @ weight)
        output = next_state * 2.0
        return output, next_state

    outputs, final_state = serial_recurrent_scan_reference(inputs, initial, step_fn, seq_dim=1)

    manual_state = initial
    manual_outputs = []
    for i in range(inputs.size(1)):
        manual_state = torch.tanh(manual_state + inputs[:, i, :] @ weight)
        manual_outputs.append(manual_state * 2.0)
    manual = torch.stack(manual_outputs, dim=1)

    assert torch.allclose(outputs, manual)
    assert torch.allclose(final_state, manual_state)
    (outputs.sum() + final_state.sum()).backward()
    assert inputs.grad is not None and inputs.grad.abs().sum() > 0
    assert initial.grad is not None and initial.grad.abs().sum() > 0
    assert weight.grad is not None and weight.grad.abs().sum() > 0


def test_serial_recurrent_scan_reference_empty_sequence_keeps_initial_state() -> None:
    inputs = torch.empty(2, 0, 3, requires_grad=True)
    initial = torch.randn(2, 3, requires_grad=True)

    def step_fn(state: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        raise AssertionError("empty sequence should not call step_fn")

    outputs, final_state = serial_recurrent_scan_reference(inputs, initial, step_fn, seq_dim=1)

    assert outputs.shape == (2, 0, 3)
    assert final_state is initial
    final_state.sum().backward()
    assert inputs.grad is None
    assert torch.equal(initial.grad, torch.ones_like(initial))


# Toy matrix-state recurrent block: small fixed dimensions shared by the
# single-process and distributed tests. This is Qwen-adjacent in state shape
# only; it is not the real linear-attention kernel.
_TOY_BATCH = 2
_TOY_MODEL_DIM = 4
_TOY_HEADS = 2
_TOY_STATE_DIM = 3
_TOY_VALUE_DIM = 2
_TOY_VOCAB = 7
_TOY_MLP_DIM = 6
_TWO_HANDOFF_DIM = 3
_TWO_HANDOFF_TAG0 = 90
_TWO_HANDOFF_TAG1 = 110


def _toy_projection_weights(dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    """Deterministic non-symmetric projection constants for the toy block."""

    gen = torch.Generator().manual_seed(20240517)

    def _weight(rows: int, cols: int) -> torch.Tensor:
        return (torch.rand((rows, cols), generator=gen, dtype=dtype) - 0.5) * 1.5

    return {
        "w_key": _weight(_TOY_MODEL_DIM, _TOY_HEADS * _TOY_STATE_DIM),
        "w_value": _weight(_TOY_MODEL_DIM, _TOY_HEADS * _TOY_VALUE_DIM),
        "w_gate": _weight(_TOY_MODEL_DIM, _TOY_HEADS),
        "w_out": _weight(_TOY_HEADS * _TOY_VALUE_DIM, _TOY_MODEL_DIM),
    }


def _toy_decoder_params(dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    """Deterministic parameters for the toy decoder + LM-head test."""

    gen = torch.Generator().manual_seed(777123)

    def _weight(shape: tuple[int, ...], scale: float = 0.35) -> torch.Tensor:
        return (torch.rand(shape, generator=gen, dtype=dtype) - 0.5) * scale

    params = {
        "embedding": _weight((_TOY_VOCAB, _TOY_MODEL_DIM), scale=1.0),
        "ln_weight": 1.0 + _weight((_TOY_MODEL_DIM,), scale=0.2),
        "ln_bias": _weight((_TOY_MODEL_DIM,), scale=0.2),
        "mlp_w1": _weight((_TOY_MODEL_DIM, _TOY_MLP_DIM), scale=0.6),
        "mlp_b1": _weight((_TOY_MLP_DIM,), scale=0.2),
        "mlp_w2": _weight((_TOY_MLP_DIM, _TOY_MODEL_DIM), scale=0.6),
        "mlp_b2": _weight((_TOY_MODEL_DIM,), scale=0.2),
        "lm_head": _weight((_TOY_MODEL_DIM, _TOY_VOCAB), scale=0.7),
    }
    for key, value in _toy_projection_weights(dtype=dtype).items():
        params[f"rec_{key}"] = value
    return params


def _toy_inputs(seq_len: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(99001 + seq_len)
    return (torch.rand((_TOY_BATCH, seq_len, _TOY_MODEL_DIM), generator=gen, dtype=dtype) - 0.5) * 2.0


def _toy_initial_state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(424242)
    return (
        torch.rand((_TOY_BATCH, _TOY_HEADS, _TOY_STATE_DIM, _TOY_VALUE_DIM), generator=gen, dtype=dtype) - 0.5
    )


def _toy_output_loss(outputs: torch.Tensor) -> torch.Tensor:
    """A non-symmetric additive output loss that can be computed per shard."""

    out_weights = torch.linspace(0.3, 1.7, outputs.shape[-1], dtype=outputs.dtype)
    return (outputs * out_weights).sum()


def _toy_final_state_loss(final_state: torch.Tensor) -> torch.Tensor:
    return final_state.pow(2).sum() * 0.05


def _toy_loss(outputs: torch.Tensor, final_state: torch.Tensor) -> torch.Tensor:
    """A scalar loss decomposable as per-shard output terms plus final-state term."""

    return _toy_output_loss(outputs) + _toy_final_state_loss(final_state)


def _toy_token_ids(seq_len: int = 5) -> torch.Tensor:
    if seq_len != 5:
        raise ValueError("toy decoder test currently uses seq_len=5")
    return torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [5, 6, 0, 1, 2],
        ],
        dtype=torch.long,
    )


def _toy_decoder_rank_inputs(rank: int) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Return only the local token ids plus explicit shifted-label halo for a rank.

    This intentionally avoids materializing the full sequence in distributed
    workers. Rank 0 owns positions [0, 1, 2] and receives a one-token right-label
    halo for global position 3. Rank 1 owns [3, 4] and computes loss only for
    output position 3, because global position 4 has no next-token target.
    """

    if rank == 0:
        local_token_ids = torch.tensor([[0, 1, 2], [5, 6, 0]], dtype=torch.long)
        right_label_halo = torch.tensor([[3], [1]], dtype=torch.long)
        local_targets = torch.cat([local_token_ids[:, 1:], right_label_halo], dim=1)
        return local_token_ids, local_targets, 3, right_label_halo
    if rank == 1:
        local_token_ids = torch.tensor([[3, 4], [1, 2]], dtype=torch.long)
        local_targets = local_token_ids[:, 1:2]
        return local_token_ids, local_targets, 1, local_token_ids.new_empty((local_token_ids.size(0), 0))
    raise ValueError(f"toy decoder rank inputs support rank 0 or 1, got {rank}")


def _toy_decoder_kwargs(params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "ln_weight": params["ln_weight"],
        "ln_bias": params["ln_bias"],
        "rec_w_key": params["rec_w_key"],
        "rec_w_value": params["rec_w_value"],
        "rec_w_gate": params["rec_w_gate"],
        "rec_w_out": params["rec_w_out"],
        "mlp_w1": params["mlp_w1"],
        "mlp_b1": params["mlp_b1"],
        "mlp_w2": params["mlp_w2"],
        "mlp_b2": params["mlp_b2"],
    }


def _toy_whole_model_params(dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    """Deterministic params for an end-to-end local-shard-only toy model."""

    params = _toy_decoder_params(dtype=dtype)
    gen = torch.Generator().manual_seed(880055)

    def _weight(shape: tuple[int, ...], scale: float = 0.25) -> torch.Tensor:
        return (torch.rand(shape, generator=gen, dtype=dtype) - 0.5) * scale

    params.update(
        {
            "local_pre_w": _weight((_TOY_MODEL_DIM, _TOY_MODEL_DIM), scale=0.35),
            "local_pre_b": _weight((_TOY_MODEL_DIM,), scale=0.15),
            "local_post_w": _weight((_TOY_MODEL_DIM, _TOY_MODEL_DIM), scale=0.30),
            "local_post_b": _weight((_TOY_MODEL_DIM,), scale=0.12),
        }
    )
    return params


def _toy_token_local_layer(hidden: torch.Tensor, *, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """A token-local residual block that never needs cross-shard sequence data."""

    return hidden + 0.5 * torch.tanh(hidden @ weight + bias)


def _toy_whole_model_forward(
    local_token_ids: torch.Tensor,
    initial_state: torch.Tensor,
    params: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run embedding, token-local blocks, one recurrent layer, and token-local head prep."""

    hidden = F.embedding(local_token_ids, params["embedding"])
    hidden = _toy_token_local_layer(hidden, weight=params["local_pre_w"], bias=params["local_pre_b"])
    hidden, final_state = toy_sequence_sharded_decoder_layer(
        hidden,
        initial_state,
        seq_dim=1,
        **_toy_decoder_kwargs(params),
    )
    hidden = _toy_token_local_layer(hidden, weight=params["local_post_w"], bias=params["local_post_b"])
    return hidden, final_state


def _toy_local_shifted_targets(token_ids: torch.Tensor, shard: object) -> tuple[torch.Tensor, int]:
    seq_len = token_ids.size(1)
    loss_end = min(shard.end, seq_len - 1)
    loss_len = max(0, loss_end - shard.start)
    if loss_len == 0:
        return token_ids.new_empty((token_ids.size(0), 0)), 0
    return token_ids[:, shard.start + 1 : loss_end + 1], loss_len


def _toy_shifted_lm_loss(local_hidden_for_loss: torch.Tensor, local_targets: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    if local_hidden_for_loss.dim() != 3:
        raise ValueError(f"local_hidden_for_loss must be [batch, loss_len, model_dim], got {tuple(local_hidden_for_loss.shape)}")
    if local_targets.shape != local_hidden_for_loss.shape[:2]:
        raise ValueError(
            f"local_targets shape {tuple(local_targets.shape)} does not match hidden batch/loss dims {tuple(local_hidden_for_loss.shape[:2])}"
        )
    if local_hidden_for_loss.size(1) == 0:
        return local_hidden_for_loss.sum() * 0.0 + lm_head.sum() * 0.0
    logits = local_hidden_for_loss @ lm_head
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), local_targets.reshape(-1), reduction="sum")


def test_toy_gated_delta_matrix_scan_matches_manual_loop_and_backpropagates() -> None:
    weights = {key: value.clone().requires_grad_() for key, value in _toy_projection_weights().items()}
    inputs = _toy_inputs(seq_len=5).requires_grad_()
    initial = _toy_initial_state().requires_grad_()

    outputs, final_state = toy_gated_delta_matrix_scan(inputs, initial, seq_dim=1, **weights)

    assert outputs.shape == (_TOY_BATCH, 5, _TOY_MODEL_DIM)
    assert final_state.shape == (_TOY_BATCH, _TOY_HEADS, _TOY_STATE_DIM, _TOY_VALUE_DIM)

    manual_state = initial
    manual_outputs = []
    for i in range(inputs.size(1)):
        out, manual_state = toy_gated_delta_matrix_step(manual_state, inputs[:, i, :], **weights)
        manual_outputs.append(out)
    manual = torch.stack(manual_outputs, dim=1)

    assert torch.allclose(outputs, manual)
    assert torch.allclose(final_state, manual_state)

    _toy_loss(outputs, final_state).backward()
    assert inputs.grad is not None and inputs.grad.abs().sum() > 0
    assert initial.grad is not None and initial.grad.abs().sum() > 0
    for name, weight in weights.items():
        assert weight.grad is not None and weight.grad.abs().sum() > 0, name


def test_toy_gated_delta_matrix_step_rejects_bad_shapes() -> None:
    weights = _toy_projection_weights()
    state = _toy_initial_state()
    bad_token = torch.zeros(_TOY_BATCH + 1, _TOY_MODEL_DIM, dtype=torch.float64)
    with pytest.raises(ValueError, match="token batch"):
        toy_gated_delta_matrix_step(state, bad_token, **weights)
    with pytest.raises(ValueError, match="state must have shape"):
        toy_gated_delta_matrix_step(state[:, 0], torch.zeros(_TOY_BATCH, _TOY_MODEL_DIM, dtype=torch.float64), **weights)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_handoff_sends_remote_loss_gradient_to_rank0_upstream_nonleaf_state() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "rank0_grad.pt"
        _run_handoff_case(Path(tmpdir), result_path, "basic")
        result = torch.load(result_path, weights_only=True)

    expected_remote_grad = torch.tensor([6.0, -2.0, 1.0])
    assert torch.allclose(result["upstream_grad"], expected_remote_grad * 3.0)
    assert torch.allclose(result["nonleaf_grad"], expected_remote_grad)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_collective_handoff_sends_remote_loss_gradient_to_rank0_upstream_nonleaf_state() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "rank0_collective_grad.pt"
        _run_handoff_case(Path(tmpdir), result_path, "collective_basic")
        result = torch.load(result_path, weights_only=True)

    expected_remote_grad = torch.tensor([6.0, -2.0, 1.0])
    assert torch.allclose(result["upstream_grad"], expected_remote_grad * 3.0)
    assert torch.allclose(result["nonleaf_grad"], expected_remote_grad)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_handoff_matches_single_process_recurrent_reference_gradients() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "scan_grad"
        _run_handoff_case(Path(tmpdir), result_path, "scan")
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    x = torch.tensor([1.0, -2.0, 0.5], requires_grad=True)
    shard0_token = torch.tensor([0.25, 0.5, -1.0])
    shard1_token = torch.tensor([-0.75, 1.5, 2.0])
    weight = torch.tensor(
        [
            [0.20, -0.10, 0.05],
            [0.30, 0.40, -0.20],
            [-0.50, 0.10, 0.25],
        ],
        requires_grad=True,
    )
    inputs = torch.stack([shard0_token, shard1_token], dim=0).unsqueeze(0)
    initial = x * 2.0

    def step_fn(state: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        return torch.tanh(state + token @ weight)

    outputs, final_state = serial_recurrent_scan_reference(inputs, initial.unsqueeze(0), step_fn, seq_dim=1)
    reference_loss = (outputs[:, 1, :] * torch.tensor([1.5, -0.25, 0.75])).sum() + final_state.sum() * 0.1
    reference_loss.backward()

    assert torch.allclose(rank1_result["final_state"], final_state.detach().squeeze(0), atol=1e-6, rtol=1e-6)
    assert torch.allclose(rank1_result["loss"], reference_loss.detach(), atol=1e-6, rtol=1e-6)
    assert torch.allclose(rank0_result["x_grad"], x.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        rank0_result["weight_grad"] + rank1_result["weight_grad"],
        weight.grad,
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_previous_rank_handoff_and_placeholder_grad_semantics() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "placeholder"
        _run_handoff_case(Path(tmpdir), result_path, "previous")
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    assert torch.allclose(rank0_result["rank0_leaf_grad"], torch.tensor([4.0, 5.0]))
    assert rank1_result["rank1_placeholder_grad"] is not None
    assert torch.equal(rank1_result["rank1_placeholder_grad"], torch.zeros(2))
    assert rank1_result["rank1_received_requires_grad"] is True


def test_previous_rank_collective_chain_handoff_world_size_one_returns_local_state() -> None:
    state = torch.randn(2, 3, requires_grad=True)

    handoff = previous_rank_collective_chain_handoff(state, rank=0, world_size=1, handoff_id=123)

    assert isinstance(handoff, PreviousRankChainHandoff)
    assert handoff.received_state is state
    assert handoff.receive_placeholder is None
    assert handoff.send_trigger is None


def test_previous_rank_collective_chain_handoff_rejects_invalid_local_arguments() -> None:
    state = torch.randn(2, 3, requires_grad=True)

    with pytest.raises(ValueError, match="world_size"):
        previous_rank_collective_chain_handoff(state, rank=0, world_size=0, handoff_id=123)
    with pytest.raises(ValueError, match="rank"):
        previous_rank_collective_chain_handoff(state, rank=2, world_size=2, handoff_id=123)
    with pytest.raises(RuntimeError, match="torch.distributed"):
        previous_rank_collective_chain_handoff(state, rank=0, world_size=2, handoff_id=123)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_three_rank_gloo_collective_chain_handoff_sends_previous_states_and_gradients() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_chain_three_rank"
        _run_handoff_case(Path(tmpdir), result_path, "collective_chain", world_size=3, timeout_seconds=70.0)
        results = [torch.load(f"{result_path}.rank{rank}.pt", weights_only=True) for rank in range(3)]

    _assert_collective_chain_results(results)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_four_rank_gloo_collective_chain_handoff_sends_previous_states_and_gradients() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_chain_four_rank"
        _run_handoff_case(Path(tmpdir), result_path, "collective_chain", world_size=4, timeout_seconds=80.0)
        results = [torch.load(f"{result_path}.rank{rank}.pt", weights_only=True) for rank in range(4)]

    _assert_collective_chain_results(results)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_three_rank_gloo_collective_chain_handoff_metadata_mismatch_fails_cleanly() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_chain_metadata_mismatch"
        _run_handoff_case(
            Path(tmpdir),
            result_path,
            "collective_chain_metadata_mismatch",
            world_size=3,
            timeout_seconds=70.0,
        )
        results = [torch.load(f"{result_path}.rank{rank}.pt", weights_only=True) for rank in range(3)]

    for result in results:
        assert "collective recurrent chain handoff forward" in result["error"]
        assert "metadata mismatch" in result["error"]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_toy_gated_delta_matrix_block_matches_single_process_reference() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "toy_matrix"
        _run_handoff_case(Path(tmpdir), result_path, "toy_matrix", timeout_seconds=60.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    seq_len = 5
    full_inputs = _toy_inputs(seq_len).requires_grad_()
    initial = _toy_initial_state().requires_grad_()
    weights = {key: value.clone().requires_grad_() for key, value in _toy_projection_weights().items()}
    outputs, final_state = toy_gated_delta_matrix_scan(full_inputs, initial, seq_dim=1, **weights)
    shard0 = sequence_shard_for_rank(seq_len, 2, 0)
    shard1 = sequence_shard_for_rank(seq_len, 2, 1)
    reference_loss = _toy_loss(outputs, final_state)
    reference_loss.backward()

    distributed_outputs = torch.cat([rank0_result["outputs"], rank1_result["outputs"]], dim=1)
    distributed_loss = rank0_result["loss"] + rank1_result["loss"]
    assert torch.allclose(distributed_outputs, outputs.detach(), atol=1e-8, rtol=1e-8)
    assert torch.allclose(rank1_result["final_state"], final_state.detach(), atol=1e-8, rtol=1e-8)
    assert torch.allclose(distributed_loss, reference_loss.detach(), atol=1e-8, rtol=1e-8)

    assert torch.allclose(rank0_result["initial_grad"], initial.grad, atol=1e-8, rtol=1e-8)
    assert torch.allclose(rank0_result["input_grad"], full_inputs.grad[:, shard0.start : shard0.end, :], atol=1e-8, rtol=1e-8)
    assert torch.allclose(rank1_result["input_grad"], full_inputs.grad[:, shard1.start : shard1.end, :], atol=1e-8, rtol=1e-8)
    for name in weights:
        got = rank0_result[f"{name}_grad"] + rank1_result[f"{name}_grad"]
        assert torch.allclose(got, weights[name].grad, atol=1e-8, rtol=1e-8), name


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_toy_sequence_sharded_decoder_layer_matches_full_reference() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "toy_decoder"
        _run_handoff_case(Path(tmpdir), result_path, "toy_decoder_layer", timeout_seconds=70.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    token_ids = _toy_token_ids(seq_len=5)
    shard0 = sequence_shard_for_rank(token_ids.size(1), 2, 0)
    shard1 = sequence_shard_for_rank(token_ids.size(1), 2, 1)
    expected_rank0_targets, expected_rank0_loss_len = _toy_local_shifted_targets(token_ids, shard0)
    expected_rank1_targets, expected_rank1_loss_len = _toy_local_shifted_targets(token_ids, shard1)
    assert expected_rank0_loss_len == 3
    assert expected_rank1_loss_len == 1
    assert torch.equal(expected_rank0_targets, token_ids[:, 1:4])
    assert torch.equal(expected_rank1_targets, token_ids[:, 4:5])
    assert torch.equal(rank0_result["targets"], expected_rank0_targets)
    assert torch.equal(rank1_result["targets"], expected_rank1_targets)
    # Rank 0's boundary target (global position 3) is the first token rank 1 owns,
    # supplied as an explicit one-token right-label halo rather than full token ids.
    assert torch.equal(rank0_result["right_label_halo"], token_ids[:, 3:4])
    assert tuple(rank0_result["local_embedding_shape"]) == (_TOY_BATCH, 3, _TOY_MODEL_DIM)
    assert tuple(rank1_result["local_embedding_shape"]) == (_TOY_BATCH, 2, _TOY_MODEL_DIM)

    params = {key: value.clone().requires_grad_() for key, value in _toy_decoder_params().items()}
    initial = _toy_initial_state().clone().requires_grad_()
    embeddings = F.embedding(token_ids, params["embedding"])
    embeddings.retain_grad()
    hidden, final_state = toy_sequence_sharded_decoder_layer(embeddings, initial, seq_dim=1, **_toy_decoder_kwargs(params))
    reference_loss = _toy_shifted_lm_loss(hidden[:, :-1, :], token_ids[:, 1:], params["lm_head"])
    reference_loss.backward()

    distributed_hidden = torch.cat([rank0_result["hidden"], rank1_result["hidden"]], dim=1)
    distributed_loss = rank0_result["loss"] + rank1_result["loss"]
    assert torch.allclose(distributed_hidden, hidden.detach(), atol=1e-8, rtol=1e-8)
    assert torch.allclose(rank1_result["final_state"], final_state.detach(), atol=1e-8, rtol=1e-8)
    assert torch.allclose(distributed_loss, reference_loss.detach(), atol=1e-8, rtol=1e-8)

    assert torch.allclose(rank0_result["initial_grad"], initial.grad, atol=1e-8, rtol=1e-8)
    assert torch.allclose(rank0_result["embedding_output_grad"], embeddings.grad[:, shard0.start : shard0.end, :], atol=1e-8, rtol=1e-8)
    assert torch.allclose(rank1_result["embedding_output_grad"], embeddings.grad[:, shard1.start : shard1.end, :], atol=1e-8, rtol=1e-8)
    assert torch.allclose(embeddings.grad[:, -1, :], torch.zeros_like(embeddings.grad[:, -1, :]), atol=1e-12, rtol=0.0)

    for name in params:
        got = rank0_result[f"{name}_grad"] + rank1_result[f"{name}_grad"]
        assert torch.allclose(got, params[name].grad, atol=1e-8, rtol=1e-8), name
        if name != "embedding":
            assert params[name].grad is not None and params[name].grad.abs().sum() > 0, name


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_toy_whole_model_sequence_sharded_runner_matches_full_reference() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "toy_whole_model"
        _run_handoff_case(Path(tmpdir), result_path, "toy_whole_model", timeout_seconds=80.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    token_ids = _toy_token_ids(seq_len=5)
    shard0 = sequence_shard_for_rank(token_ids.size(1), 2, 0)
    shard1 = sequence_shard_for_rank(token_ids.size(1), 2, 1)
    params = {key: value.clone().requires_grad_() for key, value in _toy_whole_model_params().items()}
    initial = _toy_initial_state().clone().requires_grad_()
    embeddings = F.embedding(token_ids, params["embedding"])
    embeddings.retain_grad()
    hidden = _toy_token_local_layer(embeddings, weight=params["local_pre_w"], bias=params["local_pre_b"])
    hidden, final_state = toy_sequence_sharded_decoder_layer(hidden, initial, seq_dim=1, **_toy_decoder_kwargs(params))
    hidden = _toy_token_local_layer(hidden, weight=params["local_post_w"], bias=params["local_post_b"])
    reference_loss = sequence_sharded_shifted_lm_loss(
        hidden,
        token_ids,
        params["lm_head"].t(),
        shard=sequence_shard_for_rank(token_ids.size(1), 1, 0),
        right_label_halo=None,
        chunk_tokens=2,
    )
    reference_loss.backward()

    assert torch.equal(rank0_result["right_label_halo"], token_ids[:, shard1.start])
    assert rank1_result["right_label_halo"] is None
    distributed_hidden = torch.cat([rank0_result["hidden"], rank1_result["hidden"]], dim=1)
    torch.testing.assert_close(distributed_hidden, hidden.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank1_result["final_state"], final_state.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank0_result["loss"], reference_loss.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank1_result["loss"], reference_loss.detach(), rtol=1e-12, atol=1e-12)

    torch.testing.assert_close(rank0_result["initial_grad"], initial.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        rank0_result["embedding_output_grad"],
        embeddings.grad[:, shard0.start : shard0.end, :],
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        rank1_result["embedding_output_grad"],
        embeddings.grad[:, shard1.start : shard1.end, :],
        rtol=1e-12,
        atol=1e-12,
    )
    for name in params:
        got = rank0_result[f"{name}_grad"] + rank1_result[f"{name}_grad"]
        torch.testing.assert_close(got, params[name].grad, rtol=1e-12, atol=1e-12, msg=name)
        if name not in {"embedding"}:
            assert params[name].grad is not None and params[name].grad.abs().sum() > 0, name


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_staged_two_handoffs_match_single_process_reference() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "staged_two_handoff"
        _run_handoff_case(Path(tmpdir), result_path, "staged_two_handoff", timeout_seconds=90.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    inputs = _two_handoff_inputs().requires_grad_()
    params = {key: value.clone().requires_grad_() for key, value in _two_handoff_params().items()}
    h0, h1, h2 = _two_handoff_reference_forward(inputs, params)
    reference_loss = _two_handoff_loss(h2, params["head_w"])
    reference_loss.backward()

    shard0 = sequence_shard_for_rank(inputs.size(1), 2, 0)
    shard1 = sequence_shard_for_rank(inputs.size(1), 2, 1)
    distributed_h2 = torch.cat([rank0_result["h2"], rank1_result["h2"]], dim=1)
    torch.testing.assert_close(distributed_h2, h2.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank0_result["loss"] + rank1_result["loss"], reference_loss.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank0_result["input_grad"], inputs.grad[:, shard0.start : shard0.end, :], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank1_result["input_grad"], inputs.grad[:, shard1.start : shard1.end, :], rtol=1e-12, atol=1e-12)
    assert rank0_result["state0_grad_norm"].item() > 0
    assert rank0_result["state1_grad_norm"].item() > 0
    assert rank1_result["placeholder0_grad_norm"].item() == 0
    assert rank1_result["placeholder1_grad_norm"].item() == 0
    for name, reference_param in params.items():
        got = rank0_result[f"{name}_grad"] + rank1_result[f"{name}_grad"]
        torch.testing.assert_close(got, reference_param.grad, rtol=1e-12, atol=1e-12, msg=name)


def test_collective_right_label_halo_monkeypatch_returns_next_rank_first_label(monkeypatch: pytest.MonkeyPatch) -> None:
    gathered_first_labels = [torch.tensor([10, 20]), torch.tensor([30, 40])]
    data_calls: list[tuple[torch.Tensor, object]] = []

    def meta(rank: int) -> torch.Tensor:
        return torch.tensor(
            [rank, 2, 1, 2, primitives._DTYPE_TO_CODE[torch.long], primitives._DEVICE_TYPE_TO_CODE["cpu"], 1, 1],
            dtype=torch.long,
        )

    def fake_all_gather(gathered: list[torch.Tensor], local_tensor: torch.Tensor, *, group: object = None) -> None:
        if local_tensor.numel() == 8 and local_tensor.dtype == torch.long:
            for index in range(2):
                gathered[index].copy_(meta(index))
            return
        data_calls.append((local_tensor.clone(), group))
        for index, value in enumerate(gathered_first_labels):
            gathered[index].copy_(value)

    current_rank = {"value": 0}
    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "get_rank", lambda group=None: current_rank["value"])
    monkeypatch.setattr(primitives.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(primitives.dist, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(primitives.dist, "all_gather", fake_all_gather)

    current_rank["value"] = 0
    rank0_halo = collective_right_label_halo(
        torch.tensor([[10, 99, 98], [20, 97, 96]]),
        rank=0,
        world_size=2,
        group="fake-group",
    )
    current_rank["value"] = 1
    rank1_halo = collective_right_label_halo(
        torch.tensor([[30, 39], [40, 49]]),
        rank=1,
        world_size=2,
        group="fake-group",
    )

    assert rank0_halo is not None
    torch.testing.assert_close(rank0_halo, torch.tensor([30, 40]))
    assert rank1_halo is None
    assert len(data_calls) == 2
    torch.testing.assert_close(data_calls[0][0], torch.tensor([10, 20]))
    torch.testing.assert_close(data_calls[1][0], torch.tensor([30, 40]))
    assert data_calls[0][1] == "fake-group"
    assert data_calls[1][1] == "fake-group"


def test_collective_right_label_halo_monkeypatch_resolves_rank_and_world_size(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def fake_all_gather(gathered: list[torch.Tensor], local_tensor: torch.Tensor, *, group: object = None) -> None:
        if local_tensor.numel() == 8 and local_tensor.dtype == torch.long:
            gathered[0].copy_(
                torch.tensor(
                    [0, 2, 1, 2, primitives._DTYPE_TO_CODE[torch.long], primitives._DEVICE_TYPE_TO_CODE["cpu"], 1, 1],
                    dtype=torch.long,
                )
            )
            gathered[1].copy_(
                torch.tensor(
                    [1, 2, 1, 2, primitives._DTYPE_TO_CODE[torch.long], primitives._DEVICE_TYPE_TO_CODE["cpu"], 1, 1],
                    dtype=torch.long,
                )
            )
            return
        calls["sent"] = local_tensor.clone()
        calls["group"] = group
        gathered[0].copy_(torch.tensor([1, 2]))
        gathered[1].copy_(torch.tensor([3, 4]))

    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "get_rank", lambda group=None: 0 if group == "subgroup" else 9)
    monkeypatch.setattr(primitives.dist, "get_world_size", lambda group=None: 2 if group == "subgroup" else 99)
    monkeypatch.setattr(primitives.dist, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(primitives.dist, "all_gather", fake_all_gather)

    halo = collective_right_label_halo(torch.tensor([[1, 9], [2, 8]]), group="subgroup")

    assert halo is not None
    torch.testing.assert_close(halo, torch.tensor([3, 4]))
    torch.testing.assert_close(calls["sent"], torch.tensor([1, 2]))
    assert calls["group"] == "subgroup"


def test_collective_right_label_halo_world_size_one_returns_none_without_collective(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        primitives.dist,
        "all_gather",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("all_gather should not be called")),
    )

    halo = collective_right_label_halo(torch.tensor([[10], [20]]), rank=0, world_size=1)

    assert halo is None


def test_collective_right_label_halo_metadata_mismatch_raises_before_data_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    reached_data_gather = False

    def fake_all_gather(gathered: list[torch.Tensor], local_tensor: torch.Tensor, *, group: object = None) -> None:
        nonlocal reached_data_gather
        if local_tensor.numel() == 8 and local_tensor.dtype == torch.long:
            gathered[0].copy_(
                torch.tensor(
                    [0, 2, 1, 2, primitives._DTYPE_TO_CODE[torch.long], primitives._DEVICE_TYPE_TO_CODE["cpu"], 1, 1],
                    dtype=torch.long,
                )
            )
            gathered[1].copy_(
                torch.tensor(
                    [1, 2, 1, 3, primitives._DTYPE_TO_CODE[torch.long], primitives._DEVICE_TYPE_TO_CODE["cpu"], 1, 1],
                    dtype=torch.long,
                )
            )
            return
        reached_data_gather = True
        raise AssertionError("data all_gather should not be reached after metadata mismatch")

    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(primitives.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(primitives.dist, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(primitives.dist, "all_gather", fake_all_gather)

    with pytest.raises(RuntimeError, match="collective_right_label_halo metadata mismatch"):
        collective_right_label_halo(torch.tensor([[10], [20]]), rank=0, world_size=2, group="fake-group")
    assert not reached_data_gather


def test_collective_right_label_halo_rejects_bad_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: False)

    with pytest.raises(ValueError, match="shape"):
        collective_right_label_halo(torch.zeros(2, 1, 1, dtype=torch.long), rank=0, world_size=1)
    with pytest.raises(ValueError, match="world_size"):
        collective_right_label_halo(torch.zeros(2, 1, dtype=torch.long), rank=0, world_size=0)
    with pytest.raises(ValueError, match="rank"):
        collective_right_label_halo(torch.zeros(2, 1, dtype=torch.long), rank=2, world_size=2)

    with pytest.raises(RuntimeError, match="rank is not provided"):
        collective_right_label_halo(torch.zeros(2, 1, dtype=torch.long), world_size=2)


def test_collective_right_label_halo_rejects_cpu_labels_for_nccl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(primitives.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(primitives.dist, "get_backend", lambda group=None: "nccl")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="requires CUDA labels"):
        collective_right_label_halo(torch.zeros(2, 1, dtype=torch.long), rank=0, world_size=2)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.nccl
@pytest.mark.skipif(sys.platform == "win32", reason="NCCL smoke requires a Unix-like distributed runtime")
def test_collective_right_label_halo_real_nccl_cuda_long_two_rank(tmp_path: Path) -> None:
    _require_or_skip_nccl_label_halo_smoke()

    result_path = tmp_path / "nccl_label_halo"
    _run_nccl_label_halo_case(tmp_path, result_path, timeout_seconds=60.0)
    rank0 = torch.load(f"{result_path}.rank0.pt", weights_only=True)
    rank1 = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    torch.testing.assert_close(rank0["right_label_halo"], torch.tensor([30, 40], dtype=torch.long))
    assert rank1["right_label_halo"] is None
    assert rank0["backend"] == "nccl"
    assert rank1["backend"] == "nccl"
    assert rank0["device_type"] == "cuda"
    assert rank1["device_type"] == "cuda"
    assert rank0["dtype"] in {str(torch.long), "torch.int64"}
    assert rank1["dtype"] in {str(torch.long), "torch.int64"}
    torch.testing.assert_close(
        rank0["local_labels"],
        torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long),
    )
    torch.testing.assert_close(
        rank1["local_labels"],
        torch.tensor([[30, 31], [40, 41]], dtype=torch.long),
    )


def test_shifted_labels_for_sequence_shard_uses_right_halo_and_ignores_global_final_token() -> None:
    labels = _toy_token_ids(seq_len=5)
    shard0 = sequence_shard_for_rank(labels.size(1), 2, 0)
    shard1 = sequence_shard_for_rank(labels.size(1), 2, 1)

    rank0_targets = shifted_labels_for_sequence_shard(
        labels[:, shard0.start : shard0.end],
        shard=shard0,
        right_label_halo=labels[:, shard1.start],
    )
    rank1_targets = shifted_labels_for_sequence_shard(
        labels[:, shard1.start : shard1.end],
        shard=shard1,
        right_label_halo=None,
    )

    assert torch.equal(rank0_targets, labels[:, 1:4])
    expected_rank1 = torch.tensor([[4, -100], [2, -100]], dtype=torch.long)
    assert torch.equal(rank1_targets, expected_rank1)


def test_shifted_labels_for_sequence_shard_preserves_ignore_index_and_validates_halo() -> None:
    labels = torch.tensor([[0, -100, 2, 3], [4, 5, -100, 7]], dtype=torch.long)
    shard0 = sequence_shard_for_rank(labels.size(1), 2, 0)
    shard1 = sequence_shard_for_rank(labels.size(1), 2, 1)

    rank0_targets = shifted_labels_for_sequence_shard(
        labels[:, shard0.start : shard0.end],
        shard=shard0,
        right_label_halo=labels[:, shard1.start],
    )
    rank1_targets = shifted_labels_for_sequence_shard(
        labels[:, shard1.start : shard1.end],
        shard=shard1,
        right_label_halo=None,
    )

    assert torch.equal(rank0_targets, torch.tensor([[-100, 2], [5, -100]], dtype=torch.long))
    assert torch.equal(rank1_targets, torch.tensor([[3, -100], [7, -100]], dtype=torch.long))
    with pytest.raises(ValueError, match="right_label_halo is required"):
        shifted_labels_for_sequence_shard(labels[:, shard0.start : shard0.end], shard=shard0, right_label_halo=None)
    with pytest.raises(ValueError, match="must be None"):
        shifted_labels_for_sequence_shard(
            labels[:, shard1.start : shard1.end],
            shard=shard1,
            right_label_halo=torch.zeros(labels.size(0), dtype=torch.long),
        )


def test_sequence_sharded_shifted_lm_loss_local_single_rank_matches_full_cross_entropy() -> None:
    batch, seq_len, hidden_dim, vocab = 2, 5, 4, 9
    gen = torch.Generator().manual_seed(314159)
    hidden = ((torch.rand((batch, seq_len, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.7).requires_grad_()
    labels = torch.tensor([[0, 1, -100, 3, 4], [5, 6, 0, 1, 2]], dtype=torch.long)
    weight = ((torch.rand((vocab, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.9).requires_grad_()
    bias = ((torch.rand((vocab,), generator=gen, dtype=torch.float64) - 0.5) * 0.2).requires_grad_()
    shard = sequence_shard_for_rank(seq_len, 1, 0)

    got = sequence_sharded_shifted_lm_loss(
        hidden,
        labels,
        weight,
        shard=shard,
        right_label_halo=None,
        lm_head_bias=bias,
        chunk_tokens=3,
    )
    targets = torch.full_like(labels, -100)
    targets[:, :-1] = labels[:, 1:]
    expected = F.cross_entropy(
        F.linear(hidden.reshape(-1, hidden_dim), weight, bias),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )

    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
    got.backward()
    got_hidden_grad = hidden.grad.detach().clone()
    got_weight_grad = weight.grad.detach().clone()
    got_bias_grad = bias.grad.detach().clone()

    hidden.grad = None
    weight.grad = None
    bias.grad = None
    expected.backward()
    torch.testing.assert_close(got_hidden_grad, hidden.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_weight_grad, weight.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_bias_grad, bias.grad, rtol=1e-12, atol=1e-12)


def test_sequence_sharded_shifted_lm_loss_all_reduce_stats_are_detached(monkeypatch: pytest.MonkeyPatch) -> None:
    all_reduce_inputs: list[torch.Tensor] = []

    def fake_all_reduce(stats: torch.Tensor, *, op: object = None, group: object = None) -> None:
        assert op == primitives.dist.ReduceOp.SUM
        assert group == "fake-group"
        all_reduce_inputs.append(stats)
        # Simulate a remote rank contributing an extra numerator and denominator.
        stats[0] = stats[0] + stats[0].detach().new_tensor(3.0)
        stats[1] = stats[1] + stats[1].detach().new_tensor(2.0)

    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "all_reduce", fake_all_reduce)

    batch, seq_len, hidden_dim, vocab = 1, 4, 3, 6
    gen = torch.Generator().manual_seed(424242)
    hidden = ((torch.rand((batch, seq_len, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.7).requires_grad_()
    labels = torch.tensor([[1, 2, -100, 4]], dtype=torch.long)
    weight = ((torch.rand((vocab, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.9).requires_grad_()
    bias = ((torch.rand((vocab,), generator=gen, dtype=torch.float64) - 0.5) * 0.2).requires_grad_()
    shard = sequence_shard_for_rank(seq_len, 1, 0)

    got = sequence_sharded_shifted_lm_loss(
        hidden,
        labels,
        weight,
        shard=shard,
        right_label_halo=None,
        lm_head_bias=bias,
        chunk_tokens=2,
        group="fake-group",
    )
    assert len(all_reduce_inputs) == 1
    assert not all_reduce_inputs[0].requires_grad
    assert all_reduce_inputs[0].grad_fn is None

    targets = torch.full_like(labels, -100)
    targets[:, :-1] = labels[:, 1:]
    flat_logits = F.linear(hidden.reshape(-1, hidden_dim), weight, bias)
    flat_targets = targets.reshape(-1)
    local_loss_sum = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100, reduction="sum")
    local_valid_count = (flat_targets != -100).sum().to(dtype=hidden.dtype)
    expected_reported = (local_loss_sum.detach() + 3.0) / (local_valid_count + 2.0)
    torch.testing.assert_close(got.detach(), expected_reported, rtol=1e-12, atol=1e-12)

    got.backward()
    got_hidden_grad = hidden.grad.detach().clone()
    got_weight_grad = weight.grad.detach().clone()
    got_bias_grad = bias.grad.detach().clone()

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    local_ref_sum = F.cross_entropy(
        F.linear(hidden_ref.reshape(-1, hidden_dim), weight_ref, bias_ref),
        flat_targets,
        ignore_index=-100,
        reduction="sum",
    )
    (local_ref_sum / (local_valid_count + 2.0)).backward()
    torch.testing.assert_close(got_hidden_grad, hidden_ref.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_weight_grad, weight_ref.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_bias_grad, bias_ref.grad, rtol=1e-12, atol=1e-12)


def test_sequence_sharded_shifted_lm_loss_zero_valid_tokens_backward_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    all_reduce_inputs: list[torch.Tensor] = []

    def fake_all_reduce(stats: torch.Tensor, *, op: object = None, group: object = None) -> None:
        all_reduce_inputs.append(stats)

    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "all_reduce", fake_all_reduce)

    hidden = torch.randn(1, 3, 4, dtype=torch.float64, requires_grad=True)
    labels = torch.full((1, 3), -100, dtype=torch.long)
    weight = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(7, dtype=torch.float64, requires_grad=True)
    loss = sequence_sharded_shifted_lm_loss(
        hidden,
        labels,
        weight,
        shard=sequence_shard_for_rank(3, 1, 0),
        right_label_halo=None,
        lm_head_bias=bias,
        chunk_tokens=1,
    )
    torch.testing.assert_close(loss.detach(), torch.zeros((), dtype=torch.float64), rtol=0.0, atol=0.0)
    loss.backward()
    assert len(all_reduce_inputs) == 1
    assert not all_reduce_inputs[0].requires_grad
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))
    torch.testing.assert_close(bias.grad, torch.zeros_like(bias))


def test_sequence_sharded_shifted_lm_loss_uses_global_valid_count_for_unequal_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    all_reduce_inputs: list[torch.Tensor] = []

    def fake_all_reduce(stats: torch.Tensor, *, op: object = None, group: object = None) -> None:
        all_reduce_inputs.append(stats)
        # Pretend a remote shard contributed a large numerator but only one valid token.
        stats[0] = stats[0] + stats[0].detach().new_tensor(8.0)
        stats[1] = stats[1] + stats[1].detach().new_tensor(1.0)

    monkeypatch.setattr(primitives.dist, "is_available", lambda: True)
    monkeypatch.setattr(primitives.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(primitives.dist, "all_reduce", fake_all_reduce)

    batch, seq_len, hidden_dim, vocab = 1, 5, 3, 7
    gen = torch.Generator().manual_seed(535353)
    hidden = ((torch.rand((batch, seq_len, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.7).requires_grad_()
    labels = torch.tensor([[0, 1, 2, -100, 4]], dtype=torch.long)
    weight = ((torch.rand((vocab, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.9).requires_grad_()
    shard = sequence_shard_for_rank(seq_len, 1, 0)

    got = sequence_sharded_shifted_lm_loss(
        hidden,
        labels,
        weight,
        shard=shard,
        right_label_halo=None,
        chunk_tokens=3,
        group="fake-group",
    )
    targets = torch.full_like(labels, -100)
    targets[:, :-1] = labels[:, 1:]
    flat_targets = targets.reshape(-1)
    local_valid_count = (flat_targets != -100).sum().to(dtype=hidden.dtype)
    local_loss_sum = F.cross_entropy(
        F.linear(hidden.reshape(-1, hidden_dim), weight),
        flat_targets,
        ignore_index=-100,
        reduction="sum",
    )
    torch.testing.assert_close(got.detach(), (local_loss_sum.detach() + 8.0) / (local_valid_count + 1.0), rtol=1e-12, atol=1e-12)

    got.backward()
    got_hidden_grad = hidden.grad.detach().clone()
    got_weight_grad = weight.grad.detach().clone()

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    reference_local_sum = F.cross_entropy(
        F.linear(hidden_ref.reshape(-1, hidden_dim), weight_ref),
        flat_targets,
        ignore_index=-100,
        reduction="sum",
    )
    (reference_local_sum / (local_valid_count + 1.0)).backward()
    torch.testing.assert_close(got_hidden_grad, hidden_ref.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_weight_grad, weight_ref.grad, rtol=1e-12, atol=1e-12)


def test_sequence_sharded_shifted_lm_loss_fp16_long_context_denominator_stays_finite() -> None:
    seq_len = 70_000
    hidden = torch.zeros(1, seq_len, 1, dtype=torch.float16, requires_grad=True)
    labels = torch.zeros(1, seq_len, dtype=torch.long)
    weight = torch.tensor([[0.0], [0.125]], dtype=torch.float16, requires_grad=True)

    loss = sequence_sharded_shifted_lm_loss(
        hidden,
        labels,
        weight,
        shard=sequence_shard_for_rank(seq_len, 1, 0),
        right_label_halo=None,
        chunk_tokens=10_000,
    )

    assert torch.isfinite(loss)
    expected = torch.nn.functional.cross_entropy(
        torch.zeros((seq_len - 1, 2), dtype=torch.float32),
        torch.zeros(seq_len - 1, dtype=torch.long),
        reduction="mean",
    )
    torch.testing.assert_close(loss.detach().float(), expected, rtol=1e-6, atol=1e-6)
    loss.backward()
    assert hidden.grad is not None
    assert weight.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert torch.isfinite(weight.grad).all()
    assert float(hidden.grad.detach().abs().max().item()) > 0.0


def _assert_sharded_lm_loss_results_match_full_reference(
    rank0_result: dict[str, torch.Tensor],
    rank1_result: dict[str, torch.Tensor],
) -> None:
    hidden, labels, weight, bias = _sharded_lm_loss_reference_tensors()
    hidden = hidden.requires_grad_()
    weight = weight.requires_grad_()
    bias = bias.requires_grad_()
    targets = torch.full_like(labels, -100)
    targets[:, :-1] = labels[:, 1:]
    reference_loss = F.cross_entropy(
        F.linear(hidden.reshape(-1, hidden.size(-1)), weight, bias),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    reference_loss.backward()

    shard0 = sequence_shard_for_rank(labels.size(1), 2, 0)
    shard1 = sequence_shard_for_rank(labels.size(1), 2, 1)
    assert torch.equal(rank0_result["right_label_halo"], labels[:, shard1.start])
    assert rank1_result["right_label_halo"] is None
    torch.testing.assert_close(rank0_result["loss"], reference_loss.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank1_result["loss"], reference_loss.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank0_result["hidden_grad"], hidden.grad[:, shard0.start : shard0.end, :], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank1_result["hidden_grad"], hidden.grad[:, shard1.start : shard1.end, :], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        rank0_result["weight_grad"] + rank1_result["weight_grad"],
        weight.grad,
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        rank0_result["bias_grad"] + rank1_result["bias_grad"],
        bias.grad,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_sequence_sharded_shifted_lm_loss_matches_full_reference() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "sharded_lm_loss"
        _run_handoff_case(Path(tmpdir), result_path, "sharded_lm_loss", timeout_seconds=70.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    _assert_sharded_lm_loss_results_match_full_reference(rank0_result, rank1_result)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_collective_right_label_halo_matches_expected_boundary_labels() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_label_halo"
        _run_handoff_case(Path(tmpdir), result_path, "collective_label_halo", timeout_seconds=45.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    labels = _sharded_lm_loss_reference_tensors()[1]
    shard1 = sequence_shard_for_rank(labels.size(1), 2, 1)
    assert torch.equal(rank0_result["right_label_halo"], labels[:, shard1.start])
    assert rank1_result["right_label_halo"] is None


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_collective_right_label_halo_feeds_sharded_lm_loss_reference() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_label_halo_sharded_lm_loss"
        _run_handoff_case(Path(tmpdir), result_path, "collective_label_halo_sharded_lm_loss", timeout_seconds=70.0)
        rank0_result = torch.load(f"{result_path}.rank0.pt", weights_only=True)
        rank1_result = torch.load(f"{result_path}.rank1.pt", weights_only=True)

    _assert_sharded_lm_loss_results_match_full_reference(rank0_result, rank1_result)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_collective_right_label_halo_batch_mismatch_fails_cleanly() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_label_halo_batch_mismatch"
        _run_handoff_case(Path(tmpdir), result_path, "collective_label_halo_batch_mismatch", timeout_seconds=45.0)
        results = [torch.load(f"{result_path}.rank{rank}.pt", weights_only=True) for rank in range(2)]

    for result in results:
        assert "collective_right_label_halo metadata mismatch" in result["error"]
        assert "batch" in result["error"]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_collective_right_label_halo_dtype_mismatch_fails_cleanly() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_label_halo_dtype_mismatch"
        _run_handoff_case(Path(tmpdir), result_path, "collective_label_halo_dtype_mismatch", timeout_seconds=45.0)
        results = [torch.load(f"{result_path}.rank{rank}.pt", weights_only=True) for rank in range(2)]

    for result in results:
        assert "collective_right_label_halo metadata mismatch" in result["error"]
        assert "dtype" in result["error"]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_four_rank_gloo_collective_right_label_halo_empty_tail_returns_none_for_empty_neighbors() -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = Path(tmpdir) / "collective_label_halo_empty_tail"
        _run_handoff_case(
            Path(tmpdir),
            result_path,
            "collective_label_halo_empty_tail",
            world_size=4,
            timeout_seconds=60.0,
        )
        results = [torch.load(f"{result_path}.rank{rank}.pt", weights_only=True) for rank in range(4)]

    torch.testing.assert_close(results[0]["right_label_halo"], torch.tensor([20, 40]))
    assert results[1]["right_label_halo"] is None
    assert results[2]["right_label_halo"] is None
    assert results[3]["right_label_halo"] is None
    assert [tuple(result["local_shape"].tolist()) for result in results] == [(2, 1), (2, 1), (2, 0), (2, 0)]


def _run_nccl_label_halo_case(
    tmpdir: Path,
    result_path: Path,
    *,
    timeout_seconds: float = 60.0,
) -> None:
    world_size = 2
    init_method = f"file://{tmpdir / 'rdzv_nccl_label_halo'}"
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=_nccl_label_halo_worker,
            args=(rank, world_size, init_method, str(result_path)),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()

        deadline = time.monotonic() + timeout_seconds
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        alive = [(idx, process) for idx, process in enumerate(processes) if process.is_alive()]
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode not in (0, None)]
        if alive:
            for _, process in alive:
                process.terminate()
            for _, process in alive:
                process.join(5.0)
            for _, process in alive:
                if process.is_alive():
                    process.kill()
                    process.join(5.0)
            alive_ranks = [idx for idx, _ in alive]
            if bad:
                pytest.fail(
                    f"NCCL label-halo case failed with worker exit codes {bad}; "
                    f"terminated still-live ranks {alive_ranks}"
                )
            pytest.fail(f"NCCL label-halo case timed out after {timeout_seconds}s with live ranks {alive_ranks}")
        if bad:
            pytest.fail(f"NCCL label-halo case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5.0)


def _nccl_label_halo_worker(rank: int, world_size: int, init_method: str, result_path: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    initialized = False
    try:
        dist.init_process_group(
            "nccl",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=20),
        )
        initialized = True
        local_labels = (
            torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long, device=device)
            if rank == 0
            else torch.tensor([[30, 31], [40, 41]], dtype=torch.long, device=device)
        )
        right_label_halo = collective_right_label_halo(
            local_labels,
            rank=rank,
            world_size=world_size,
            group=dist.group.WORLD,
        )
        dist.barrier(device_ids=[rank])
        torch.save(
            {
                "rank": rank,
                "backend": str(dist.get_backend(group=dist.group.WORLD)).lower(),
                "device_type": local_labels.device.type,
                "device_index": int(local_labels.device.index) if local_labels.device.index is not None else None,
                "dtype": str(local_labels.dtype),
                "local_labels": local_labels.detach().cpu(),
                "right_label_halo": right_label_halo.detach().cpu() if right_label_halo is not None else None,
            },
            f"{result_path}.rank{rank}.pt",
        )
    finally:
        if initialized:
            dist.destroy_process_group()


def _run_handoff_case(
    tmpdir: Path,
    result_path: Path,
    case: str,
    *,
    world_size: int = 2,
    timeout_seconds: float = 45.0,
) -> None:
    init_method = f"file://{tmpdir / f'rdzv_{case}'}"
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=_handoff_worker, args=(rank, world_size, init_method, str(result_path), case))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + timeout_seconds
    try:
        for process in processes:
            remaining = max(0.0, deadline - time.monotonic())
            process.join(remaining)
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
            pytest.fail(f"distributed handoff case {case!r} timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"distributed handoff case {case!r} failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5.0)


def _handoff_worker(rank: int, world_size: int, init_method: str, result_path: str, case: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=dt.timedelta(seconds=15),
    )
    try:
        if case == "basic":
            _basic_handoff_case(rank, result_path)
        elif case == "collective_basic":
            _basic_collective_handoff_case(rank, result_path)
        elif case == "scan":
            _scan_handoff_case(rank, result_path)
        elif case == "previous":
            _previous_handoff_case(rank, result_path)
        elif case == "toy_matrix":
            _toy_matrix_handoff_case(rank, result_path)
        elif case == "toy_decoder_layer":
            _toy_decoder_layer_handoff_case(rank, result_path)
        elif case == "sharded_lm_loss":
            _sharded_lm_loss_case(rank, result_path)
        elif case == "collective_label_halo":
            _collective_label_halo_case(rank, result_path)
        elif case == "collective_label_halo_sharded_lm_loss":
            _sharded_lm_loss_case(rank, result_path, use_collective_label_halo=True)
        elif case == "collective_label_halo_batch_mismatch":
            _collective_label_halo_metadata_mismatch_case(rank, result_path, mismatch="batch")
        elif case == "collective_label_halo_dtype_mismatch":
            _collective_label_halo_metadata_mismatch_case(rank, result_path, mismatch="dtype")
        elif case == "collective_label_halo_empty_tail":
            _collective_label_halo_empty_tail_case(rank, result_path)
        elif case == "collective_chain":
            _collective_chain_handoff_case(rank, world_size, result_path)
        elif case == "collective_chain_metadata_mismatch":
            _collective_chain_metadata_mismatch_case(rank, world_size, result_path)
        elif case == "toy_whole_model":
            _toy_whole_model_sequence_sharded_case(rank, result_path)
        elif case == "staged_two_handoff":
            _staged_two_handoff_case(rank, result_path)
        else:
            raise AssertionError(f"unknown handoff worker case: {case}")
    finally:
        dist.destroy_process_group()


def _sharded_lm_loss_reference_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len, hidden_dim, vocab = 2, 5, 4, 9
    gen = torch.Generator().manual_seed(271828)
    hidden = (torch.rand((batch, seq_len, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.7
    labels = torch.tensor([[0, 1, -100, 3, 4], [5, 6, 0, 1, 2]], dtype=torch.long)
    weight = (torch.rand((vocab, hidden_dim), generator=gen, dtype=torch.float64) - 0.5) * 0.9
    bias = (torch.rand((vocab,), generator=gen, dtype=torch.float64) - 0.5) * 0.2
    return hidden, labels, weight, bias


def _toy_whole_model_sequence_sharded_case(rank: int, result_path: str) -> None:
    token_ids = _toy_token_ids(seq_len=5)
    shard = sequence_shard_for_rank(token_ids.size(1), 2, rank)
    local_token_ids = token_ids[:, shard.start : shard.end].contiguous()
    params = {key: value.clone().requires_grad_() for key, value in _toy_whole_model_params().items()}
    local_embeddings = F.embedding(local_token_ids, params["embedding"])
    local_embeddings.retain_grad()
    right_label_halo = exchange_right_label_halo(local_token_ids, rank=rank, world_size=2, tag=70)

    if rank == 0:
        initial = _toy_initial_state().clone().requires_grad_()
        hidden = _toy_token_local_layer(local_embeddings, weight=params["local_pre_w"], bias=params["local_pre_b"])
        hidden, final_local_state = toy_sequence_sharded_decoder_layer(
            hidden,
            initial,
            seq_dim=1,
            **_toy_decoder_kwargs(params),
        )
        hidden = _toy_token_local_layer(hidden, weight=params["local_post_w"], bias=params["local_post_b"])
        trigger = recurrent_state_handoff(final_local_state, src_rank=0, dst_rank=1, tag=80)
        loss = sequence_sharded_shifted_lm_loss(
            hidden,
            local_token_ids,
            params["lm_head"].t(),
            shard=shard,
            right_label_halo=right_label_halo,
            chunk_tokens=2,
        )
        (loss + trigger.sum() * 0.0).backward()
        result = {
            "hidden": hidden.detach(),
            "loss": loss.detach(),
            "right_label_halo": right_label_halo.detach() if right_label_halo is not None else None,
            "embedding_output_grad": local_embeddings.grad.detach(),
            "initial_grad": initial.grad.detach(),
        }
        result.update({f"{name}_grad": _grad_or_zeros(param) for name, param in params.items()})
        torch.save(result, f"{result_path}.rank0.pt")
    else:
        placeholder = torch.empty(
            _TOY_BATCH,
            _TOY_HEADS,
            _TOY_STATE_DIM,
            _TOY_VALUE_DIM,
            dtype=params["embedding"].dtype,
            requires_grad=True,
        )
        received = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=80)
        hidden = _toy_token_local_layer(local_embeddings, weight=params["local_pre_w"], bias=params["local_pre_b"])
        hidden, final_state = toy_sequence_sharded_decoder_layer(
            hidden,
            received,
            seq_dim=1,
            **_toy_decoder_kwargs(params),
        )
        hidden = _toy_token_local_layer(hidden, weight=params["local_post_w"], bias=params["local_post_b"])
        loss = sequence_sharded_shifted_lm_loss(
            hidden,
            local_token_ids,
            params["lm_head"].t(),
            shard=shard,
            right_label_halo=right_label_halo,
            chunk_tokens=2,
        )
        loss.backward()
        result = {
            "hidden": hidden.detach(),
            "final_state": final_state.detach(),
            "loss": loss.detach(),
            "right_label_halo": right_label_halo.detach() if right_label_halo is not None else None,
            "embedding_output_grad": local_embeddings.grad.detach(),
        }
        result.update({f"{name}_grad": _grad_or_zeros(param) for name, param in params.items()})
        torch.save(result, f"{result_path}.rank1.pt")


def _collective_label_halo_case(rank: int, result_path: str) -> None:
    _, labels, _, _ = _sharded_lm_loss_reference_tensors()
    shard = sequence_shard_for_rank(labels.size(1), 2, rank)
    local_labels = labels[:, shard.start : shard.end].contiguous()
    right_label_halo = collective_right_label_halo(local_labels, rank=rank, world_size=2)
    torch.save(
        {"right_label_halo": right_label_halo.detach() if right_label_halo is not None else None},
        f"{result_path}.rank{rank}.pt",
    )


def _collective_label_halo_metadata_mismatch_case(rank: int, result_path: str, *, mismatch: str) -> None:
    if mismatch == "batch":
        local_labels = torch.tensor([[10], [20]], dtype=torch.long) if rank == 0 else torch.tensor([[30], [40], [50]], dtype=torch.long)
    elif mismatch == "dtype":
        local_labels = torch.tensor([[10], [20]], dtype=torch.long) if rank == 0 else torch.tensor([[30], [40]], dtype=torch.int32)
    else:
        raise AssertionError(f"unknown collective label halo mismatch mode: {mismatch}")

    try:
        right_label_halo = collective_right_label_halo(local_labels, rank=rank, world_size=2)
    except RuntimeError as exc:
        torch.save({"error": str(exc)}, f"{result_path}.rank{rank}.pt")
        return
    torch.save(
        {
            "error": "",
            "right_label_halo": right_label_halo.detach() if right_label_halo is not None else None,
        },
        f"{result_path}.rank{rank}.pt",
    )


def _collective_label_halo_empty_tail_case(rank: int, result_path: str) -> None:
    labels = torch.tensor([[10, 20], [30, 40]], dtype=torch.long)
    world_size = 4
    shard = sequence_shard_for_rank(labels.size(1), world_size, rank)
    local_labels = labels[:, shard.start : shard.end].contiguous()
    right_label_halo = collective_right_label_halo(local_labels, rank=rank, world_size=world_size)
    torch.save(
        {
            "right_label_halo": right_label_halo.detach() if right_label_halo is not None else None,
            "local_shape": torch.tensor(local_labels.shape, dtype=torch.long),
        },
        f"{result_path}.rank{rank}.pt",
    )


def _chain_leaf_for_rank(rank: int) -> torch.Tensor:
    return torch.tensor([1.0 + 0.5 * rank, -0.25 - 0.75 * rank], dtype=torch.float64)


def _chain_scale_for_rank(rank: int) -> torch.Tensor:
    return torch.tensor([2.0 + rank, -1.5 - 0.25 * rank], dtype=torch.float64)


def _chain_offset_for_rank(rank: int) -> torch.Tensor:
    return torch.tensor([0.125 * rank, -0.375 * rank], dtype=torch.float64)


def _chain_state_for_rank(rank: int) -> torch.Tensor:
    return _chain_leaf_for_rank(rank) * _chain_scale_for_rank(rank) + _chain_offset_for_rank(rank)


def _chain_remote_weight_for_rank(rank: int) -> torch.Tensor:
    return torch.tensor([0.5 + 0.25 * rank, -1.25 + 0.5 * rank], dtype=torch.float64)


def _expected_chain_leaf_grad(rank: int, world_size: int) -> torch.Tensor:
    if rank >= world_size - 1:
        return torch.zeros(2, dtype=torch.float64)
    return _chain_remote_weight_for_rank(rank + 1) * _chain_scale_for_rank(rank)


def _assert_collective_chain_results(results: list[dict[str, torch.Tensor | int | bool | None]]) -> None:
    world_size = len(results)
    assert world_size >= 2
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        assert result["world_size"] == world_size
        assert result["has_send_trigger"] == (rank < world_size - 1)
        torch.testing.assert_close(result["leaf_grad"], _expected_chain_leaf_grad(rank, world_size), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(result["local_state"], _chain_state_for_rank(rank), rtol=1e-12, atol=1e-12)
        if rank == 0:
            assert result["received_state"] is None
            assert result["placeholder_grad"] is None
        else:
            torch.testing.assert_close(result["received_state"], _chain_state_for_rank(rank - 1), rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(result["placeholder_grad"], torch.zeros(2, dtype=torch.float64), rtol=0.0, atol=0.0)


def _collective_chain_handoff_case(rank: int, world_size: int, result_path: str) -> None:
    leaf = _chain_leaf_for_rank(rank).clone().requires_grad_()
    local_state = leaf * _chain_scale_for_rank(rank) + _chain_offset_for_rank(rank)
    local_state.retain_grad()
    placeholder = torch.empty_like(local_state, requires_grad=True) if rank > 0 else None
    handoff = previous_rank_collective_chain_handoff(
        local_state,
        receive_placeholder=placeholder,
        rank=rank,
        world_size=world_size,
        handoff_id=710,
    )
    loss = local_state.sum() * 0.0
    if handoff.received_state is not None:
        loss = loss + (handoff.received_state * _chain_remote_weight_for_rank(rank)).sum()
    if handoff.send_trigger is not None:
        loss = loss + handoff.send_trigger.sum() * 0.0
    loss.backward()
    torch.save(
        {
            "rank": rank,
            "world_size": world_size,
            "local_state": local_state.detach(),
            "received_state": handoff.received_state.detach() if handoff.received_state is not None else None,
            "has_send_trigger": handoff.send_trigger is not None,
            "leaf_grad": leaf.grad.detach(),
            "local_state_grad": local_state.grad.detach(),
            "placeholder_grad": placeholder.grad.detach() if placeholder is not None and placeholder.grad is not None else None,
        },
        f"{result_path}.rank{rank}.pt",
    )


def _collective_chain_metadata_mismatch_case(rank: int, world_size: int, result_path: str) -> None:
    leaf = _chain_leaf_for_rank(rank).clone().requires_grad_()
    local_state = leaf * _chain_scale_for_rank(rank) + _chain_offset_for_rank(rank)
    if rank == 1:
        placeholder = torch.empty(3, dtype=local_state.dtype, requires_grad=True)
    elif rank > 0:
        placeholder = torch.empty_like(local_state, requires_grad=True)
    else:
        placeholder = None
    try:
        handoff = previous_rank_collective_chain_handoff(
            local_state,
            receive_placeholder=placeholder,
            rank=rank,
            world_size=world_size,
            handoff_id=720,
        )
    except RuntimeError as exc:
        torch.save({"error": str(exc)}, f"{result_path}.rank{rank}.pt")
        return
    torch.save(
        {
            "error": "",
            "received_state": handoff.received_state.detach() if handoff.received_state is not None else None,
        },
        f"{result_path}.rank{rank}.pt",
    )


def _sharded_lm_loss_case(rank: int, result_path: str, *, use_collective_label_halo: bool = False) -> None:
    hidden, labels, weight, bias = _sharded_lm_loss_reference_tensors()
    shard = sequence_shard_for_rank(labels.size(1), 2, rank)
    local_hidden = hidden[:, shard.start : shard.end, :].clone().requires_grad_()
    local_labels = labels[:, shard.start : shard.end].contiguous()
    local_weight = weight.clone().requires_grad_()
    local_bias = bias.clone().requires_grad_()
    if use_collective_label_halo:
        right_label_halo = collective_right_label_halo(local_labels, rank=rank, world_size=2)
    else:
        right_label_halo = exchange_right_label_halo(local_labels, rank=rank, world_size=2, tag=60)

    loss = sequence_sharded_shifted_lm_loss(
        local_hidden,
        local_labels,
        local_weight,
        shard=shard,
        right_label_halo=right_label_halo,
        lm_head_bias=local_bias,
        chunk_tokens=2,
    )
    loss.backward()
    torch.save(
        {
            "loss": loss.detach(),
            "hidden_grad": local_hidden.grad.detach(),
            "weight_grad": local_weight.grad.detach(),
            "bias_grad": local_bias.grad.detach(),
            "right_label_halo": right_label_halo.detach() if right_label_halo is not None else None,
        },
        f"{result_path}.rank{rank}.pt",
    )


def _two_handoff_params(dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    """Deterministic params for a three-block L->mix->L two-handoff toy stack."""

    gen = torch.Generator().manual_seed(515151)

    def _weight(shape: tuple[int, ...], scale: float = 0.4) -> torch.Tensor:
        return (torch.rand(shape, generator=gen, dtype=dtype) - 0.5) * scale

    dim = _TWO_HANDOFF_DIM
    return {
        "rec0_w": _weight((dim, dim), scale=0.5),
        "mix_w": _weight((dim, dim), scale=0.5),
        "rec1_w": _weight((dim, dim), scale=0.5),
        "head_w": _weight((dim, dim), scale=0.7),
    }


def _two_handoff_inputs(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(606060)
    return (torch.rand((1, 4, _TWO_HANDOFF_DIM), generator=gen, dtype=dtype) - 0.5) * 2.0


def _two_handoff_recurrent_scan(local_hidden: torch.Tensor, initial_state: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A tiny causal recurrent scan whose only cross-shard dependency is its state."""

    def step_fn(state: torch.Tensor, token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        next_state = torch.tanh(state + token @ weight)
        return next_state, next_state

    return serial_recurrent_scan_reference(local_hidden, initial_state, step_fn, seq_dim=1)


def _two_handoff_initial_state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.zeros((1, _TWO_HANDOFF_DIM), dtype=dtype)


def _two_handoff_reference_forward(
    inputs: torch.Tensor,
    params: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full-sequence reference: recurrent block 0, token-local mix, recurrent block 2."""

    h0, _ = _two_handoff_recurrent_scan(inputs, _two_handoff_initial_state(inputs.dtype), params["rec0_w"])
    h1 = h0 + torch.tanh(h0 @ params["mix_w"])
    h2, _ = _two_handoff_recurrent_scan(h1, _two_handoff_initial_state(inputs.dtype), params["rec1_w"])
    return h0, h1, h2


def _two_handoff_loss(h2: torch.Tensor, head_w: torch.Tensor) -> torch.Tensor:
    return (h2 @ head_w).sum()


def _zero_or_grad(grad: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    return grad.detach() if grad is not None else torch.zeros_like(like.detach())


def _staged_two_handoff_case(rank: int, result_path: str) -> None:
    """Prove two same-direction handoffs are safe only with explicit backward phases.

    Forward order is handoff0 (after recurrent block 0) then handoff1 (after
    recurrent block 2). Backward is staged so both ranks enter the matching P2P
    operations in reverse: handoff1 first, handoff0 second.
    """

    inputs = _two_handoff_inputs()
    shard = sequence_shard_for_rank(inputs.size(1), 2, rank)
    local_inputs = inputs[:, shard.start : shard.end, :].clone().requires_grad_()
    params = {key: value.clone().requires_grad_() for key, value in _two_handoff_params().items()}

    if rank == 0:
        h0_local, state0 = _two_handoff_recurrent_scan(local_inputs, _two_handoff_initial_state(), params["rec0_w"])
        trigger0 = recurrent_state_handoff(state0, src_rank=0, dst_rank=1, tag=_TWO_HANDOFF_TAG0)
        h1_local = h0_local + torch.tanh(h0_local @ params["mix_w"])
        h2_local, state1 = _two_handoff_recurrent_scan(h1_local, _two_handoff_initial_state(), params["rec1_w"])
        trigger1 = recurrent_state_handoff(state1, src_rank=0, dst_rank=1, tag=_TWO_HANDOFF_TAG1)
        loss = _two_handoff_loss(h2_local, params["head_w"])

        # Phase A: recurrent block 2 + later handoff. This blocks until rank1 sends
        # handoff1's remote gradient, then returns the total gradient at h1_local.
        grad_h1, grad_state1, grad_rec1_w, grad_head_w = torch.autograd.grad(
            loss + trigger1.sum() * 0.0,
            [h1_local, state1, params["rec1_w"], params["head_w"]],
            retain_graph=True,
            allow_unused=True,
        )
        grad_h1 = _zero_or_grad(grad_h1, h1_local)
        grad_state1 = _zero_or_grad(grad_state1, state1)
        grad_rec1_w = _zero_or_grad(grad_rec1_w, params["rec1_w"])
        grad_head_w = _zero_or_grad(grad_head_w, params["head_w"])

        # Phase B: token-local mix + recurrent block 0 + earlier handoff.
        grad_inputs, grad_state0, grad_rec0_w, grad_mix_w = torch.autograd.grad(
            [h1_local, trigger0],
            [local_inputs, state0, params["rec0_w"], params["mix_w"]],
            grad_outputs=[grad_h1, torch.zeros_like(trigger0)],
            retain_graph=False,
            allow_unused=True,
        )
        result = {
            "h2": h2_local.detach(),
            "loss": loss.detach(),
            "input_grad": _zero_or_grad(grad_inputs, local_inputs),
            "state0_grad_norm": _zero_or_grad(grad_state0, state0).norm(),
            "state1_grad_norm": grad_state1.norm(),
            "rec0_w_grad": _zero_or_grad(grad_rec0_w, params["rec0_w"]),
            "mix_w_grad": _zero_or_grad(grad_mix_w, params["mix_w"]),
            "rec1_w_grad": grad_rec1_w,
            "head_w_grad": grad_head_w,
        }
        torch.save(result, f"{result_path}.rank0.pt")
    else:
        # Forward must still receive handoff0 before handoff1 because h1 depends on h0.
        placeholder0 = torch.empty(1, _TWO_HANDOFF_DIM, dtype=params["rec0_w"].dtype, requires_grad=True)
        received0 = recurrent_state_handoff(placeholder0, src_rank=0, dst_rank=1, tag=_TWO_HANDOFF_TAG0)
        h0_local, _ = _two_handoff_recurrent_scan(local_inputs, received0, params["rec0_w"])
        h1_local = h0_local + torch.tanh(h0_local @ params["mix_w"])
        placeholder1 = torch.empty(1, _TWO_HANDOFF_DIM, dtype=params["rec0_w"].dtype, requires_grad=True)
        received1 = recurrent_state_handoff(placeholder1, src_rank=0, dst_rank=1, tag=_TWO_HANDOFF_TAG1)
        h2_local, _ = _two_handoff_recurrent_scan(h1_local, received1, params["rec1_w"])
        loss = _two_handoff_loss(h2_local, params["head_w"])

        # Phase A: recurrent block 2 only. Including placeholder1 forces the later
        # destination-side handoff backward to run now.
        grad_h1, grad_placeholder1, grad_rec1_w, grad_head_w = torch.autograd.grad(
            loss,
            [h1_local, placeholder1, params["rec1_w"], params["head_w"]],
            retain_graph=True,
            allow_unused=True,
        )
        grad_h1 = _zero_or_grad(grad_h1, h1_local)
        grad_placeholder1 = _zero_or_grad(grad_placeholder1, placeholder1)
        grad_rec1_w = _zero_or_grad(grad_rec1_w, params["rec1_w"])
        grad_head_w = _zero_or_grad(grad_head_w, params["head_w"])

        # Phase B: propagate the h1 gradient through mix + recurrent block 0.
        # Including placeholder0 forces the earlier destination-side handoff backward.
        grad_inputs, grad_placeholder0, grad_rec0_w, grad_mix_w = torch.autograd.grad(
            h1_local,
            [local_inputs, placeholder0, params["rec0_w"], params["mix_w"]],
            grad_outputs=grad_h1,
            retain_graph=False,
            allow_unused=True,
        )
        result = {
            "h2": h2_local.detach(),
            "loss": loss.detach(),
            "input_grad": _zero_or_grad(grad_inputs, local_inputs),
            "placeholder0_grad_norm": _zero_or_grad(grad_placeholder0, placeholder0).norm(),
            "placeholder1_grad_norm": grad_placeholder1.norm(),
            "rec0_w_grad": _zero_or_grad(grad_rec0_w, params["rec0_w"]),
            "mix_w_grad": _zero_or_grad(grad_mix_w, params["mix_w"]),
            "rec1_w_grad": grad_rec1_w,
            "head_w_grad": grad_head_w,
        }
        torch.save(result, f"{result_path}.rank1.pt")


def _run_basic_handoff_case(rank: int, result_path: str, handoff: object) -> None:
    if rank == 0:
        upstream_leaf = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        nonleaf_state = upstream_leaf * 3.0
        nonleaf_state.retain_grad()
        trigger = handoff(nonleaf_state)
        # Source rank must enter backward via a zero trigger to receive dst's remote gradient.
        loss = trigger.sum() * 0.0
        loss.backward()
        torch.save(
            {
                "upstream_grad": upstream_leaf.grad.detach(),
                "nonleaf_grad": nonleaf_state.grad.detach(),
            },
            result_path,
        )
    else:
        # Destination placeholder must require grad so autograd traverses the custom primitive.
        placeholder = torch.empty(3, requires_grad=True)
        received = handoff(placeholder)
        remote_loss = (received * torch.tensor([6.0, -2.0, 1.0])).sum()
        remote_loss.backward()


def _basic_handoff_case(rank: int, result_path: str) -> None:
    _run_basic_handoff_case(
        rank,
        result_path,
        lambda tensor: recurrent_state_handoff(tensor, src_rank=0, dst_rank=1, tag=10),
    )


def _basic_collective_handoff_case(rank: int, result_path: str) -> None:
    _run_basic_handoff_case(
        rank,
        result_path,
        lambda tensor: collective_recurrent_state_handoff(tensor, src_rank=0, dst_rank=1, handoff_id=10),
    )


def _scan_handoff_case(rank: int, result_path: str) -> None:
    shard0_token = torch.tensor([0.25, 0.5, -1.0])
    shard1_token = torch.tensor([-0.75, 1.5, 2.0])
    remote_weight = torch.tensor([1.5, -0.25, 0.75])

    if rank == 0:
        x = torch.tensor([1.0, -2.0, 0.5], requires_grad=True)
        weight = torch.tensor(
            [
                [0.20, -0.10, 0.05],
                [0.30, 0.40, -0.20],
                [-0.50, 0.10, 0.25],
            ],
            requires_grad=True,
        )
        initial = x * 2.0
        state_after_shard0 = torch.tanh(initial + shard0_token @ weight)
        trigger = recurrent_state_handoff(state_after_shard0, src_rank=0, dst_rank=1, tag=20)
        (trigger.sum() * 0.0).backward()
        torch.save(
            {
                "x_grad": x.grad.detach(),
                "weight_grad": weight.grad.detach(),
            },
            f"{result_path}.rank0.pt",
        )
    else:
        weight = torch.tensor(
            [
                [0.20, -0.10, 0.05],
                [0.30, 0.40, -0.20],
                [-0.50, 0.10, 0.25],
            ],
            requires_grad=True,
        )
        placeholder = torch.empty(3, requires_grad=True)
        received = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=20)
        final_state = torch.tanh(received + shard1_token @ weight)
        remote_loss = (final_state * remote_weight).sum() + final_state.sum() * 0.1
        remote_loss.backward()
        torch.save(
            {
                "weight_grad": weight.grad.detach(),
                "final_state": final_state.detach(),
                "loss": remote_loss.detach(),
            },
            f"{result_path}.rank1.pt",
        )


def _previous_handoff_case(rank: int, result_path: str) -> None:
    if rank == 0:
        leaf = torch.tensor([2.0, -1.0], requires_grad=True)
        trigger = previous_rank_handoff(leaf * 7.0, rank=rank, world_size=2, tag=30)
        (trigger.sum() * 0.0).backward()
        torch.save({"rank0_leaf_grad": leaf.grad.detach()}, f"{result_path}.rank0.pt")
    else:
        placeholder = torch.empty(2, requires_grad=True)
        received = previous_rank_handoff(placeholder, rank=rank, world_size=2, tag=30)
        assert received.requires_grad
        (received * torch.tensor([4.0 / 7.0, 5.0 / 7.0])).sum().backward()
        torch.save(
            {
                "rank1_placeholder_grad": placeholder.grad.detach() if placeholder.grad is not None else None,
                "rank1_received_requires_grad": received.requires_grad,
            },
            f"{result_path}.rank1.pt",
        )


def _grad_or_zeros(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.grad.detach() if tensor.grad is not None else torch.zeros_like(tensor.detach())


def _toy_matrix_handoff_case(rank: int, result_path: str) -> None:
    seq_len = 5
    shard = sequence_shard_for_rank(seq_len, 2, rank)
    full_inputs = _toy_inputs(seq_len)
    local_inputs = shard_sequence_tensor(full_inputs, shard, seq_dim=1).clone().requires_grad_()
    weights = {key: value.clone().requires_grad_() for key, value in _toy_projection_weights().items()}

    if rank == 0:
        initial = _toy_initial_state().clone().requires_grad_()
        local_outputs, final_local_state = toy_gated_delta_matrix_scan(local_inputs, initial, seq_dim=1, **weights)
        trigger = recurrent_state_handoff(final_local_state, src_rank=0, dst_rank=1, tag=40)
        local_loss = _toy_output_loss(local_outputs)
        (local_loss + trigger.sum() * 0.0).backward()
        result = {
            "outputs": local_outputs.detach(),
            "loss": local_loss.detach(),
            "input_grad": local_inputs.grad.detach(),
            "initial_grad": initial.grad.detach(),
        }
        result.update({f"{name}_grad": _grad_or_zeros(weight) for name, weight in weights.items()})
        torch.save(result, f"{result_path}.rank0.pt")
    else:
        placeholder = torch.empty(
            _TOY_BATCH,
            _TOY_HEADS,
            _TOY_STATE_DIM,
            _TOY_VALUE_DIM,
            dtype=full_inputs.dtype,
            requires_grad=True,
        )
        received = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=40)
        local_outputs, final_state = toy_gated_delta_matrix_scan(local_inputs, received, seq_dim=1, **weights)
        loss = _toy_output_loss(local_outputs) + _toy_final_state_loss(final_state)
        loss.backward()
        result = {
            "outputs": local_outputs.detach(),
            "final_state": final_state.detach(),
            "loss": loss.detach(),
            "input_grad": local_inputs.grad.detach(),
        }
        result.update({f"{name}_grad": _grad_or_zeros(weight) for name, weight in weights.items()})
        torch.save(result, f"{result_path}.rank1.pt")


def _toy_decoder_layer_handoff_case(rank: int, result_path: str) -> None:
    local_token_ids, local_targets, loss_len, right_label_halo = _toy_decoder_rank_inputs(rank)
    params = {key: value.clone().requires_grad_() for key, value in _toy_decoder_params().items()}
    local_embeddings = F.embedding(local_token_ids, params["embedding"])
    local_embeddings.retain_grad()

    if rank == 0:
        initial = _toy_initial_state().clone().requires_grad_()
        hidden, final_local_state = toy_sequence_sharded_decoder_layer(
            local_embeddings,
            initial,
            seq_dim=1,
            **_toy_decoder_kwargs(params),
        )
        trigger = recurrent_state_handoff(final_local_state, src_rank=0, dst_rank=1, tag=50)
        loss = _toy_shifted_lm_loss(hidden[:, :loss_len, :], local_targets, params["lm_head"])
        (loss + trigger.sum() * 0.0).backward()
        result = {
            "hidden": hidden.detach(),
            "loss": loss.detach(),
            "targets": local_targets.detach(),
            "right_label_halo": right_label_halo.detach(),
            "local_embedding_shape": torch.tensor(local_embeddings.shape),
            "embedding_output_grad": local_embeddings.grad.detach(),
            "initial_grad": initial.grad.detach(),
        }
        result.update({f"{name}_grad": _grad_or_zeros(param) for name, param in params.items()})
        torch.save(result, f"{result_path}.rank0.pt")
    else:
        placeholder = torch.empty(
            _TOY_BATCH,
            _TOY_HEADS,
            _TOY_STATE_DIM,
            _TOY_VALUE_DIM,
            dtype=params["embedding"].dtype,
            requires_grad=True,
        )
        received = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=50)
        hidden, final_state = toy_sequence_sharded_decoder_layer(
            local_embeddings,
            received,
            seq_dim=1,
            **_toy_decoder_kwargs(params),
        )
        loss = _toy_shifted_lm_loss(hidden[:, :loss_len, :], local_targets, params["lm_head"])
        loss.backward()
        result = {
            "hidden": hidden.detach(),
            "final_state": final_state.detach(),
            "loss": loss.detach(),
            "targets": local_targets.detach(),
            "local_embedding_shape": torch.tensor(local_embeddings.shape),
            "embedding_output_grad": local_embeddings.grad.detach(),
        }
        result.update({f"{name}_grad": _grad_or_zeros(param) for name, param in params.items()})
        torch.save(result, f"{result_path}.rank1.pt")
