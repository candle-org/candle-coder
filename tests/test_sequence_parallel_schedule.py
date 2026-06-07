from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.sequence_parallel_schedule import (  # noqa: E402
    SequenceParallelBackwardStage,
    run_sequence_sharded_staged_backward,
)


def _make_three_stage_model() -> torch.nn.ModuleList:
    torch.manual_seed(1234)
    return torch.nn.ModuleList(
        [
            torch.nn.Linear(5, 7),
            torch.nn.Linear(7, 6),
            torch.nn.Linear(6, 4),
        ]
    ).to(dtype=torch.float64)


def _clone_three_stage_model(model: torch.nn.ModuleList) -> torch.nn.ModuleList:
    clone = _make_three_stage_model()
    clone.load_state_dict(model.state_dict())
    return clone


def _forward(model: torch.nn.ModuleList, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h0 = torch.tanh(model[0](x))
    h1 = F.silu(model[1](h0))
    out = model[2](h1)
    return h0, h1, out, (out.square().mean() + out[..., 0].sum() * 0.01)


def test_staged_backward_matches_plain_backward_for_in_process_chain() -> None:
    reference_model = _make_three_stage_model()
    staged_model = _clone_three_stage_model(reference_model)

    x_ref = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    x_staged = x_ref.detach().clone().requires_grad_(True)

    _, _, _, ref_loss = _forward(reference_model, x_ref)
    ref_loss.backward()

    h0, h1, _, staged_loss = _forward(staged_model, x_staged)
    input_grad = run_sequence_sharded_staged_backward(
        [
            SequenceParallelBackwardStage(
                name="stage2",
                root=staged_loss,
                input=h1,
                params=tuple(staged_model[2].parameters()),
                use_previous_grad=False,
            ),
            SequenceParallelBackwardStage(
                name="stage1",
                output=h1,
                input=h0,
                params=tuple(staged_model[1].parameters()),
            ),
            SequenceParallelBackwardStage(
                name="stage0",
                output=h0,
                input=x_staged,
                params=tuple(staged_model[0].parameters()),
            ),
        ]
    )

    assert input_grad is not None
    torch.testing.assert_close(input_grad, x_ref.grad)
    torch.testing.assert_close(x_staged.grad, None)

    for ref_param, staged_param in zip(reference_model.parameters(), staged_model.parameters(), strict=True):
        torch.testing.assert_close(staged_param.grad, ref_param.grad)


def test_staged_backward_rejects_unused_stage_input_by_default() -> None:
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    out = (x @ weight).square().sum()
    # ``unrelated`` is not part of the graph that produced ``out``.
    unrelated = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)

    with pytest.raises(RuntimeError):
        run_sequence_sharded_staged_backward(
            [
                SequenceParallelBackwardStage(
                    name="bad-input",
                    root=out,
                    input=unrelated,
                    params=(weight,),
                    use_previous_grad=False,
                )
            ]
        )


def test_staged_backward_zero_fills_unused_input_when_allow_unused() -> None:
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    out = (x @ weight).square().sum()
    unrelated = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)

    input_grad = run_sequence_sharded_staged_backward(
        [
            SequenceParallelBackwardStage(
                name="unused-but-allowed",
                root=out,
                input=unrelated,
                params=(weight,),
                use_previous_grad=False,
            )
        ],
        allow_unused=True,
    )

    assert input_grad is not None
    torch.testing.assert_close(input_grad, torch.zeros_like(unrelated))
    assert weight.grad is not None


def test_staged_backward_rejects_unused_auxiliary_input() -> None:
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    out = (x @ weight).square().sum()
    # An auxiliary placeholder that is not connected to the stage roots must fail,
    # because in distributed use that means a handoff backward never ran.
    disconnected_placeholder = torch.randn(3, dtype=torch.float64, requires_grad=True)

    with pytest.raises(RuntimeError):
        run_sequence_sharded_staged_backward(
            [
                SequenceParallelBackwardStage(
                    name="dangling-aux",
                    root=out,
                    input=x,
                    params=(weight,),
                    auxiliary_inputs=(disconnected_placeholder,),
                    use_previous_grad=False,
                )
            ],
            allow_unused=True,
        )


def test_staged_backward_does_not_double_count_repeated_param_in_one_stage() -> None:
    torch.manual_seed(7)
    layer = torch.nn.Linear(4, 4, dtype=torch.float64)
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)

    reference = layer.weight.detach().clone()
    out = (layer(x)).square().sum()
    out.backward()
    expected_weight_grad = layer.weight.grad.detach().clone()
    expected_bias_grad = layer.bias.grad.detach().clone()

    layer.zero_grad(set_to_none=True)
    x2 = x.detach().clone().requires_grad_(True)
    out2 = (layer(x2)).square().sum()
    run_sequence_sharded_staged_backward(
        [
            SequenceParallelBackwardStage(
                name="repeated-param",
                root=out2,
                input=x2,
                # Intentionally list the weight twice in the same stage.
                params=(layer.weight, layer.bias, layer.weight),
                use_previous_grad=False,
            )
        ]
    )

    torch.testing.assert_close(layer.weight.detach(), reference)
    torch.testing.assert_close(layer.weight.grad, expected_weight_grad)
    torch.testing.assert_close(layer.bias.grad, expected_bias_grad)


def test_staged_backward_supports_complex_scalar_root() -> None:
    z = torch.randn(3, dtype=torch.complex128, requires_grad=True)
    weight = torch.randn(3, dtype=torch.complex128, requires_grad=True)
    # A complex scalar root must receive an explicit ones-like grad output.
    root = (z * weight).sum()

    run_sequence_sharded_staged_backward(
        [
            SequenceParallelBackwardStage(
                name="complex-root",
                root=root,
                input=z,
                params=(weight,),
                use_previous_grad=False,
            )
        ]
    )

    assert weight.grad is not None
