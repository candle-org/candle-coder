from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.qwen35_sequence_parallel import (  # noqa: E402
    Qwen35BackwardHandoff,
    Qwen35LayerPlanEntry,
    build_qwen35_layer_plan_backward_stages,
    run_qwen35_layer_plan_staged_backward,
)
from training.sequence_parallel_primitives import PreviousRankChainHandoff  # noqa: E402


def _make_three_stage_model() -> torch.nn.ModuleList:
    torch.manual_seed(240605)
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


def _forward(model: torch.nn.ModuleList, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h0 = torch.tanh(model[0](x))
    h1 = F.silu(model[1](h0))
    out = model[2](h1)
    loss = out.square().mean() + out[..., 0].sum() * 0.01
    return h0, h1, loss


def test_layer_plan_builder_reverses_forward_order_and_maps_handoff() -> None:
    model = _make_three_stage_model()
    x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    h0, h1, loss = _forward(model, x)
    trigger = torch.randn(11, dtype=torch.float64, requires_grad=True)
    placeholder = torch.randn(11, dtype=torch.float64, requires_grad=True)

    stages = build_qwen35_layer_plan_backward_stages(
        [
            Qwen35LayerPlanEntry(
                name="linear0-prefix",
                layer_idx=0,
                kind="linear_attention",
                input=x,
                output=h0,
                params=tuple(model[0].parameters()),
            ),
            Qwen35LayerPlanEntry(
                name="full-middle",
                layer_idx=1,
                kind="full_attention",
                input=h0,
                output=h1,
                params=tuple(model[1].parameters()),
            ),
            Qwen35LayerPlanEntry(
                name="linear1-loss-handoff",
                layer_idx=2,
                kind="linear_attention",
                input=h1,
                output=None,
                params=tuple(model[2].parameters()),
                handoff=Qwen35BackwardHandoff(trigger=trigger, placeholder=placeholder),
            ),
        ],
        loss=loss,
    )

    assert [stage.name for stage in stages] == ["linear1-loss-handoff", "full-middle", "linear0-prefix"]
    assert stages[0].root is loss
    assert stages[0].input is h1
    assert stages[0].output is None
    assert stages[0].use_previous_grad is False
    assert len(stages[0].zero_grad_roots) == 1
    assert stages[0].zero_grad_roots[0] is trigger
    assert len(stages[0].auxiliary_inputs) == 1
    assert stages[0].auxiliary_inputs[0] is placeholder
    assert stages[1].root is None
    assert stages[1].output is h1
    assert stages[1].input is h0
    assert stages[1].use_previous_grad is True
    assert stages[2].output is h0
    assert stages[2].input is x


def test_layer_plan_staged_backward_matches_plain_backward_for_cpu_chain() -> None:
    reference_model = _make_three_stage_model()
    staged_model = _clone_three_stage_model(reference_model)

    x_ref = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    x_staged = x_ref.detach().clone().requires_grad_(True)

    _, _, ref_loss = _forward(reference_model, x_ref)
    ref_loss.backward()

    h0, h1, staged_loss = _forward(staged_model, x_staged)
    input_grad = run_qwen35_layer_plan_staged_backward(
        [
            Qwen35LayerPlanEntry(
                name="stage0",
                kind="linear_attention",
                input=x_staged,
                output=h0,
                params=tuple(staged_model[0].parameters()),
            ),
            Qwen35LayerPlanEntry(
                name="stage1",
                kind="full_attention",
                input=h0,
                output=h1,
                params=tuple(staged_model[1].parameters()),
            ),
            Qwen35LayerPlanEntry(
                name="stage2",
                kind="linear_attention",
                input=h1,
                output=None,
                params=tuple(staged_model[2].parameters()),
            ),
        ],
        loss=staged_loss,
    )

    assert input_grad is not None
    torch.testing.assert_close(input_grad, x_ref.grad)
    assert x_staged.grad is None
    for ref_param, staged_param in zip(reference_model.parameters(), staged_model.parameters(), strict=True):
        torch.testing.assert_close(staged_param.grad, ref_param.grad)


def test_layer_plan_builder_rejects_empty_plan() -> None:
    loss = torch.randn((), dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="at least one"):
        build_qwen35_layer_plan_backward_stages([], loss=loss)


def test_layer_plan_builder_rejects_duplicate_names() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    h = x * 2.0
    loss = h.square().sum()

    with pytest.raises(ValueError, match="duplicate"):
        build_qwen35_layer_plan_backward_stages(
            [
                Qwen35LayerPlanEntry(name="dup", input=x, output=h),
                Qwen35LayerPlanEntry(name="dup", input=h, output=None),
            ],
            loss=loss,
        )


def test_layer_plan_builder_rejects_non_terminal_missing_output() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    h = x * 2.0
    loss = h.square().sum()

    with pytest.raises(ValueError, match="output is required for non-terminal"):
        build_qwen35_layer_plan_backward_stages(
            [
                Qwen35LayerPlanEntry(name="missing", input=x, output=None),
                Qwen35LayerPlanEntry(name="tail", input=h, output=None),
            ],
            loss=loss,
        )


def test_layer_plan_builder_rejects_adjacent_boundary_object_mismatch() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    h = x * 2.0
    h_alias = h.clone()
    loss = h_alias.square().sum()

    with pytest.raises(ValueError, match="same tensor object"):
        build_qwen35_layer_plan_backward_stages(
            [
                Qwen35LayerPlanEntry(name="prefix", input=x, output=h),
                Qwen35LayerPlanEntry(name="tail", input=h_alias, output=None),
            ],
            loss=loss,
        )


@pytest.mark.parametrize("bad_kind", ["", "full_attention", "mlp", "linar_attention"])
def test_layer_plan_builder_rejects_handoff_on_non_linear_kind(bad_kind: str) -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()
    trigger = torch.randn(5, dtype=torch.float64, requires_grad=True)

    with pytest.raises(ValueError, match="linear-attention"):
        build_qwen35_layer_plan_backward_stages(
            [
                Qwen35LayerPlanEntry(
                    name="bad-handoff",
                    kind=bad_kind,
                    input=x,
                    output=None,
                    handoff=Qwen35BackwardHandoff(trigger=trigger),
                )
            ],
            loss=loss,
        )


def test_layer_plan_builder_rejects_non_flat_handoff_tensor() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()
    trigger = torch.randn(1, 5, dtype=torch.float64, requires_grad=True)

    with pytest.raises(ValueError, match="flat packed boundary"):
        build_qwen35_layer_plan_backward_stages(
            [
                Qwen35LayerPlanEntry(
                    name="bad-handoff-shape",
                    kind="linear_attention",
                    input=x,
                    output=None,
                    handoff=Qwen35BackwardHandoff(trigger=trigger),
                )
            ],
            loss=loss,
        )


@pytest.mark.parametrize(
    "handoff",
    [
        Qwen35BackwardHandoff(triggers=(torch.randn(1, 5, dtype=torch.float64, requires_grad=True),)),
        Qwen35BackwardHandoff(placeholders=(torch.randn(1, 5, dtype=torch.float64, requires_grad=True),)),
    ],
)
def test_layer_plan_builder_rejects_non_flat_plural_handoff_tensors(handoff: Qwen35BackwardHandoff) -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()

    with pytest.raises(ValueError, match="flat packed boundary"):
        build_qwen35_layer_plan_backward_stages(
            [Qwen35LayerPlanEntry(name="bad-plural-handoff", kind="linear_attention", input=x, output=None, handoff=handoff)],
            loss=loss,
        )


def test_layer_plan_builder_rejects_non_requires_grad_tensors() -> None:
    x = torch.randn(2, 3, dtype=torch.float64)
    loss = x.square().sum().requires_grad_(True)

    with pytest.raises(ValueError, match="input must require grad"):
        build_qwen35_layer_plan_backward_stages(
            [Qwen35LayerPlanEntry(name="bad-input", input=x, output=None)],
            loss=loss,
        )


def test_layer_plan_builder_rejects_non_requires_grad_loss() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = torch.zeros((), dtype=torch.float64)

    with pytest.raises(ValueError, match=r"loss\[0\] must require grad"):
        build_qwen35_layer_plan_backward_stages(
            [Qwen35LayerPlanEntry(name="bad-loss", input=x, output=None)],
            loss=loss,
        )


def _fake_chain_handoff_for_rank(rank: int, world_size: int) -> Qwen35BackwardHandoff:
    trigger = torch.randn(8, dtype=torch.float64, requires_grad=True) if rank < world_size - 1 else None
    placeholder = torch.randn(8, dtype=torch.float64, requires_grad=True) if rank > 0 else None
    return Qwen35BackwardHandoff.from_previous_rank_chain(
        PreviousRankChainHandoff(
            received_state=torch.randn(8, dtype=torch.float64, requires_grad=True) if rank > 0 else None,
            receive_placeholder=placeholder,
            send_trigger=trigger,
        )
    )


@pytest.mark.parametrize(
    ("rank", "expected_roots", "expected_aux"),
    [(0, 1, 0), (1, 1, 1), (2, 1, 1), (3, 0, 1)],
)
def test_layer_plan_builder_maps_n_rank_chain_roles_by_rank(rank: int, expected_roots: int, expected_aux: int) -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()
    handoff = _fake_chain_handoff_for_rank(rank, world_size=4)

    stages = build_qwen35_layer_plan_backward_stages(
        [Qwen35LayerPlanEntry(name=f"rank{rank}-linear", kind="linear_attention", input=x, output=None, handoff=handoff)],
        loss=loss,
    )

    assert len(stages) == 1
    assert len(stages[0].zero_grad_roots) == expected_roots
    assert len(stages[0].auxiliary_inputs) == expected_aux
    if handoff.trigger is not None:
        assert stages[0].zero_grad_roots[0] is handoff.trigger
    if handoff.placeholder is not None:
        assert stages[0].auxiliary_inputs[0] is handoff.placeholder


def test_layer_plan_builder_maps_plural_handoff_tensors_in_stable_order() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()
    trigger0 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    trigger1 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    trigger2 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    placeholder0 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    placeholder1 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    placeholder2 = torch.randn(8, dtype=torch.float64, requires_grad=True)

    stages = build_qwen35_layer_plan_backward_stages(
        [
            Qwen35LayerPlanEntry(
                name="multi-handoff",
                kind="linear_attention",
                input=x,
                output=None,
                handoff=Qwen35BackwardHandoff(
                    trigger=trigger0,
                    triggers=(trigger1, trigger2),
                    placeholder=placeholder0,
                    placeholders=(placeholder1, placeholder2),
                ),
            )
        ],
        loss=loss,
    )

    assert stages[0].zero_grad_roots == (trigger0, trigger1, trigger2)
    assert stages[0].auxiliary_inputs == (placeholder0, placeholder1, placeholder2)


def test_layer_plan_builder_preserves_n_rank_chain_roles_in_reverse_lfl_order() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    h0 = torch.tanh(x * 1.5)
    h1 = h0 + 0.25
    loss = h1.square().sum()
    first_handoff = _fake_chain_handoff_for_rank(rank=1, world_size=4)
    second_handoff = _fake_chain_handoff_for_rank(rank=1, world_size=4)

    stages = build_qwen35_layer_plan_backward_stages(
        [
            Qwen35LayerPlanEntry(
                name="linear-prefix",
                kind="linear_attention",
                input=x,
                output=h0,
                handoff=first_handoff,
            ),
            Qwen35LayerPlanEntry(name="full-middle", kind="full_attention", input=h0, output=h1),
            Qwen35LayerPlanEntry(
                name="linear-tail",
                kind="linear_attention",
                input=h1,
                output=None,
                handoff=second_handoff,
            ),
        ],
        loss=loss,
    )

    assert [stage.name for stage in stages] == ["linear-tail", "full-middle", "linear-prefix"]
    assert stages[0].zero_grad_roots == (second_handoff.trigger,)
    assert stages[0].auxiliary_inputs == (second_handoff.placeholder,)
    assert stages[1].zero_grad_roots == ()
    assert stages[1].auxiliary_inputs == ()
    assert stages[2].zero_grad_roots == (first_handoff.trigger,)
    assert stages[2].auxiliary_inputs == (first_handoff.placeholder,)


def test_layer_plan_staged_backward_uses_all_plural_handoff_roles() -> None:
    h = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    placeholder0 = torch.randn(6, dtype=torch.float64, requires_grad=True)
    placeholder1 = torch.randn(6, dtype=torch.float64, requires_grad=True)
    trigger0 = h.reshape(-1) * 3.0
    trigger1 = h.reshape(-1) * -2.0
    loss = (
        h.square().sum()
        + 0.125 * (h.reshape(-1) * placeholder0).sum()
        - 0.375 * (h.reshape(-1) * placeholder1).sum()
    )

    input_grad = run_qwen35_layer_plan_staged_backward(
        [
            Qwen35LayerPlanEntry(
                name="middle-rank-plural-handoff",
                kind="linear_attention",
                input=h,
                output=None,
                handoff=Qwen35BackwardHandoff(triggers=(trigger0, trigger1), placeholders=(placeholder0, placeholder1)),
            )
        ],
        loss=loss,
    )

    assert input_grad is not None
    expected_grad = 2.0 * h.detach() + 0.125 * placeholder0.detach().reshape_as(h) - 0.375 * placeholder1.detach().reshape_as(h)
    torch.testing.assert_close(input_grad, expected_grad)
    assert placeholder0.grad is None
    assert placeholder1.grad is None



def test_layer_plan_builder_rejects_non_parameter_param_tensor() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()
    not_a_parameter = torch.randn(3, dtype=torch.float64, requires_grad=True)

    with pytest.raises(TypeError, match="torch.nn.Parameter"):
        build_qwen35_layer_plan_backward_stages(
            [Qwen35LayerPlanEntry(name="bad-param", input=x, output=None, params=(not_a_parameter,))],
            loss=loss,
        )


def test_layer_plan_builder_rejects_param_overlap_across_entries() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    h = x * 2.0
    loss = h.square().sum()
    shared = torch.nn.Parameter(torch.randn(3, dtype=torch.float64))
    plan = [
        Qwen35LayerPlanEntry(name="prefix", input=x, output=h, params=(shared,)),
        Qwen35LayerPlanEntry(name="tail", input=h, output=None, params=(shared,)),
    ]

    with pytest.raises(ValueError, match="multiple Qwen3.5 layer-plan entries"):
        build_qwen35_layer_plan_backward_stages(plan, loss=loss)
    with pytest.raises(ValueError, match="multiple Qwen3.5 layer-plan entries"):
        run_qwen35_layer_plan_staged_backward(plan, loss=loss)


def test_layer_plan_builder_deduplicates_repeated_param_within_entry() -> None:
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    loss = x.square().sum()
    param = torch.nn.Parameter(torch.randn(3, dtype=torch.float64))

    stages = build_qwen35_layer_plan_backward_stages(
        [Qwen35LayerPlanEntry(name="tail", input=x, output=None, params=(param, param))],
        loss=loss,
    )

    assert len(stages[0].params) == 1
    assert stages[0].params[0] is param

def test_layer_plan_staged_backward_uses_zero_grad_for_handoff_trigger() -> None:
    h = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    placeholder = torch.randn(6, dtype=torch.float64, requires_grad=True)
    trigger = h.reshape(-1) * 7.0
    loss = h.square().sum() + 0.125 * (h.reshape(-1) * placeholder).sum()

    input_grad = run_qwen35_layer_plan_staged_backward(
        [
            Qwen35LayerPlanEntry(
                name="loss-with-handoff",
                kind="linear_attention",
                input=h,
                output=None,
                handoff=Qwen35BackwardHandoff(trigger=trigger, placeholder=placeholder),
            )
        ],
        loss=loss,
    )

    assert input_grad is not None
    expected_grad = 2.0 * h.detach() + 0.125 * placeholder.detach().reshape_as(h)
    torch.testing.assert_close(input_grad, expected_grad)
    assert placeholder.grad is None


def test_layer_plan_staged_backward_rejects_unused_handoff_placeholder() -> None:
    h = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    placeholder = torch.randn(6, dtype=torch.float64, requires_grad=True)
    loss = h.square().sum()

    with pytest.raises(RuntimeError, match="auxiliary input 0 was unused"):
        run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name="unused-placeholder",
                    kind="linear_attention",
                    input=h,
                    output=None,
                    handoff=Qwen35BackwardHandoff(placeholder=placeholder),
                )
            ],
            loss=loss,
            allow_unused=True,
        )
