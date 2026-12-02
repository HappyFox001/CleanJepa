"""CEM, MPPI, and gradient planners."""

import pytest
import torch
from helpers import TINY_MODEL, _AdditiveModel, _planners, _tiny_encoder

from cleanjepa import CEMSolver, GradientPlanner, JEPAWorldModel, MPPISolver


def test_planner_output_shapes():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    ).eval()
    cem = CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=2)
    init_px = torch.randn(2, 2, 3, 28, 28)
    goal_px = torch.randn(2, 1, 3, 28, 28)

    # Verify rollout length: H=2 history frames + (H-1)+K = 4 actions -> H+K = 5 frames
    init_emb = model.encode_pixels(init_px)
    roll = model.rollout(init_emb, torch.randn(2, 4, 2))
    assert roll.shape == (2, 5, 32)

    assert cem.plan(init_px, goal_px, action_dim=2).shape == (2, 3, 2)
    # Also verify single-frame history (H=1, n_past=0) across all three planners
    assert cem.plan(init_px[:, :1], goal_px, action_dim=2).shape == (2, 3, 2)

    mppi = MPPISolver(model, horizon=3, num_samples=16, n_steps=2, action_clip=1.0)
    plan_mppi = mppi.plan(init_px, goal_px, action_dim=2)
    assert plan_mppi.shape == (2, 3, 2)
    assert plan_mppi.abs().max() <= 1.0 + 1e-5

    grad = GradientPlanner(model, horizon=3, n_steps=3, num_restarts=4, action_clip=1.0)
    plan_grad = grad.plan(init_px, goal_px, action_dim=2)
    assert plan_grad.shape == (2, 3, 2)
    assert plan_grad.abs().max() <= 1.0 + 1e-5


@pytest.mark.parametrize("context", [torch.enable_grad, torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("representation", ["cls", "patches"])
def test_planners_leave_model_unchanged(context, representation):
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).train()
    model.projector.eval()  # A mixed train/eval state must be restored exactly.
    modes = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for planner in _planners(model):
        with context():
            history, goal, past = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28), torch.randn(2, 1, 2)
            plan = planner.plan(history, goal, action_dim=2, past_actions=past)
        assert plan.shape == (2, 2, 2) and torch.isfinite(plan).all()
        assert [m.training for m in model.modules()] == modes
        assert all(p.requires_grad for p in model.parameters())
        assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())


def test_planners_reject_invalid_inputs():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=3, **TINY_MODEL)
    history, goal = torch.randn(1, 3, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)
    for planner in _planners(model):
        for wrong_len in (1, 3):
            with pytest.raises(ValueError, match="past_actions"):
                planner.plan(history, goal, action_dim=2, past_actions=torch.zeros(1, wrong_len, 2))
    for topk in (0, 9):
        with pytest.raises(ValueError, match="topk"):
            CEMSolver(model, num_samples=8, topk=topk)


@pytest.mark.parametrize(("clip", "target", "lr"), [(1.0, 0.9, 0.1), (0.05, 0.025, 0.01), (0.01, 0.005, 0.002)])
def test_gradient_planner_reaches_optimum_inside_bounds(clip, target, lr):
    torch.manual_seed(0)
    planner = GradientPlanner(_AdditiveModel(), horizon=1, n_steps=400, lr=lr, action_clip=clip)
    start, goal = torch.zeros(4, 1, 1, 1, 2), torch.full((4, 1, 1, 1, 2), target)
    plan = planner.plan(start, goal, action_dim=2)
    assert torch.allclose(plan, torch.full_like(plan, target), atol=0.1 * clip)


def _legacy_rollout(model, init_emb, action_seq):
    """The loop that JEPAWorldModel.rollout and GradientPlanner._diff_rollout each used to copy."""
    H, total_steps = init_emb.size(1), action_seq.size(1)
    emb = init_emb
    act_emb = model.encode_actions(action_seq)
    for step in range(H, total_steps + 1):
        ctx_emb = emb[:, -model.history_size :]
        ctx_act = act_emb[:, max(0, step - model.history_size) : step]
        emb = torch.cat([emb, model.predict(ctx_emb, ctx_act)[:, -1:]], dim=1)
    return emb


@pytest.mark.parametrize(("representation", "history_size", "n_init"), [("cls", 3, 1), ("cls", 2, 2), ("patches", 2, 1)])
def test_rollout_matches_legacy_loop_with_and_without_grad(representation, history_size, n_init):
    from cleanjepa.models.jepa import autoregressive_rollout

    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=history_size, representation=representation,
        **TINY_MODEL,
    ).eval()  # fmt: skip
    # AdaLN-zero starts with every action gate at 0, so predictions would ignore the actions and the
    # gradient check below would compare zeros. Random modulation weights make actions matter.
    for module in model.predictor.modules():
        if hasattr(module, "ada"):
            torch.nn.init.normal_(module.ada[-1].weight, std=0.2)
    init_emb = model.encode_pixels(torch.randn(2, n_init, 3, 28, 28)).detach()
    # K = 4 future steps, so the context window fills up and then slides.
    actions = torch.randn(2, n_init - 1 + 4, 2, requires_grad=True)

    expected = _legacy_rollout(model, init_emb, actions)
    assert expected.shape[1] == n_init + 4
    no_grad = model.rollout(init_emb, actions)
    assert torch.equal(no_grad, expected) and not no_grad.requires_grad

    # The differentiable version (used by GradientPlanner) gives the same values and gradients.
    got = autoregressive_rollout(model, init_emb, actions)
    assert torch.equal(got, expected)
    (grad_got,) = torch.autograd.grad(got[:, -1].square().sum(), actions)
    (grad_expected,) = torch.autograd.grad(expected[:, -1].square().sum(), actions)
    assert torch.equal(grad_got, grad_expected) and grad_got.abs().sum() > 0


def test_mppi_control_cost_is_optional():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, **TINY_MODEL).eval()
    history, goal = torch.randn(1, 2, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)

    def plan(**kwargs):
        torch.manual_seed(0)
        return MPPISolver(model, horizon=2, num_samples=16, n_steps=3, **kwargs).plan(history, goal, action_dim=2)

    assert torch.equal(plan(), plan(control_cost=0.0))
    assert not torch.equal(plan(), plan(control_cost=50.0))



@pytest.mark.parametrize("representation", ["cls", "patches"])
def test_chunked_rollouts_give_the_same_plan(representation):
    # Candidates are independent in eval mode, so evaluating them in chunks (here 7 rows, which does
    # not divide B * S = 32) only bounds memory: the costs, and therefore the plan, are unchanged.
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).eval()
    init_px, goal_px = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)
    for make in (
        lambda chunk: CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=3, max_batch=chunk),
        lambda chunk: MPPISolver(model, horizon=3, num_samples=16, n_steps=3, max_batch=chunk),
    ):
        plans = []
        for chunk in (None, 7):
            torch.manual_seed(0)
            plans.append(make(chunk).plan(init_px, goal_px, action_dim=2))
        torch.testing.assert_close(plans[1], plans[0], rtol=1e-5, atol=1e-6)
