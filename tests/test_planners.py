"""CEM, MPPI, and gradient planners."""

import pytest
import torch
from helpers import TINY_MODEL, _AdditiveModel, _planners, _tiny_encoder

from cleanjepa import CEMSolver, GradientPlanner, JEPAWorldModel, MPPISolver
from cleanjepa.planners._common import prepare_context, rollout_costs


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
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).eval()
    # AdaLN-zero starts with every action gate at 0, so every candidate would get the same cost and
    # CEM's elites would be picked by float rounding, which differs across PyTorch builds.
    for module in model.predictor.modules():
        if hasattr(module, "ada"):
            torch.nn.init.normal_(module.ada[-1].weight, std=0.2)
    init_px, goal_px = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)

    with torch.no_grad():
        init_emb, past, goal_emb = prepare_context(model, init_px, goal_px, 2, None, 1)
        candidates = torch.randn(2, 16, 3, 2)
        costs = rollout_costs(model, init_emb, past, candidates, goal_emb)  # (B, S)
        chunked = rollout_costs(model, init_emb, past, candidates, goal_emb, max_batch=7)
    torch.testing.assert_close(chunked, costs, rtol=1e-5, atol=1e-6)
    # The candidates' costs differ by far more than rounding (~1e-7 here), so the elites are well defined.
    assert costs.sort(dim=1).values.diff(dim=1).min() > 1e-5

    for make in (
        lambda chunk: CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=3, max_batch=chunk),
        lambda chunk: MPPISolver(model, horizon=3, num_samples=16, n_steps=3, max_batch=chunk),
    ):
        plans = []
        for chunk in (None, 7):
            torch.manual_seed(0)
            plans.append(make(chunk).plan(init_px, goal_px, action_dim=2))
        torch.testing.assert_close(plans[1], plans[0], rtol=1e-5, atol=1e-6)


def test_cem_warm_start_uses_the_shifted_tail_and_pads_the_last_step():
    model = _AdditiveModel()
    history = torch.zeros(1, 1, 1, 1, 2)
    goal = torch.zeros(1, 1, 1, 1, 2)
    planner = CEMSolver(model, horizon=3, num_samples=8, topk=2, n_steps=0)
    init_mean = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]])  # Two carried steps, one new step.

    plan = planner.plan(history, goal, action_dim=2, init_mean=init_mean)
    torch.testing.assert_close(plan, torch.tensor([[[0.1, 0.2], [0.3, 0.4], [0.0, 0.0]]]), rtol=0, atol=0)
    # Without the option the fixed zero mean is unchanged.
    torch.testing.assert_close(planner.plan(history, goal, action_dim=2), torch.zeros(1, 3, 2), rtol=0, atol=0)
    # A full-horizon mean is used as-is.
    full = torch.ones(1, 3, 2)
    torch.testing.assert_close(planner.plan(history, goal, action_dim=2, init_mean=full), full, rtol=0, atol=0)
    for bad in (torch.zeros(1, 4, 2), torch.zeros(2, 2, 2)):
        with pytest.raises(ValueError, match="init_mean"):
            planner.plan(history, goal, action_dim=2, init_mean=bad)


class _AdditiveLeWAM(torch.nn.Module):
    """LeWAM stand-in with exact dynamics z' = z + a (frameskip 1, A = z_dim = 2) and a policy that
    returns its flow noise, so the proposals are the generator's draws."""

    frameskip, action_raw_dim, z_dim, num_actions_pred, num_states_pred = 1, 2, 2, 3, 1
    goal_type, goal_cond, state_head = "sampled", True, "mse"

    def __init__(self):
        super().__init__()
        self.policy_inputs = []

    def encode_pixels(self, pixels):
        return pixels.flatten(2)  # (B, T, 1, 1, 2) -> (B, T, 2)

    def sample_action_noise(self, batch_size, device, generator=None):
        return torch.randn(batch_size, self.num_actions_pred, 2, generator=generator)

    def sample_state_noise(self, batch_size, device, generator=None):
        return torch.randn(batch_size, 1, 2, generator=generator)

    def predict_actions(self, history, pad, z_goal=None, h_norm=None, action_noise=None, generator=None):
        self.policy_inputs.append((pad.clone(), h_norm.clone()))
        return action_noise

    def predict_states(self, history, pad, actions, state_noise=None, generator=None):
        return history[:, -1:] + actions[:, :1]


def _pixels(points):
    """(B, T, 2) latents -> (B, T, 1, 1, 2) 'frames' the stand-in encodes back to them."""
    return points[:, :, None, None, :]


def test_lewam_planner_best_of_k_picks_the_cheapest_policy_sample():
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    start, goal = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[0.4, -0.3]]])
    planner = LeWAMPlanner(model, horizon=1, num_proposals=6, grad_steps=0, generator=torch.Generator().manual_seed(0))
    plan = planner.plan(_pixels(start), _pixels(goal))
    proposals = torch.randn(6, 3, 2, generator=torch.Generator().manual_seed(0))[:, 0]  # first action of each sample
    best = ((proposals - goal[0, 0]).pow(2).mean(-1)).argmin()
    assert plan.shape == (1, 1, 2) and torch.equal(plan[0, 0], proposals[best])


def test_lewam_planner_gradient_steps_reach_the_exact_action():
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    start, goal = torch.tensor([[[0.1, 0.2]], [[0.0, 0.0]]]), torch.tensor([[[0.6, -0.3]], [[-0.2, 0.25]]])
    planner = LeWAMPlanner(model, horizon=1, num_proposals=4, grad_steps=300, lr=0.02, grad_clip=0.0,
                           generator=torch.Generator().manual_seed(1))  # fmt: skip
    plan = planner.plan(_pixels(start), _pixels(goal))
    assert torch.allclose(plan[:, 0], (goal - start)[:, 0], atol=5e-3)  # z + a = goal


def test_lewam_planner_scores_the_goal_step_and_conditions_on_the_horizon_left():
    """steps_to_goal=2 of horizon 4 imagines 2 steps and scores the second; the policy sees horizons 2 and 1."""
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    planner = LeWAMPlanner(model, horizon=4, num_proposals=3, grad_steps=0, h_max=4, generator=torch.Generator().manual_seed(2))
    pad = torch.tensor([[True, False]])
    plan = planner.plan(_pixels(torch.zeros(1, 2, 2)), _pixels(torch.ones(1, 1, 2)), history_pad=pad,
                        steps_to_goal=torch.tensor([2.0]))  # fmt: skip
    assert plan.shape == (1, 2, 2)
    (pad0, h0), (pad1, h1) = model.policy_inputs
    assert pad0.tolist() == [[True, False]] * 3 and pad1.tolist() == [[False, False]] * 3  # imagined frames are real
    assert torch.allclose(h0, torch.full((3,), 2 / 4)) and torch.allclose(h1, torch.full((3,), 1 / 4))
    # All four steps' noise was drawn up front: 4 x (action noise), then nothing else for an MSE state head.
    gen = torch.Generator().manual_seed(2)
    draws = [torch.randn(3, 3, 2, generator=gen) for _ in range(4)]
    cost = (draws[0][:, 0] + draws[1][:, 0] - 1).pow(2).mean(-1)
    assert torch.equal(plan[0], torch.stack([draws[0][cost.argmin(), 0], draws[1][cost.argmin(), 0]]))


def test_lewam_planner_refuses_terminal_goals_and_models_without_dynamics():
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    model.goal_type = "terminal"
    with pytest.raises(ValueError, match="terminal"):
        LeWAMPlanner(model)
    model.goal_type, model.num_states_pred = "sampled", 0
    with pytest.raises(ValueError, match="dynamics"):
        LeWAMPlanner(model)


class _AdditiveIntactModel(torch.nn.Module):
    """World model stand-in with exact dynamics z' = z + a (A = D = 2), whose actor's mean action is
    its intent. It records the previous action the actor sees at each call."""

    history_size, representation = 3, "cls"

    def __init__(self):
        super().__init__()
        self.prev_seen = []
        self.intent_actor = self._actor

    def _actor(self, z, intent, prev_emb):
        self.prev_seen.append(prev_emb.clone())
        return intent, torch.zeros_like(intent)

    def encode_pixels(self, pixels):
        return pixels.flatten(2)  # (B, T, 1, 1, 2) -> (B, T, 2)

    def encode_actions(self, actions):
        return actions

    def predict(self, emb, act_emb):
        return emb + act_emb  # The next latent after every context frame.


@pytest.mark.parametrize(
    "mode,expected",
    [
        # Goal displacement: the first action reaches the goal, after which the intent is zero.
        ("goal_displacement", [[0.6, -0.3], [0.0, 0.0], [0.0, 0.0]]),
        # Waypoint: one third of the remaining displacement, then half of what is left, then the rest.
        ("waypoint", [[0.2, -0.1], [0.2, -0.1], [0.2, -0.1]]),
    ],
)
def test_direct_planner_follows_the_goal_intent_without_search(mode, expected):
    from cleanjepa import DirectPlanner, build_planner

    model = _AdditiveIntactModel()
    start, goal = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[0.6, -0.3]]])
    history = torch.cat([start, start], dim=1)  # (1, 2, 2): two history frames.
    past = torch.tensor([[[0.5, 0.5]]])  # (1, H - 1, A): the action that led to the newest frame.
    planner = build_planner("direct", model, horizon=3, num_samples=0, n_steps=0, intent_mode=mode)
    assert isinstance(planner, DirectPlanner)
    plan = planner.plan(_pixels(history), _pixels(goal), action_dim=2, past_actions=past)
    torch.testing.assert_close(plan, torch.tensor([expected]))
    # The actor sees the last past action first, then each action it planned.
    torch.testing.assert_close(torch.cat(model.prev_seen), torch.tensor([[0.5, 0.5], *expected[:2]]))


def test_direct_planner_needs_an_actor_and_a_valid_mode():
    from cleanjepa import DirectPlanner

    model = _AdditiveIntactModel()
    with pytest.raises(ValueError, match="intent mode"):
        DirectPlanner(model, horizon=2, intent_mode="search")
    model.intent_actor = None
    with pytest.raises(ValueError, match="INTACT actor"):
        DirectPlanner(model, horizon=2)
