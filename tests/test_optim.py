"""Known-answer tests for `cleanjepa.optim` (Muon/LARS optimizers and LR/WD/EMA/weight schedules)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from cleanjepa import ViTEncoder
from cleanjepa.configs import OptimConfig
from cleanjepa.optim import (
    LARS,
    Muon,
    MuonWithAuxAdam,
    apply_lr_wd,
    build_lr_schedule,
    build_optimizer,
    constant_lr,
    cosine_lr,
    cosine_weight_decay,
    linear_ema_momentum,
    linear_warmup_weight,
    split_muon_params,
    wsd_lr,
    zeropower_via_newtonschulz5,
)


@pytest.mark.parametrize("shape", [(24, 24), (40, 16), (16, 40)])
def test_newtonschulz5_orthogonalizes_square_and_rectangular_matrices(shape: tuple[int, int]):
    torch.manual_seed(0)
    rows, cols = shape
    k = min(rows, cols)
    # Build an ill-conditioned matrix (condition number 100) with known SVD factors.
    u_ref, _ = torch.linalg.qr(torch.randn(rows, k))
    v_ref, _ = torch.linalg.qr(torch.randn(cols, k))
    s_in = torch.logspace(0.0, -2.0, k)
    grad = u_ref @ torch.diag(s_in) @ v_ref.T

    ortho = zeropower_via_newtonschulz5(grad, steps=5, compute_dtype=torch.float32)
    assert ortho.shape == shape and ortho.dtype == grad.dtype and torch.isfinite(ortho).all()

    # Exact singular vector preservation: U^T @ ortho @ V is diagonal (off-diagonals ~ 0).
    projected = u_ref.T @ ortho @ v_ref
    off_diag = projected - torch.diag(projected.diag())
    assert off_diag.abs().max().item() < 1e-4

    # Gram matrix U^T U (or U U^T) is much closer to I than the normalized input matrix.
    normed = grad / grad.norm()
    gram_in = normed @ normed.T if rows <= cols else normed.T @ normed
    gram = ortho @ ortho.T if rows <= cols else ortho.T @ ortho
    eye = torch.eye(k)
    err_in = (gram_in - eye).norm().item() / math.sqrt(k)
    err_out = (gram - eye).norm().item() / math.sqrt(k)
    assert err_out < 0.4 and err_out < err_in * 0.5

    sv = torch.linalg.svdvals(ortho)
    assert sv.min().item() > 0.6 and sv.max().item() < 1.25
    assert (sv.max() / sv.min()).item() < 2.0  # Down from condition number 100.

    # Strong alignment with the exact polar factor U V^T.
    polar = u_ref @ v_ref.T
    cos_sim = (ortho * polar).sum() / (ortho.norm() * polar.norm())
    assert cos_sim.item() > 0.98


def test_newtonschulz5_zero_matrix_and_validation():
    zeros = torch.zeros(8, 8)
    out = zeropower_via_newtonschulz5(zeros)
    assert torch.isfinite(out).all() and torch.equal(out, zeros)

    with pytest.raises(ValueError, match="2D"):
        zeropower_via_newtonschulz5(torch.randn(4))
    with pytest.raises(ValueError, match="steps"):
        zeropower_via_newtonschulz5(torch.randn(4, 4), steps=0)


def test_split_muon_params_and_build_optimizer_routing():
    assert MuonWithAuxAdam is Muon

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vit = ViTEncoder(
                img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4, use_cls_token=True
            )
            self.tok_embed = nn.Embedding(10, 32)
            self.head = nn.Linear(32, 5)
            self.frozen = nn.Linear(32, 32)
            for p in self.frozen.parameters():
                p.requires_grad_(False)

    model = _ToyModel()
    muon_p, adam_decay_p, adam_nodecay_p = split_muon_params(model)
    muon_ids = {id(p) for p in muon_p}
    decay_ids = {id(p) for p in adam_decay_p}
    nodecay_ids = {id(p) for p in adam_nodecay_p}

    # Disjoint partition covering every trainable parameter exactly once.
    assert not (muon_ids & decay_ids)
    assert not (muon_ids & nodecay_ids)
    assert not (decay_ids & nodecay_ids)
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert (muon_ids | decay_ids | nodecay_ids) == trainable_ids

    # Hidden 2D Transformer weights go to Muon.
    for blk in model.vit.blocks:
        assert id(blk.qkv.weight) in muon_ids
        assert id(blk.proj.weight) in muon_ids
        assert id(blk.mlp[0].weight) in muon_ids
        assert id(blk.mlp[3].weight) in muon_ids
        assert id(blk.norm1.weight) in nodecay_ids
        assert id(blk.qkv.bias) in nodecay_ids

    # Conv patch_embed, nn.Embedding, and classifier head stay on auxiliary AdamW (decayed).
    assert id(model.vit.patch_embed.weight) in decay_ids
    assert id(model.tok_embed.weight) in decay_ids
    assert id(model.head.weight) in decay_ids

    # 1D biases, norms, cls_token, and pos_embed receive zero weight decay.
    assert id(model.vit.patch_embed.bias) in nodecay_ids
    assert id(model.vit.cls_token) in nodecay_ids
    assert id(model.vit.pos_embed) in nodecay_ids
    assert id(model.head.bias) in nodecay_ids

    # Frozen weights are excluded.
    for p in model.frozen.parameters():
        assert id(p) not in trainable_ids

    # build_optimizer works for both muon and adamw with OptimConfig and mappings.
    opt_muon = build_optimizer(
        [model.vit, model.head],
        OptimConfig(optimizer="muon", lr=2e-3, weight_decay=0.05),
        aux_lr=5e-4,
    )
    assert isinstance(opt_muon, Muon)
    muon_groups = [g for g in opt_muon.param_groups if g["use_muon"]]
    aux_groups = [g for g in opt_muon.param_groups if not g["use_muon"]]
    assert len(muon_groups) == 1 and len(aux_groups) == 2
    assert muon_groups[0]["lr"] == pytest.approx(2e-3)
    assert aux_groups[0]["lr"] == pytest.approx(5e-4)
    assert aux_groups[0]["lr_scale"] == pytest.approx(0.25)

    # apply_lr_wd preserves lr_scale and keeps non-decayed groups at weight_decay=0.0.
    apply_lr_wd(opt_muon, lr=1e-3, weight_decay=0.1)
    assert muon_groups[0]["lr"] == pytest.approx(1e-3)
    assert muon_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert aux_groups[0]["lr"] == pytest.approx(2.5e-4)
    assert aux_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert aux_groups[1]["lr"] == pytest.approx(2.5e-4)
    assert aux_groups[1]["weight_decay"] == 0.0

    opt_adamw = build_optimizer(model, {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.04})
    assert isinstance(opt_adamw, torch.optim.AdamW)
    assert len(opt_adamw.param_groups) == 2

    with pytest.raises(ValueError, match="Unknown optimizer"):
        build_optimizer(model, OptimConfig(optimizer="sgd"))


def test_muon_reduces_quadratic_and_mlp_loss_and_matches_adjust_lr_scales():
    # 1. Exact closed-form check on adjust_lr scaling on a single step with zero weight decay.
    torch.manual_seed(0)
    g = torch.randn(16, 4)
    deltas = {}
    for mode in ("match_rms", "spectral", "none"):
        w = nn.Parameter(torch.zeros(16, 4))
        opt = Muon([w], lr=0.1, momentum=0.0, nesterov=False, weight_decay=0.0, adjust_lr=mode)
        w.grad = g.clone()
        opt.step()
        deltas[mode] = w.detach().clone()
    assert torch.allclose(deltas["match_rms"], deltas["none"] * (0.2 * math.sqrt(16)), atol=1e-6)
    assert torch.allclose(deltas["spectral"], deltas["none"] * math.sqrt(16 / 4), atol=1e-6)

    # 2. Quadratic convergence on a 2D weight matrix + 1D bias with WSD cooldown.
    torch.manual_seed(0)
    w_star = torch.randn(16, 12)
    b_star = torch.randn(12)
    w_param = nn.Parameter(torch.zeros_like(w_star))
    b_param = nn.Parameter(torch.zeros_like(b_star))
    opt_q = Muon([w_param, b_param], lr=0.1, momentum=0.85, weight_decay=0.0)
    q_init = 0.5 * ((w_param - w_star).pow(2).mean() + (b_param - b_star).pow(2).mean()).item()
    for step in range(80):
        apply_lr_wd(
            opt_q,
            wsd_lr(step, base_lr=0.1, warmup_steps=5, stable_steps=35, decay_steps=40, min_lr=1e-4),
        )
        opt_q.zero_grad(set_to_none=True)
        q_loss = 0.5 * ((w_param - w_star).pow(2).mean() + (b_param - b_star).pow(2).mean())
        q_loss.backward()
        opt_q.step()
    assert math.isfinite(q_loss.item()) and q_loss.item() < q_init * 0.02

    # 3. Non-linear MLP convergence with mixed 2D Muon and 1D Aux AdamW parameters.
    torch.manual_seed(1)
    x = torch.randn(64, 16)
    target = torch.tanh(x @ torch.randn(16, 8) + 0.2)
    net = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 8))
    opt = build_optimizer(net, OptimConfig(optimizer="muon", lr=3e-2, weight_decay=0.01))

    initial_loss = nn.functional.mse_loss(net(x), target).item()
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(net(x), target)
        loss.backward()
        opt.step()
    final_loss = loss.item()
    assert math.isfinite(final_loss) and final_loss < initial_loss * 0.05


def test_wsd_cosine_wd_ema_schedules_known_answers():
    # WSD exact boundary values: warmup=10 (0..9), stable=30 (10..39), decay=20 (40..59).
    kw = dict(base_lr=1e-3, min_lr=1e-5, warmup_steps=10, stable_steps=30, decay_steps=20)
    assert wsd_lr(0, **kw) == pytest.approx(1e-4)
    assert wsd_lr(4, **kw) == pytest.approx(5e-4)
    assert wsd_lr(9, **kw) == pytest.approx(1e-3)
    assert wsd_lr(10, **kw) == pytest.approx(1e-3)
    assert wsd_lr(25, **kw) == pytest.approx(1e-3)
    assert wsd_lr(39, **kw) == pytest.approx(1e-3)
    assert 1e-5 < wsd_lr(40, **kw) < 1e-3
    # Midpoint of 20-step decay: step=49 -> progress = (49 - 40 + 1) / 20 = 0.5.
    assert wsd_lr(49, **kw, decay_type="cosine") == pytest.approx(0.5 * (1e-3 + 1e-5))
    assert wsd_lr(49, **kw, decay_type="linear") == pytest.approx(0.5 * (1e-3 + 1e-5))
    assert wsd_lr(49, **kw, decay_type="sqrt") == pytest.approx(
        1e-5 + (1e-3 - 1e-5) * (1.0 - math.sqrt(0.5))
    )
    # Decay end and post-end clamping.
    for d_type in ("cosine", "linear", "sqrt"):
        assert wsd_lr(59, **kw, decay_type=d_type) == pytest.approx(1e-5)
        assert wsd_lr(60, **kw, decay_type=d_type) == pytest.approx(1e-5)

    # Warmup start offset.
    assert wsd_lr(0, **kw, warmup_start_lr=2e-4) == pytest.approx(2e-4 + 8e-4 * 0.1)

    # Stage-1 plateau (decay_steps=0) followed by stage-2 cooldown resume at step=40.
    stage1 = build_lr_schedule(
        OptimConfig(schedule="wsd", lr=1e-3, min_lr=1e-5),
        total_steps=40,
        warmup_steps=10,
        decay_steps=0,
    )
    stage2 = build_lr_schedule(
        OptimConfig(schedule="wsd", lr=1e-3, min_lr=1e-5),
        total_steps=60,
        warmup_steps=10,
        stable_steps=30,
        decay_steps=20,
    )
    for s in range(40):
        assert stage1(s) == pytest.approx(stage2(s))
    assert stage1(39) == pytest.approx(1e-3)
    assert stage2(40) < 1e-3 and stage2(59) == pytest.approx(1e-5)

    # Default build_lr_schedule(wsd) allocates 20% cooldown from total_steps.
    wsd_auto = build_lr_schedule(
        OptimConfig(schedule="wsd", lr=1e-3, min_lr=0.0, warmup_epochs=1),
        total_steps=100,
        steps_per_epoch=10,
    )
    assert wsd_auto(9) == pytest.approx(1e-3)
    assert wsd_auto(79) == pytest.approx(1e-3)  # 10 warmup + 70 stable = 80
    assert wsd_auto(80) < 1e-3
    assert wsd_auto(99) == pytest.approx(0.0)

    # Cosine, constant, weight decay, and EMA momentum known answers.
    assert cosine_lr(0, 100, 1e-3, min_lr=1e-5, warmup_steps=10) == pytest.approx(1e-4)
    assert cosine_lr(10, 100, 1e-3, min_lr=1e-5, warmup_steps=10) == pytest.approx(1e-3)
    assert cosine_lr(55, 100, 1e-3, min_lr=1e-5, warmup_steps=10) == pytest.approx(
        0.5 * (1e-3 + 1e-5)
    )
    assert cosine_lr(100, 100, 1e-3, min_lr=1e-5, warmup_steps=10) == pytest.approx(1e-5)

    assert constant_lr(0, 1e-3, warmup_steps=4) == pytest.approx(2.5e-4)
    assert constant_lr(50, 1e-3, warmup_steps=4) == pytest.approx(1e-3)

    assert cosine_weight_decay(0, 100, 0.04, 0.4) == pytest.approx(
        0.4 + 0.5 * (0.04 - 0.4) * (1.0 + math.cos(math.pi * 0.01))
    )
    assert cosine_weight_decay(99, 100, 0.04, 0.4) == pytest.approx(0.4)
    assert cosine_weight_decay(5, 10, 0.05, 0.05) == 0.05

    assert linear_ema_momentum(0, 100, 0.996, 1.0) == pytest.approx(0.996)
    assert linear_ema_momentum(50, 100, 0.996, 1.0) == pytest.approx(0.998)
    assert linear_ema_momentum(100, 100, 0.996, 1.0) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Unknown schedule"):
        build_lr_schedule(OptimConfig(schedule="onecycle"), total_steps=10)


@pytest.mark.parametrize("optimizer", ["muon", "lars"])
def test_muon_lars_wsd_exact_state_dict_resume(optimizer: str):
    def make_model_and_opt():
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(12, 24), nn.LayerNorm(24), nn.GELU(), nn.Linear(24, 6))
        cfg = OptimConfig(
            optimizer=optimizer,
            lr=3e-3,
            min_lr=1e-5,
            weight_decay=0.04,
            weight_decay_end=0.2,
            schedule="wsd",
        )
        opt = build_optimizer(model, cfg)
        sched = build_lr_schedule(
            cfg, total_steps=12, warmup_steps=3, stable_steps=5, decay_steps=4
        )
        return model, opt, sched, cfg

    gen = torch.Generator().manual_seed(99)
    batches = [
        (torch.randn(8, 12, generator=gen), torch.randn(8, 6, generator=gen))
        for _ in range(12)
    ]

    # Continuous 12-step run.
    m_full, opt_full, sched_full, cfg = make_model_and_opt()
    losses_full: list[float] = []
    for step, (bx, by) in enumerate(batches):
        apply_lr_wd(
            opt_full,
            sched_full(step),
            cosine_weight_decay(step, 12, cfg.weight_decay, cfg.weight_decay_end),
        )
        opt_full.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(m_full(bx), by)
        loss.backward()
        opt_full.step()
        losses_full.append(loss.item())

    # Split run: 6 steps (end of warmup + part of stable), checkpoint, then resume into cooldown.
    m_part, opt_part, sched_part, _ = make_model_and_opt()
    losses_part: list[float] = []
    for step in range(6):
        bx, by = batches[step]
        apply_lr_wd(
            opt_part,
            sched_part(step),
            cosine_weight_decay(step, 12, cfg.weight_decay, cfg.weight_decay_end),
        )
        opt_part.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(m_part(bx), by)
        loss.backward()
        opt_part.step()
        losses_part.append(loss.item())

    saved_model = {k: v.clone() for k, v in m_part.state_dict().items()}
    saved_opt = opt_part.state_dict()

    # Load into a freshly initialized model and optimizer with different initial weights.
    torch.manual_seed(1234)
    m_resumed = nn.Sequential(nn.Linear(12, 24), nn.LayerNorm(24), nn.GELU(), nn.Linear(24, 6))
    opt_resumed = build_optimizer(m_resumed, cfg)
    m_resumed.load_state_dict(saved_model)
    opt_resumed.load_state_dict(saved_opt)

    for step in range(6, 12):
        bx, by = batches[step]
        apply_lr_wd(
            opt_resumed,
            sched_part(step),
            cosine_weight_decay(step, 12, cfg.weight_decay, cfg.weight_decay_end),
        )
        opt_resumed.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(m_resumed(bx), by)
        loss.backward()
        opt_resumed.step()
        losses_part.append(loss.item())

    assert losses_part == pytest.approx(losses_full, rel=1e-7, abs=1e-7)
    for p_full, p_res in zip(m_full.parameters(), m_resumed.parameters(), strict=True):
        assert torch.allclose(p_full, p_res, rtol=1e-7, atol=1e-7)


def test_lars_trust_ratio_known_answer_and_1d_exclusion():
    w = nn.Parameter(torch.tensor([[3.0, 4.0]]))  # ||w|| = 5
    b = nn.Parameter(torch.tensor([2.0]))
    opt = LARS([w, b], lr=0.5, momentum=0.9, weight_decay=0.1, eta=0.01)
    adapted, excluded = opt.param_groups
    assert adapted["params"] == [w] and adapted["lars_adaptation"] and adapted["decay"]
    assert excluded["params"] == [b] and not excluded["lars_adaptation"]
    assert not excluded["decay"] and excluded["weight_decay"] == 0.0

    g = torch.tensor([[0.6, 0.8]])  # ||g|| = 1
    gb = torch.tensor([0.5])

    # Step 1: trust = 0.01 * 5 / (1 + 0.1 * 5) = 1/30; update = (g + 0.1 w) / 30 = [0.03, 0.04].
    w.grad, b.grad = g.clone(), gb.clone()
    opt.step()
    assert torch.allclose(w, torch.tensor([[2.985, 3.98]]), atol=1e-7, rtol=0.0)
    # 1D bias: plain momentum SGD, no weight decay or trust ratio: 2.0 - 0.5 * 0.5.
    assert b.item() == pytest.approx(1.75, abs=1e-7)

    # Step 2: buf = 0.9 * buf + trust_2 * (g + 0.1 w_1), with trust_2 from the updated weights.
    w1 = [2.985, 3.98]
    w1_norm = math.hypot(*w1)
    trust2 = 0.01 * w1_norm / (1.0 + 0.1 * w1_norm)
    buf = [0.9 * 0.03 + trust2 * (0.6 + 0.1 * w1[0]), 0.9 * 0.04 + trust2 * (0.8 + 0.1 * w1[1])]
    expected = torch.tensor([[w1[0] - 0.5 * buf[0], w1[1] - 0.5 * buf[1]]])
    w.grad, b.grad = g.clone(), gb.clone()
    opt.step()
    assert torch.allclose(w, expected, atol=1e-6, rtol=0.0)
    assert b.item() == pytest.approx(1.75 - 0.5 * (0.9 * 0.5 + 0.5), abs=1e-7)

    # Zero weights or zero gradient + zero weight decay fall back to trust ratio 1.
    z = nn.Parameter(torch.zeros(2, 2))
    opt_z = LARS([z], lr=0.1, momentum=0.0, weight_decay=0.0, eta=0.01)
    z.grad = torch.ones(2, 2)
    opt_z.step()
    assert torch.allclose(z, torch.full((2, 2), -0.1))
    z.grad = torch.zeros(2, 2)
    opt_z.step()
    assert torch.isfinite(z).all() and torch.allclose(z, torch.full((2, 2), -0.1))

    with pytest.raises(ValueError, match="eta"):
        LARS([w], eta=0.0)


def test_build_optimizer_lars_groups_and_apply_lr_wd():
    model = ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4)
    opt = build_optimizer(
        [model], {"optimizer": "lars", "lr": 0.2, "weight_decay": 1e-6, "eta": 0.02}
    )
    assert isinstance(opt, LARS)
    adapted, excluded = opt.param_groups
    adapted_ids = {id(p) for p in adapted["params"]}
    excluded_ids = {id(p) for p in excluded["params"]}
    blk = model.blocks[0]
    assert id(blk.qkv.weight) in adapted_ids and id(blk.mlp[0].weight) in adapted_ids
    for p in (blk.norm1.weight, blk.norm1.bias, blk.qkv.bias, blk.proj.bias):
        assert id(p) in excluded_ids
    assert all(p.ndim > 1 for p in adapted["params"])
    assert all(p.ndim <= 1 for p in excluded["params"])
    assert adapted_ids | excluded_ids == {id(p) for p in model.parameters()}
    assert adapted["eta"] == pytest.approx(0.02) and adapted["momentum"] == pytest.approx(0.9)

    apply_lr_wd(opt, lr=0.1, weight_decay=1e-5)
    assert adapted["lr"] == pytest.approx(0.1) and excluded["lr"] == pytest.approx(0.1)
    assert adapted["weight_decay"] == pytest.approx(1e-5)
    assert excluded["weight_decay"] == 0.0

    opt_cfg = build_optimizer(model, OptimConfig(optimizer="lars", lr=0.3, weight_decay=0.0))
    assert isinstance(opt_cfg, LARS) and opt_cfg.param_groups[0]["eta"] == pytest.approx(1e-3)


def test_linear_warmup_weight_known_answers():
    assert linear_warmup_weight(0, 10, 25.0) == 0.0
    assert linear_warmup_weight(5, 10, 25.0) == pytest.approx(12.5)
    assert linear_warmup_weight(9, 10, 25.0) == pytest.approx(22.5)
    assert linear_warmup_weight(10, 10, 25.0) == 25.0
    assert linear_warmup_weight(1000, 10, 25.0) == 25.0
    assert linear_warmup_weight(0, 4, 1.0, start_weight=0.2) == pytest.approx(0.2)
    assert linear_warmup_weight(2, 4, 1.0, start_weight=0.2) == pytest.approx(0.6)
    assert linear_warmup_weight(0, 0, 0.05) == 0.05
    with pytest.raises(ValueError, match="step"):
        linear_warmup_weight(-1, 10, 1.0)
    with pytest.raises(ValueError, match="warmup_steps"):
        linear_warmup_weight(0, -1, 1.0)
