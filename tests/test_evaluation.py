"""Latent diagnostics, rollout error, result files, and post-hoc disentanglement (DSReg, SplitJEPA)."""

import math
import sys

import pytest
import torch
from helpers import (
    TINY_MODEL,
    _load_recipe,
    _tiny_encoder,
)

from cleanjepa import (
    JEPAWorldModel,
    block_recovery,
    effective_rank,
    fit_block_rotation,
    fit_rotation,
    l1_criterion,
    latent_diagnostics,
    latent_mcc,
    linear_r2,
    local_jacobians,
    rollout_mse,
    whiten,
)
from cleanjepa.disentangle import _max_assignment, random_rotation


def test_latent_diagnostics_and_rollout_mse():
    # Rank-1 collapsed representation should have effective_rank ~ 1.0
    base = torch.randn(32, 1)
    collapsed = base @ torch.ones(1, 16)
    assert torch.isclose(effective_rank(collapsed), torch.tensor(1.0), atol=1e-3)

    # Full-rank centered orthogonal representation should have effective_rank == D
    ortho = torch.cat([torch.eye(16), -torch.eye(16)], dim=0)
    assert torch.isclose(effective_rank(ortho), torch.tensor(16.0), atol=1e-2)

    diag_2d = latent_diagnostics(torch.randn(32, 16))
    assert set(diag_2d.keys()) == {"emb_std", "emb_min_std", "eff_rank"}
    assert diag_2d["eff_rank"].item() > 8.0

    diag_4d = latent_diagnostics(torch.randn(8, 4, 9, 16))
    assert {"emb_std", "emb_min_std", "eff_rank", "delta_norm"} == set(diag_4d.keys())
    assert diag_4d["delta_norm"].item() > 0.0

    # Open-loop rollout MSE preserves model.training mode
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=3,
        representation="cls",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    model.train()
    pixels = torch.randn(4, 4, 3, 28, 28)
    actions = torch.randn(4, 4, 2)
    roll = rollout_mse(model, pixels, actions, init_steps=1)
    assert model.training is True
    assert set(roll.keys()) == {"rollout_mse_1", "rollout_mse_2", "rollout_mse_3", "rollout_mse_mean"}
    assert all(torch.isfinite(v) and v.item() >= 0.0 for v in roll.values())


def test_rollout_mse_restores_mixed_modes():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, **TINY_MODEL).train()
    model.projector.eval()
    modes = [m.training for m in model.modules()]
    rollout_mse(model, torch.randn(2, 3, 3, 28, 28), torch.randn(2, 3, 2))
    assert [m.training for m in model.modules()] == modes


def test_results_format_and_summary(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import load_results, make_result, summarize, write_result

    s = summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert s["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert summarize([float(i) for i in range(12)])["ci95"] == pytest.approx(2.228 * summarize([float(i) for i in range(12)])["std"] / math.sqrt(12))
    single = summarize([5.0])
    assert single["n"] == 1 and math.isnan(single["ci95"])
    with pytest.raises(TypeError):
        make_result("plan", {"r2": torch.tensor(1.0)}, {})

    for seed, value in ((0, 0.5), (1, 0.7)):
        write_result(tmp_path / f"r{seed}.json", make_result("plan", {"r2": value}, {"model": {"reg": "sigreg"}}))
    (tmp_path / "other.json").write_text("{\"unrelated\": true}")
    assert len(load_results(sorted(tmp_path.glob("*.json")))) == 2
    monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(tmp_path / "*.json"), "--group", "config.model.reg"])
    _load_recipe("summarize_results").main()
    table = capsys.readouterr().out
    assert "| sigreg | 0.600 ±" in table and "(n=2)" in table


def test_summarize_task_uncertainty(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import make_result, write_result

    for i, (kind, rate) in enumerate([("single", 0.8), ("multi", 0.5), ("multi", 0.7), ("legacy", 0.4)]):
        result = make_result(kind, {"success_rate": rate}, {"model": "a"})
        if kind != "legacy":
            result["uncertainty"] = {
                "ci95": {"success_rate": [0.49, 0.94]},
                "paired_p": {"random/success_rate": 0.03125},
            }
        write_result(tmp_path / f"{i}.json", result)

    recipe = _load_recipe("summarize_results")

    def table(*flags):
        monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(tmp_path / "*.json"), *flags])
        recipe.main()
        return capsys.readouterr().out

    assert "| single | 0.800 (n=1) |" in table()
    output = table("--show-task-ci")
    assert "| kind | success_rate | p vs random/success_rate |" in output
    assert "| single | 0.800 [0.490, 0.940] (n=1) | 0.031 |" in output
    assert "| multi | 0.600 ± 1.271 (n=2) | – |" in output
    assert "| legacy | 0.400 (n=1) | – |" in output

    pivot = ["--pivot-row", "kind", "--pivot-col", "config.model", "--pivot-metric", "success_rate"]
    assert "| single | 0.80 |" in table(*pivot)
    assert "| single | 0.80 [0.49, 0.94] |" in table(*pivot, "--show-task-ci")


def test_summarize_results_planning_table(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import make_result, write_result

    rows = [
        ("square", "lewm", 0.40),
        ("square", "lewm", 0.60),
        ("square", "lpwm", 0.80),
        ("grid", "lpwm", 0.20),
        ("grid", "lpwm", 0.40),
    ]
    for i, (env, preset, value) in enumerate(rows):
        config = {"env": env, "model": {"preset": preset}}
        write_result(tmp_path / f"r{i}.json", make_result("plan", {"success_rate": value}, config))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_results.py",
            str(tmp_path / "*.json"),
            "--pivot-row",
            "config.env",
            "--pivot-col",
            "config.model.preset",
            "--pivot-metric",
            "success_rate",
            "--pivot-order",
            "lewm,lpwm",
        ],
    )
    _load_recipe("summarize_results").main()
    assert capsys.readouterr().out == (
        "| config.env | lewm | lpwm |\n"
        "|---|---|---|\n"
        "| grid | – | 0.30 ± 1.27 |\n"
        "| square | 0.50 ± 1.27 | 0.80 |\n"
    )


def test_wilson_and_paired_p_known_answers():
    from cleanjepa.results import paired_p, wilson

    # With z = 1.96: no task of 50 solved gives (0, z^2 / (50 + z^2)), all 50 its mirror image, and
    # 25 give 0.5 -+ z / (2 sqrt(50 + z^2)). 44 of 50 is the example of the docstring.
    assert wilson(0, 50) == pytest.approx((0.0, 0.0713), abs=1e-4)
    assert wilson(25, 50) == pytest.approx((0.3664, 0.6336), abs=1e-4)
    assert wilson(50, 50) == pytest.approx((0.9287, 1.0), abs=1e-4)
    assert wilson(44, 50) == pytest.approx((0.7620, 0.9438), abs=1e-4)
    assert wilson(0, 50)[0] == 0.0 and wilson(50, 50)[1] == 1.0 and wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError, match="3 successes in 2 tasks"):
        wilson(3, 2)

    # McNemar's exact test counts only the tasks that one policy solves and the other does not.
    a, b = [True] * 7 + [False], [False] * 6 + [True, False]
    assert paired_p(a, b) == paired_p(b, a) == 2 / 2**6  # 6 tasks to 0.
    assert paired_p([True, True, True, False, True], [False, False, False, True, True]) == 2 * (1 + 4) / 2**4  # 3 to 1.
    assert paired_p([True, False], [False, True]) == 1.0 and paired_p(a, a) == 1.0  # 1 to 1, and no such task.
    with pytest.raises(ValueError):
        paired_p([True], [True, False])


# DSReg (cleanjepa.disentangle). The linear worlds below observe x = A z through h = Q z with a
# random orthogonal Q, so the local Jacobians are A Q^T everywhere and the fitted R makes
# dx/d(R h) = A (R Q)^T sparsest; R Q is what DSReg recovers the latents through.


def _linear_world(A, n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, A.size(1), generator=g, dtype=torch.float64)
    Q = random_rotation(A.size(1), g, dtype=torch.float64)
    return z, z @ Q.T, z @ A.T, Q  # z (n, m), h (n, m), x (n, p), Q (m, m)


def _dsreg(h, x, seed=0):
    jac = local_jacobians(h, x, k=16, ridge=1e-8)
    return fit_rotation(jac, steps=600, lr=1e-2, restarts=4, generator=torch.Generator().manual_seed(seed))


def test_whiten_identity_covariance_and_principal_directions():
    g = torch.Generator().manual_seed(0)
    mix = torch.tensor([[3.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.1]], dtype=torch.float64)
    h = torch.randn(500, 3, generator=g, dtype=torch.float64) @ mix.T + 5.0
    hw, mean, W = whiten(h)
    assert torch.allclose(hw.T @ hw / 499, torch.eye(3, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(W, W.T) and torch.allclose(mean, h.mean(0))
    # dims=2 keeps the two largest-variance directions: the third (std 0.1) is dropped.
    hw2, _, W2 = whiten(h, dims=2)
    assert W2.shape == (3, 2)
    assert torch.allclose(hw2.T @ hw2 / 499, torch.eye(2, dtype=torch.float64), atol=1e-10)
    assert linear_r2(hw2, h[:, 2:], hw2, h[:, 2:]) < 0.05
    assert linear_r2(hw2, h[:, :2], hw2, h[:, :2]) > 0.999
    # Largest variance first: column 0 of W2 points along the top principal direction.
    evecs = torch.linalg.eigh(torch.cov(h.T))[1]
    for col, top in ((0, -1), (1, -2)):
        assert abs(torch.nn.functional.cosine_similarity(W2[:, col], evecs[:, top], dim=0)) > 0.999


def test_local_jacobians_recover_a_linear_map():
    A = torch.tensor([[1.0, 0.0], [2.0, -1.0], [0.0, 3.0]], dtype=torch.float64)
    _, h, x, Q = _linear_world(A)
    jac = local_jacobians(h, x, k=8, ridge=1e-10, chunk_size=100)  # Several chunks.
    assert jac.shape == (256, 3, 2)
    assert torch.allclose(jac, (A @ Q.T).expand(256, 3, 2), atol=1e-6)


def test_max_assignment_matches_brute_force():
    from itertools import permutations

    g = torch.Generator().manual_seed(0)
    for n, m in ((3, 3), (3, 5), (4, 6), (1, 4)):
        score = torch.rand(n, m, generator=g).tolist()
        cols = _max_assignment(score)
        best = max(sum(score[i][p[i]] for i in range(n)) for p in permutations(range(m), n))
        assert len(set(cols)) == n
        assert sum(score[i][c] for i, c in enumerate(cols)) == pytest.approx(best)


def test_latent_mcc_known_answers():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(400, 3, generator=g)
    noise = torch.randn(400, 2, generator=g)
    # Each latent has its own coordinate up to sign, scale, offset, and order: MCC = 1.
    h = torch.cat([noise[:, :1], -2 * z[:, 2:3] + 1, 0.5 * z[:, 0:1], noise[:, 1:], 3 * z[:, 1:2]], dim=1)
    assert latent_mcc(z, h) == pytest.approx(1.0, abs=1e-6)
    # A 45-degree mix of two latents correlates 1/sqrt(2) with each of them.
    mixed = torch.stack([z[:, 0] + z[:, 1], z[:, 0] - z[:, 1]], dim=1)
    assert latent_mcc(z[:, :2], mixed) == pytest.approx(1 / math.sqrt(2), abs=0.05)
    with pytest.raises(ValueError):
        latent_mcc(z, h[:, :2])


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_latent_mcc_rejects_nonfinite_samples(bad):
    g = torch.Generator().manual_seed(0)
    z, h = torch.randn(8, 2, generator=g), torch.randn(8, 3, generator=g)
    h[0] = bad  # One bad sample makes every correlation NaN.
    with pytest.raises(ValueError, match="finite"):
        latent_mcc(z, h)


def test_fit_rotation_keeps_the_identity_when_it_is_optimal():
    jac = torch.zeros(10, 4, 2)
    jac[:, 0, 0], jac[:, 2, 1] = 1.0, -2.0  # Already one latent per coordinate.
    rotation, info = fit_rotation(jac, steps=50, restarts=3, generator=torch.Generator().manual_seed(0))
    assert torch.equal(rotation, torch.eye(2))
    assert info["criterion_after"] == info["criterion_before"] == pytest.approx(3.0 / 8)


def test_fit_rotation_picks_the_lowest_criterion_restart():
    # With lr = 1e-12 every restart ends at its start, so which start is picked is a known answer.
    Q = random_rotation(3, torch.Generator().manual_seed(1), dtype=torch.float64)
    A = torch.tensor([[1.0, 0, 0], [0, 2.0, 0], [0, 0, -1.0], [1.0, 0, 0]], dtype=torch.float64)
    jac = (A @ Q.T).expand(5, 4, 3)
    gs = torch.Generator().manual_seed(0)
    starts = [torch.eye(3, dtype=torch.float64)] + [random_rotation(3, gs, dtype=torch.float64) for _ in range(7)]
    scores = torch.stack([l1_criterion(jac, s) for s in starts])
    assert int(scores.argmin()) != 0
    rotation, info = fit_rotation(jac, steps=1, lr=1e-12, restarts=8, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(rotation, starts[int(scores.argmin())], atol=1e-8)
    assert info["criterion_after"] == pytest.approx(l1_criterion(jac, rotation).item())
    assert info["criterion_after"] < info["criterion_before"]


def test_fit_rotation_falls_back_to_the_identity():
    # One large Adam step from a near-optimal identity overshoots, so the identity is kept.
    jac = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.1, 0.05]], dtype=torch.float64).expand(4, 3, 2)
    rotation, info = fit_rotation(jac, steps=1, lr=0.5, restarts=1)
    assert torch.equal(rotation, torch.eye(2, dtype=torch.float64))
    assert info["criterion_after"] == info["criterion_before"]


def test_dsreg_recovers_latents_with_distinct_footprints():
    # Footprints {0, 1, 2}, {2, 3}, {3, 4, 5}: they overlap, but no two coincide.
    A = torch.tensor([
        [1.0, 0.0, 0.0], [0.7, 0.0, 0.0], [-0.5, 1.2, 0.0],
        [0.0, 0.8, 0.6], [0.0, 0.0, -1.1], [0.0, 0.0, 0.9],
    ], dtype=torch.float64)  # fmt: skip
    z, h, x, Q = _linear_world(A)
    rotation, info = _dsreg(h, x)
    M = (rotation @ Q).abs()  # Recovered coordinates = M-mix of the latents.
    assert info["criterion_after"] < info["criterion_before"]
    # A signed permutation: one entry near 1 in every row and column, the rest near 0. The
    # tolerance allows for Adam's constant-step oscillation around the l1 minimum.
    assert torch.equal(M.argmax(0).sort().values, torch.arange(3))
    assert (M.max(dim=1).values > 0.995).all()
    assert (M.sum(dim=1) - M.max(dim=1).values < 0.05).all()
    assert latent_mcc(z, h @ rotation.T) > 0.995
    assert latent_mcc(z, h) < 0.95  # Before the rotation, h = Q z mixes the latents.


def test_dsreg_coinciding_footprints_leave_a_rotation_within_the_pair():
    # Latents 0 and 1 both affect exactly rows {0, 1, 2, 3}: their footprints coincide, which
    # Structural Diversity excludes. Their columns are S R^T for a 45-degree rotation R and a
    # matrix S with disjoint footprints, so the sparsest coordinates are R^T (z0, z1), a 45-degree
    # mix of the pair, and not the latents themselves: the pair is recovered only up to a rotation
    # within it. Latent 2 has a footprint of its own and is still recovered.
    c = math.cos(math.pi / 4)
    rot45 = torch.tensor([[c, -c], [c, c]], dtype=torch.float64)
    S = torch.tensor([[1.0, 0.0], [0.6, 0.0], [0.0, 1.0], [0.0, -0.8], [0.0, 0.0]], dtype=torch.float64)
    A = torch.cat([S @ rot45.T, torch.tensor([[0.0], [0.0], [0.0], [0.0], [1.0]], dtype=torch.float64)], dim=1)
    assert (A[:4, :2] != 0).all()  # Coinciding footprints.
    z, h, x, Q = _linear_world(A)
    rotation, _ = _dsreg(h, x)
    M = (rotation @ Q).abs()
    pair_rows = M[:, 2] < 0.5
    assert pair_rows.sum() == 2
    assert M[~pair_rows, 2].item() > 0.995  # Latent 2: its own coordinate.
    pair = M[pair_rows][:, :2]
    assert torch.allclose(pair, torch.full((2, 2), c, dtype=torch.float64), atol=0.03)  # 45-degree mix.
    assert latent_mcc(z[:, :2], (h @ rotation.T)[:, pair_rows]) < 0.75


# The official DSReg functions, copied verbatim from kunwuz/dsreg at commit 7e82379
# (dsreg/jacobian.py, dsreg/rotation.py, and `whiten` from dsreg/fit.py; all unchanged since b7cecd1),
# under its MIT license:
#
#   MIT License
#
#   Copyright (c) 2026 Yujia Zheng
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.


def _official_local_decoder_jacobians(h, x, *, k=32, ridge=1e-3, chunk_size=256):
    h = h.detach()
    x = x.detach()
    n, d_h = h.shape
    d_x = x.shape[-1]
    eye = torch.eye(d_h, device=h.device)
    jacobians = []

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        anchors_h = h[start:stop]
        anchors_x = x[start:stop]
        dist = torch.cdist(anchors_h, h)
        row = torch.arange(stop - start, device=h.device)
        dist[row, start + row] = float("inf")
        nn_idx = torch.topk(dist, k=min(k, n - 1), largest=False).indices

        dh = h[nn_idx] - anchors_h[:, None, :]
        dx = x[nn_idx] - anchors_x[:, None, :]
        gram = torch.einsum("bki,bkj->bij", dh, dh)
        cross = torch.einsum("bki,bkj->bij", dx, dh)
        coef_t = torch.linalg.solve(
            gram + ridge * eye.expand(stop - start, d_h, d_h),
            cross.transpose(-1, -2),
        )
        jacobians.append(coef_t.transpose(-1, -2).reshape(stop - start, d_x, d_h))

    return torch.cat(jacobians, dim=0)


def _official_l1_criterion(b_xh, rotation):
    return torch.einsum("bij,kj->bik", b_xh, rotation).abs().mean()


def _official_whiten(h, eps=1e-6):
    h = torch.as_tensor(h)
    dtype = torch.get_default_dtype()
    h64 = h.to(torch.float64)
    mean = h64.mean(dim=0)
    centered = h64 - mean
    cov = centered.T @ centered / (len(h64) - 1)
    evals, evecs = torch.linalg.eigh(cov)
    W = evecs @ torch.diag(evals.clamp_min(eps).rsqrt()) @ evecs.T
    return (centered @ W).to(dtype), mean.to(dtype), W.to(dtype)


def test_dsreg_matches_the_official_functions():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(300, 3, generator=g)
    h = torch.tanh(z @ torch.randn(3, 4, generator=g)) + 0.1 * torch.randn(300, 4, generator=g)  # Nonlinear.
    x = torch.sin(z @ torch.randn(3, 7, generator=g))

    hw, mean, W = whiten(h)
    ref_hw, ref_mean, ref_W = _official_whiten(h)
    assert torch.allclose(hw, ref_hw, atol=1e-5) and torch.allclose(W, ref_W, atol=1e-5)
    assert torch.allclose(mean, ref_mean)

    jac = local_jacobians(hw, x, k=12, ridge=1e-3, chunk_size=128)
    ref_jac = _official_local_decoder_jacobians(ref_hw, x, k=12, ridge=1e-3, chunk_size=128)
    assert torch.allclose(jac, ref_jac, rtol=1e-4, atol=1e-5)

    rotations = torch.stack([random_rotation(4, g) for _ in range(3)])
    for rotation in rotations:
        assert l1_criterion(jac, rotation).item() == pytest.approx(_official_l1_criterion(ref_jac, rotation).item(), rel=1e-5)
    batched = l1_criterion(jac, rotations)
    assert torch.allclose(batched, torch.stack([_official_l1_criterion(ref_jac, r) for r in rotations]), rtol=1e-5)


# SplitJEPA block recovery. h = Q z with a random orthogonal Q; z = (z_H, z_L) with z_H the first
# two latents. The pair differences h_a - h_b = Q (0, z_L,a - z_L,b) have exactly zero variance
# along Q's invariant columns, so the invariant block is free of z_L to float precision. The
# variant block is its orthogonal complement in the whitened space; with a finite sample the
# whitening is not exactly block-diagonal, so the variant block keeps a sampling-size trace of z_H
# (O(1 / sqrt(n))), which vanishes in the population limit the theorem is stated in.


def _pairs(n=2000, frozen=0, seed=0):
    """Matched pairs sharing z_H (2 latents); z_L (2 latents) redrawn except its first `frozen`."""
    g = torch.Generator().manual_seed(seed)
    z_a = torch.randn(n, 4, generator=g, dtype=torch.float64)
    z_b = torch.cat([z_a[:, : 2 + frozen], torch.randn(n, 2 - frozen, generator=g, dtype=torch.float64)], dim=1)
    Q = random_rotation(4, g, dtype=torch.float64)
    return z_a, z_b, Q


def _block_map(Q, W, rotation):
    """T (m, d) with block coordinates = (z Q^T - mean) W rotation = z T + const."""
    return Q.T @ W @ rotation


def test_split_jepa_recovers_invariant_and_variant_blocks():
    z_a, z_b, Q = _pairs()
    h_a, h_b = z_a @ Q.T, z_b @ Q.T
    _, mean, W = whiten(torch.cat([h_a, h_b]))
    rotation = fit_block_rotation((h_a - mean) @ W, (h_b - mean) @ W)
    assert torch.allclose(rotation.T @ rotation, torch.eye(4, dtype=torch.float64), atol=1e-10)
    T = _block_map(Q, W, rotation)
    # Block-diagonal: invariant coordinates carry no variant latent (exactly), and variant
    # coordinates no invariant latent (up to the whitening's sampling error, n = 4000).
    assert T[2:, :2].abs().max() < 1e-8 and T[:2, 2:].abs().max() < 0.05
    # Diagonal blocks orthogonal, up to the whitening's sampling error (W ~ I for unit Gaussians).
    for block in (T[:2, :2], T[2:, 2:]):
        assert torch.allclose(block.T @ block, torch.eye(2, dtype=torch.float64), atol=0.1)

    z_test = torch.randn(1000, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    split = block_recovery(z_a, (h_a - mean) @ W @ rotation, z_test, (z_test @ Q.T - mean) @ W @ rotation, 2)
    assert split["invariant_r2"] == pytest.approx(1.0, abs=1e-8) and split["variant_r2"] == pytest.approx(1.0, abs=0.01)
    assert split["a12_fro"] < 1e-8 and split["a21_fro"] < 0.05 and split["block_purity"] > 0.999
    assert split["global_r2"] == pytest.approx(1.0)
    raw = block_recovery(z_a, (h_a - mean) @ W, z_test, (z_test @ Q.T - mean) @ W, 2)
    assert raw["a12_fro"] > 0.1 and raw["block_purity"] < 0.95  # Before the rotation, Q mixes the blocks.


def test_split_jepa_rank_deficient_variation_leaves_the_blocks_unidentified():
    # The first variant latent is shared by every pair too (it never varies), which breaks the
    # full-rank variation condition: three directions have zero difference variance, with no gap
    # after d_H = 2, and any orthonormal basis of them is an equally valid answer. Q itself (a clean
    # invariant block) and Q with its columns 1 and 2 mixed (the frozen variant latent leaking into
    # the invariant block) fit the pairs exactly as well. The pairs identify only the 3-dimensional
    # span of the invariant and the frozen variant latents, not the split inside it.
    z_a, z_b, Q = _pairs(frozen=1)
    h_a, h_b = z_a @ Q.T, z_b @ Q.T
    rotation = fit_block_rotation(h_a, h_b)
    delta = (h_a - h_b) - (h_a - h_b).mean(0)
    cov = delta.T @ delta / (len(delta) - 1)
    variances = torch.linalg.eigvalsh(cov)
    assert (variances[:3] < 1e-12).all() and variances[3] > 1.0

    c, s = math.cos(1.0), math.sin(1.0)
    mix = torch.eye(4, dtype=torch.float64)
    mix[1, 1], mix[1, 2], mix[2, 1], mix[2, 2] = c, -s, s, c
    leaks = []
    for rot in (Q, Q @ mix, rotation):
        # Each is an eigenbasis of the difference covariance with the same ascending variances.
        assert torch.allclose(rot.T @ cov @ rot, torch.diag(variances), atol=1e-10)
        leaks.append((Q.T @ rot)[2, :2].norm().item())  # Frozen variant latent in the invariant block.
    assert leaks[0] < 1e-12 and leaks[1] == pytest.approx(s)
    # What the fit does identify: the span of the three zero-variance directions.
    span = Q[:, :3] @ Q[:, :3].T
    assert torch.allclose(rotation[:, :3] @ rotation[:, :3].T, span, atol=1e-8)


# The official SplitJEPA functions, copied from splitjepa/splitjepa.github.io at commit de705fc
# (simulation/world.py, lejepa.py, splitjepa.py, metrics.py; all unchanged since a8d65ec). They are
# verbatim except for an `_official_` prefix on each name, applied to the calls between them too.
# They are used under the repository's MIT license:
#
#   MIT License
#
#   Copyright (c) 2026 The SplitJEPA authors
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.


def _official_gaussian(n, d, device):
    return torch.randn(n, d, device=device)


def _official_matched_pairs(n, d_invariant, d_variant, device):
    """Two views with shared invariant factors and independent variants."""
    invariant = _official_gaussian(n, d_invariant, device)
    variant_1 = _official_gaussian(n, d_variant, device)
    variant_2 = _official_gaussian(n, d_variant, device)
    return (
        torch.cat([invariant, variant_1], dim=1),
        torch.cat([invariant, variant_2], dim=1),
    )


def _official_encode(encoder, observe, z, chunk=10_000):
    encoder.eval()
    return torch.cat(
        [encoder(observe(z[start : start + chunk]))
         for start in range(0, len(z), chunk)]
    )


def _official_apply_head(h, mean, whitening, rotation=None):
    normalized = (h - mean) @ whitening
    return normalized if rotation is None else normalized @ rotation


def _official_fit_splitjepa(encoder, observe, cfg, device):
    """Fit ZCA and the matched-pair spectral rotation without latent labels."""
    d_invariant = cfg["d_invariant"]
    d = d_invariant + cfg["d_variant"]

    # Normalize the frozen representation.
    h = _official_encode(encoder, observe, _official_gaussian(cfg["num_zca"], d, device))
    mean = h.mean(0, keepdim=True)
    centered = h - mean
    covariance = centered.T @ centered / (len(centered) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    whitening = (
        eigenvectors * eigenvalues.clamp_min(cfg["zca_eps"]).rsqrt()
    ) @ eigenvectors.T

    # Pair differences vary only in the variant block.
    z1, z2 = _official_matched_pairs(
        cfg["num_pairs"], d_invariant, cfg["d_variant"], device
    )
    h1 = _official_apply_head(_official_encode(encoder, observe, z1), mean, whitening)
    h2 = _official_apply_head(_official_encode(encoder, observe, z2), mean, whitening)
    delta = h1 - h2
    delta = delta - delta.mean(0, keepdim=True)
    difference_covariance = delta.T @ delta / (len(delta) - 1)
    _, rotation = torch.linalg.eigh(difference_covariance)
    return mean, whitening, rotation


def _official_with_intercept(x):
    return torch.cat([x, torch.ones(len(x), 1, device=x.device)], dim=1)


def _official_linear_r2(x_train, y_train, x_test, y_test):
    weight = torch.linalg.lstsq(_official_with_intercept(x_train), y_train).solution
    prediction = _official_with_intercept(x_test) @ weight
    residual = (y_test - prediction).square().sum()
    total = (y_test - y_test.mean(0, keepdim=True)).square().sum()
    return (1 - residual / total).item()


def _official_evaluate(z_train, h_train, z_test, h_test, d_invariant):
    """Evaluate the empirical map h = z A^T + b on disjoint samples."""
    solution = torch.linalg.lstsq(_official_with_intercept(z_train), h_train).solution
    a_hat, intercept = solution[:-1].T, solution[-1]
    prediction = z_test @ a_hat.T + intercept
    global_r2 = 1 - (h_test - prediction).square().sum() / (
        h_test - h_test.mean(0, keepdim=True)
    ).square().sum()

    a12 = a_hat[:d_invariant, d_invariant:]
    a21 = a_hat[d_invariant:, :d_invariant]
    cross_energy = a12.square().sum() + a21.square().sum()
    return {
        "global_r2": global_r2.item(),
        "invariant_r2": _official_linear_r2(
            h_train[:, :d_invariant], z_train[:, :d_invariant],
            h_test[:, :d_invariant], z_test[:, :d_invariant],
        ),
        "variant_r2": _official_linear_r2(
            h_train[:, d_invariant:], z_train[:, d_invariant:],
            h_test[:, d_invariant:], z_test[:, d_invariant:],
        ),
        "a12_fro": torch.linalg.norm(a12, "fro").item(),
        "a21_fro": torch.linalg.norm(a21, "fro").item(),
        "block_purity": (1 - cross_energy / a_hat.square().sum()).item(),
    }


def test_split_jepa_matches_the_official_functions():
    # A fixed nonlinear observation and a frozen random encoder, as in the official simulation.
    g = torch.Generator().manual_seed(0)
    mix = torch.randn(4, 4, generator=g) / 2
    torch.manual_seed(0)  # The encoder's initialization draws from the global RNG.
    encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Tanh(), torch.nn.Linear(4, 4))

    def observe(z):
        return z + torch.tanh(z @ mix)

    cfg = {"d_invariant": 2, "d_variant": 2, "num_zca": 3000, "num_pairs": 3000, "zca_eps": 1e-5}
    torch.manual_seed(0)
    with torch.no_grad():
        mean_ref, W_ref, rot_ref = _official_fit_splitjepa(encoder, observe, cfg, "cpu")
        # Ours on the same draws: replay the global RNG through the same sampling order.
        torch.manual_seed(0)
        h = _official_encode(encoder, observe, _official_gaussian(3000, 4, "cpu"))
        _, mean, W = whiten(h, eps=1e-5)
        z1, z2 = _official_matched_pairs(3000, 2, 2, "cpu")
        h1, h2 = (_official_encode(encoder, observe, z) for z in (z1, z2))
        rotation = fit_block_rotation((h1 - mean) @ W, (h2 - mean) @ W)
        z_train, z_test = torch.randn(2000, 4), torch.randn(2000, 4)
        h_train, h_test = encoder(observe(z_train)), encoder(observe(z_test))

    # The official whitening runs in float32 and ours in float64, so they agree up to float32
    # rounding, which grows with the conditioning of the covariance: compare relative to W's scale.
    assert torch.allclose(mean, mean_ref[0], atol=1e-6)
    assert (W - W_ref).abs().max() <= 1e-3 * W_ref.abs().max()
    # The paper identifies each block up to a rotation within it, and the near-zero invariant
    # variances make the eigenvectors inside a block arbitrary, so compare the block projectors.
    for block in (slice(0, 2), slice(2, 4)):
        ours, ref = rotation[:, block], rot_ref[:, block]
        assert torch.allclose(ours @ ours.T, ref @ ref.T, atol=1e-3)
    ours = block_recovery(z_train, (h_train - mean) @ W @ rotation, z_test, (h_test - mean) @ W @ rotation, 2)
    ref = _official_evaluate(z_train, _official_apply_head(h_train, mean_ref, W_ref, rot_ref), z_test,
                             _official_apply_head(h_test, mean_ref, W_ref, rot_ref), 2)
    for key, value in ref.items():
        assert ours[key] == pytest.approx(value, abs=1e-3), key


def test_local_jacobians_at_chosen_anchors_match_the_full_estimate():
    g = torch.Generator().manual_seed(0)
    h, x = torch.randn(80, 3, generator=g), torch.randn(80, 5, generator=g)
    anchors = torch.tensor([3, 41, 0, 79])
    full = local_jacobians(h, x, k=10)
    assert torch.allclose(local_jacobians(h, x, k=10, anchors=anchors, chunk_size=3), full[anchors], atol=1e-6)


def test_block_recovery_with_a_wider_invariant_block_of_h():
    # h holds z_H in its first two columns (two scaled copies) and z_L in the third: with d_H = 2
    # the blocks are pure, while splitting h after one column puts z_H's copy in the variant block.
    g = torch.Generator().manual_seed(0)
    z_train, z_test = torch.randn(500, 2, generator=g), torch.randn(500, 2, generator=g)

    def embed(z):
        return torch.stack([z[:, 0], -2 * z[:, 0], 3 * z[:, 1]], dim=1)

    pure = block_recovery(z_train, embed(z_train), z_test, embed(z_test), num_invariant=1, h_invariant=2)
    assert pure["a12_fro"] < 1e-6 and pure["a21_fro"] < 1e-6 and pure["block_purity"] == pytest.approx(1.0)
    assert pure["invariant_r2"] == pytest.approx(1.0) and pure["variant_r2"] == pytest.approx(1.0)
    cut = block_recovery(z_train, embed(z_train), z_test, embed(z_test), num_invariant=1)
    assert cut["a21_fro"] == pytest.approx(2.0, abs=1e-4)  # The -2 z_H copy leaks into the variant block.
