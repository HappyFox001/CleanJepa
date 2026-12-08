"""Known-answer and parity tests for chunked / Triton-fused `RDMReg` (`cleanjepa.systems.rdmreg_kernel`)."""

from __future__ import annotations

import pytest
import torch

from cleanjepa import ObjectiveConfig, RDMReg, build_objective, fused_rdmreg_loss
from cleanjepa.systems import HAS_TRITON


def _eager_rdmreg_match(
    z: torch.Tensor, target: torch.Tensor, proj_dirs: torch.Tensor
) -> torch.Tensor:
    """Reference eager implementation identical to `RDMReg._match`."""
    z_3d = z.unsqueeze(0) if z.ndim == 2 else z
    t_3d = target.unsqueeze(0) if target.ndim == 2 else target
    z_sorted = (z_3d.float() @ proj_dirs.float()).sort(dim=1).values
    t_sorted = (t_3d.float() @ proj_dirs.float()).sort(dim=1).values
    return (z_sorted - t_sorted).square().mean()


def test_fused_rdmreg_hand_computed_closed_form():
    # Single group G=1, B=3, D=2, M=1 with unit direction u = [1, 0]^T:
    # z @ u = [3.0, 1.0, 2.0] -> sorted [1.0, 2.0, 3.0] with idx [1, 2, 0]
    # target @ u = [0.0, 4.0, 1.0] -> sorted [0.0, 1.0, 4.0]
    # diffs = [1.0, 1.0, -1.0] -> loss = (1 + 1 + 1) / 3 = 1.0
    # grad_sorted = (2 / 3) * [1.0, 1.0, -1.0]
    # scattered back via idx [1, 2, 0]: grad_p = [-2/3, 2/3, 2/3]
    # grad_z = grad_p @ u^T = [[-2/3, 0], [2/3, 0], [2/3, 0]]
    z = torch.tensor([[3.0, 5.0], [1.0, -2.0], [2.0, 0.5]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([[0.0, 9.0], [4.0, 1.0], [1.0, -3.0]], dtype=torch.float32)
    proj = torch.tensor([[1.0], [0.0]], dtype=torch.float32)

    loss = fused_rdmreg_loss(z, target, proj, proj_chunk_size=1, use_triton=False)
    assert loss.item() == pytest.approx(1.0, rel=1e-6, abs=1e-6)

    grad_scale = torch.tensor(2.75, dtype=torch.float32)
    (grad_z,) = torch.autograd.grad(loss, z, grad_outputs=grad_scale, retain_graph=True)
    expected_grad = (
        torch.tensor([[-2.0 / 3.0, 0.0], [2.0 / 3.0, 0.0], [2.0 / 3.0, 0.0]]) * grad_scale
    )
    assert torch.allclose(grad_z, expected_grad, atol=1e-6, rtol=1e-6)

    # Repeated backward with retain_graph=True must not mutate saved grad_z in place.
    (grad_z_again,) = torch.autograd.grad(loss, z, grad_outputs=torch.tensor(1.0))
    assert torch.allclose(grad_z_again, expected_grad / grad_scale, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("shape", [(1, 16), (37, 24), (5, 29, 16)])
@pytest.mark.parametrize("chunk_size", [1, 32, 64, 512])
def test_fused_rdmreg_loss_deterministic_parity_cpu(shape: tuple[int, ...], chunk_size: int):
    g = torch.Generator().manual_seed(17)
    z_ref = torch.relu(torch.randn(shape, generator=g)) + 0.05 * torch.randn(shape, generator=g)
    z_ref.requires_grad_(True)
    z_fused = z_ref.detach().clone().requires_grad_(True)
    target = torch.relu(torch.randn(shape, generator=g))
    proj = torch.randn(shape[-1], 131, generator=g)
    proj = proj / proj.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)

    loss_ref = _eager_rdmreg_match(z_ref, target, proj)
    loss_fused = fused_rdmreg_loss(
        z_fused, target, proj, proj_chunk_size=chunk_size, use_triton=False
    )
    assert torch.allclose(loss_fused, loss_ref, atol=1e-5, rtol=1e-5)

    (loss_ref * 1.5).backward()
    (loss_fused * 1.5).backward()
    assert z_ref.grad is not None and z_fused.grad is not None
    assert torch.allclose(z_fused.grad, z_ref.grad, atol=1e-5, rtol=1e-5)

    # Inference / no_grad path matches forward loss and skips autograd graph.
    with torch.no_grad():
        loss_nograd = fused_rdmreg_loss(
            z_fused, target, proj, proj_chunk_size=chunk_size, use_triton=False
        )
    assert not loss_nograd.requires_grad
    assert torch.allclose(loss_nograd, loss_ref.detach(), atol=1e-5, rtol=1e-5)

    z_frozen = z_ref.detach().clone().requires_grad_(False)
    loss_frozen = fused_rdmreg_loss(
        z_frozen, target, proj, proj_chunk_size=chunk_size, use_triton=False
    )
    assert not loss_frozen.requires_grad
    assert torch.allclose(loss_frozen, loss_ref.detach(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("shape", [(24, 16), (16, 3, 16), (12, 2, 4, 16)])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"proj_chunk_size": 32, "use_triton": False},
        {"proj_chunk_size": None, "use_triton": True},
        {"proj_chunk_size": 45, "use_triton": True},
    ],
)
def test_rdmreg_module_chunked_and_registry_parity(shape: tuple[int, ...], kwargs: dict):
    reg_ref = RDMReg(num_proj=130)
    assert reg_ref._fused_rdmreg_loss is None

    reg_opt = build_objective(
        ObjectiveConfig(name="rdmreg", num_proj=130, extra=kwargs)
    )
    assert isinstance(reg_opt, RDMReg)
    assert reg_opt.proj_chunk_size == kwargs["proj_chunk_size"]
    assert reg_opt.use_triton is bool(kwargs["use_triton"])
    assert reg_opt._fused_rdmreg_loss is not None

    torch.manual_seed(5)
    emb_ref = torch.relu(torch.randn(shape)) + 0.01 * torch.randn(shape)
    emb_ref.requires_grad_(True)
    emb_opt = emb_ref.detach().clone().requires_grad_(True)

    torch.manual_seed(42)
    loss_ref, stats_ref = reg_ref(emb_ref)
    loss_ref.backward()

    torch.manual_seed(42)
    loss_opt, stats_opt = reg_opt(emb_opt)
    loss_opt.backward()

    assert torch.allclose(loss_opt, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(stats_opt["rdm_active_frac"], stats_ref["rdm_active_frac"])
    assert emb_ref.grad is not None and emb_opt.grad is not None
    assert torch.allclose(emb_opt.grad, emb_ref.grad, atol=1e-5, rtol=1e-5)


def test_fused_rdmreg_bf16_autocast_safety_and_validation():
    torch.manual_seed(9)
    z_fp32 = torch.rand(16, 12, dtype=torch.bfloat16)
    target = torch.rand(16, 12, dtype=torch.bfloat16)
    proj = torch.randn(12, 64, dtype=torch.bfloat16)

    expected = fused_rdmreg_loss(
        z_fp32.float(), target.float(), proj.float(), proj_chunk_size=16, use_triton=False
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z_bf16 = z_fp32.clone().requires_grad_(True)
        loss = fused_rdmreg_loss(z_bf16, target, proj, proj_chunk_size=16, use_triton=False)
    assert loss.dtype == torch.float32
    assert torch.allclose(loss, expected, atol=1e-6, rtol=1e-6)
    loss.backward()
    assert z_bf16.grad is not None
    assert z_bf16.grad.dtype == torch.bfloat16
    assert torch.isfinite(z_bf16.grad).all()

    # RDMReg with chunking stays FP32 under CPU bfloat16 autocast too.
    reg = RDMReg(num_proj=32, proj_chunk_size=8, use_triton=True)
    torch.manual_seed(0)
    expected_reg = reg(z_fp32.float())[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        x = z_fp32.clone().requires_grad_(True)
        torch.manual_seed(0)
        actual_reg = reg(x)[0]
    assert actual_reg.dtype == torch.float32
    assert torch.allclose(actual_reg, expected_reg, atol=1e-6, rtol=1e-6)
    actual_reg.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Input validation guards.
    with pytest.raises(ValueError, match="Expected 2D"):
        fused_rdmreg_loss(torch.randn(8), torch.randn(8), torch.randn(8, 4))
    with pytest.raises(ValueError, match="target shape"):
        fused_rdmreg_loss(torch.randn(8, 4), torch.randn(8, 5), torch.randn(4, 8))
    with pytest.raises(ValueError, match="proj_dirs"):
        fused_rdmreg_loss(torch.randn(8, 4), torch.randn(8, 4), torch.randn(5, 8))
    with pytest.raises(ValueError, match="non-empty"):
        fused_rdmreg_loss(torch.randn(0, 4), torch.randn(0, 4), torch.randn(4, 8))
    with pytest.raises(ValueError, match="proj_chunk_size"):
        fused_rdmreg_loss(torch.randn(8, 4), torch.randn(8, 4), torch.randn(4, 8), proj_chunk_size=0)
    with pytest.raises(ValueError, match="target and proj_dirs must not require gradients"):
        fused_rdmreg_loss(
            torch.randn(8, 4, requires_grad=True),
            torch.randn(8, 4, requires_grad=True),
            torch.randn(4, 8),
        )
    with pytest.raises(ValueError, match="target and proj_dirs must not require gradients"):
        fused_rdmreg_loss(
            torch.randn(8, 4, requires_grad=True),
            torch.randn(8, 4),
            torch.randn(4, 8, requires_grad=True),
        )
    with pytest.raises(ValueError, match="proj_chunk_size"):
        RDMReg(proj_chunk_size=0)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton CUDA RDMReg parity test requires CUDA + triton",
)
@pytest.mark.parametrize(
    "shape,num_proj,chunk_size",
    [
        ((1, 16), 64, 32),
        ((131, 64), 257, 64),
        ((17, 37, 48), 300, 128),
        ((1, 2048, 64), 512, 256),  # Exercises multi-tile BLOCK_B loop (2048 > 1024).
    ],
)
def test_fused_rdmreg_triton_cuda_forward_and_backward_parity(
    shape: tuple[int, ...], num_proj: int, chunk_size: int
):
    device = torch.device("cuda")
    torch.manual_seed(33)
    z_base = torch.relu(torch.randn(shape, device=device)) + 0.05 * torch.randn(shape, device=device)
    target = torch.relu(torch.randn(shape, device=device))
    proj = torch.randn(shape[-1], num_proj, device=device)
    proj = proj / proj.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)

    z_eager = z_base.detach().clone().requires_grad_(True)
    z_pt = z_base.detach().clone().requires_grad_(True)
    z_tri = z_base.detach().clone().requires_grad_(True)

    loss_eager = _eager_rdmreg_match(z_eager, target, proj)
    loss_pt = fused_rdmreg_loss(
        z_pt, target, proj, proj_chunk_size=chunk_size, use_triton=False
    )
    loss_tri = fused_rdmreg_loss(
        z_tri, target, proj, proj_chunk_size=chunk_size, use_triton=True
    )
    assert torch.allclose(loss_pt, loss_eager, atol=1e-5, rtol=1e-5)
    assert torch.allclose(loss_tri, loss_eager, atol=1e-5, rtol=1e-5)

    (loss_eager * 2.25).backward()
    (loss_pt * 2.25).backward()
    (loss_tri * 2.25).backward()
    assert z_eager.grad is not None and z_pt.grad is not None and z_tri.grad is not None
    assert torch.allclose(z_pt.grad, z_eager.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(z_tri.grad, z_eager.grad, atol=1e-5, rtol=1e-5)

    # Inference path exercises COMPUTE_GRAD=False in the Triton kernel.
    with torch.no_grad():
        loss_tri_nograd = fused_rdmreg_loss(
            z_base, target, proj, proj_chunk_size=chunk_size, use_triton=True
        )
    assert not loss_tri_nograd.requires_grad
    assert torch.allclose(loss_tri_nograd, loss_eager.detach(), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton CUDA RDMReg module test requires CUDA + triton",
)
@pytest.mark.parametrize("shape", [(256, 64), (64, 4, 64), (32, 2, 8, 64)])
def test_rdmreg_module_triton_cuda_and_bf16_autocast(shape: tuple[int, ...]):
    device = torch.device("cuda")
    reg_ref = RDMReg(num_proj=1024).to(device)
    reg_tri = RDMReg(num_proj=1024, proj_chunk_size=256, use_triton=True).to(device)

    torch.manual_seed(77)
    emb_base = torch.relu(torch.randn(shape, device=device)) + 0.05 * torch.randn(shape, device=device)
    emb_ref = emb_base.detach().clone().requires_grad_(True)
    emb_tri = emb_base.detach().clone().requires_grad_(True)

    torch.manual_seed(123)
    loss_ref, _ = reg_ref(emb_ref)
    loss_ref.backward()

    torch.manual_seed(123)
    loss_tri, _ = reg_tri(emb_tri)
    loss_tri.backward()

    assert torch.allclose(loss_tri, loss_ref, atol=1e-5, rtol=1e-5)
    assert emb_ref.grad is not None and emb_tri.grad is not None
    assert torch.allclose(emb_tri.grad, emb_ref.grad, atol=1e-5, rtol=1e-5)

    # Verify BF16 autocast stays FP32 on CUDA.
    emb_bf16 = emb_base.detach().to(torch.bfloat16)
    torch.manual_seed(123)
    expected_fp32 = reg_tri(emb_bf16.float())[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = emb_bf16.clone().requires_grad_(True)
        torch.manual_seed(123)
        loss_amp = reg_tri(x)[0]
    assert loss_amp.dtype == torch.float32
    assert torch.allclose(loss_amp, expected_fp32, atol=1e-5, rtol=1e-5)
    loss_amp.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
