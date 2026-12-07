"""Multi-block 2D (I-JEPA) and 3D tubelet (V-JEPA) masking modules in pure PyTorch.

Papers:
  - "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
    (I-JEPA, Assran et al., 2023)
  - "Revisiting Feature Prediction for Learning Visual Representations from Video"
    (V-JEPA, Bardes et al., 2024)

Both maskers return dense, rectangular, batch-aligned int64 index tensors `(B, Mc)` and `(B, Mt)`
so downstream encoders and predictors avoid ragged tensors and dynamic-shape `torch.compile` graph
breaks. Context and target index sets are strictly disjoint for every sample in the batch.
"""

from __future__ import annotations

import math

import torch


def _parse_grid_2d(grid_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(grid_size, int):
        h, w = grid_size, grid_size
    elif isinstance(grid_size, (tuple, list)) and len(grid_size) == 2:
        h, w = int(grid_size[0]), int(grid_size[1])
    else:
        raise ValueError(f"Expected int or 2-tuple for 2D grid_size, got {grid_size!r}.")
    if h < 1 or w < 1 or h * w < 2:
        raise ValueError(f"2D grid_size must have at least 2 patches, got ({h}, {w}).")
    return h, w


def _parse_grid_3d(grid_size: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(grid_size, (tuple, list)) or len(grid_size) != 3:
        raise ValueError(f"Expected 3-tuple (T, H, W) for 3D grid_size, got {grid_size!r}.")
    t, h, w = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
    if t < 1 or h < 1 or w < 1 or t * h * w < 2:
        raise ValueError(f"3D grid_size must have at least 2 tubelets, got ({t}, {h}, {w}).")
    return t, h, w


def _validate_range(
    name: str, bounds: tuple[float, float], *, upper: float | None = None
) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple (min, max), got {bounds!r}.")
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo <= 0.0 or lo > hi or (upper is not None and hi > upper):
        raise ValueError(f"Invalid {name}={bounds!r}.")
    return lo, hi


def _rand_scalar(gen: torch.Generator | None) -> float:
    dev = gen.device if gen is not None else torch.device("cpu")
    return float(torch.rand(1, generator=gen, device=dev).item())


def _randint_scalar(low: int, high: int, gen: torch.Generator | None) -> int:
    if high <= low + 1:
        return low
    dev = gen.device if gen is not None else torch.device("cpu")
    return int(torch.randint(low, high, (1,), generator=gen, device=dev).item())


def _trim_indices(
    indices: list[torch.Tensor], keep: int, gen: torch.Generator | None
) -> torch.Tensor:
    """Trim each 1D index tensor in `indices` to `keep` elements (sorted) and stack to (B, keep)."""
    dev = gen.device if gen is not None else torch.device("cpu")
    trimmed: list[torch.Tensor] = []
    for idx in indices:
        n = idx.numel()
        if n == keep:
            trimmed.append(idx.sort().values)
        else:
            perm = torch.randperm(n, generator=gen, device=dev)[:keep].to(idx.device)
            trimmed.append(idx[perm].sort().values)
    return torch.stack(trimmed, dim=0)


def _sample_block_size_2d(
    h_grid: int,
    w_grid: int,
    scale: tuple[float, float],
    aspect_ratio: tuple[float, float],
    gen: torch.Generator | None,
    *,
    strict_subgrid: bool,
) -> tuple[int, int]:
    """Sample a (height, width) block size on an (h_grid, w_grid) patch grid."""
    r = _rand_scalar(gen)
    keep = int(h_grid * w_grid * (scale[0] + r * (scale[1] - scale[0])))
    ratio = aspect_ratio[0] + r * (aspect_ratio[1] - aspect_ratio[0])
    max_h = max(1, h_grid - 1) if (strict_subgrid and h_grid > 1) else h_grid
    max_w = max(1, w_grid - 1) if (strict_subgrid and w_grid > 1) else w_grid
    bh = min(max_h, max(1, round(math.sqrt(keep * ratio))))
    bw = min(max_w, max(1, round(math.sqrt(keep / ratio))))
    if strict_subgrid and bh * bw >= h_grid * w_grid:
        if bh >= bw and bh > 1:
            bh -= 1
        elif bw > 1:
            bw -= 1
    return bh, bw


def _place_block_2d(
    h_grid: int,
    w_grid: int,
    bh: int,
    bw: int,
    gen: torch.Generator | None,
) -> torch.Tensor:
    """Sample a contiguous (bh, bw) block of flat patch indices in [0, h_grid * w_grid)."""
    top = _randint_scalar(0, h_grid - bh + 1, gen)
    left = _randint_scalar(0, w_grid - bw + 1, gen)
    rows = torch.arange(top, top + bh, dtype=torch.long).view(-1, 1)
    cols = torch.arange(left, left + bw, dtype=torch.long).view(1, -1)
    return (rows * w_grid + cols).reshape(-1)


class MultiBlock2DMasker:
    """I-JEPA 2D multi-block context and target mask sampler.

    Samples `num_targets` target blocks of shared `(bh, bw)` shape across the batch and one context
    block per sample with all target patches excluded. Context indices are trimmed to a common
    length `Mc` across the batch so both context `(B, Mc)` and target `(B, Mt)` tensors have dense,
    rectangular shapes.

    Args:
        grid_size: Default patch grid size `H` (for square `H x H`) or `(H, W)`. Optional if passed
            at call time.
        num_targets: Number of target blocks per image (`K`, default 4).
        target_scale: `(min, max)` area fraction of each target block.
        context_scale: `(min, max)` area fraction of the context block before target removal.
        aspect_ratio: `(min, max)` aspect ratio for target blocks.
        context_aspect_ratio: `(min, max)` aspect ratio for the context block.
        min_keep: Minimum desired context patches kept per sample after excluding target blocks.
        fixed_context_len: Optional hard cap/target for `Mc` across batches so `ctx_idx` keeps a
            constant shape across steps under `torch.compile`.
    """

    def __init__(
        self,
        grid_size: int | tuple[int, int] | None = None,
        num_targets: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.2),
        context_scale: tuple[float, float] = (0.85, 1.0),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        context_aspect_ratio: tuple[float, float] = (1.0, 1.0),
        min_keep: int = 10,
        fixed_context_len: int | None = None,
    ) -> None:
        if num_targets < 1:
            raise ValueError(f"num_targets must be >= 1, got {num_targets}.")
        if min_keep < 1:
            raise ValueError(f"min_keep must be >= 1, got {min_keep}.")
        if fixed_context_len is not None and fixed_context_len < 1:
            raise ValueError(f"fixed_context_len must be >= 1, got {fixed_context_len}.")

        self.grid_size = _parse_grid_2d(grid_size) if grid_size is not None else None
        self.num_targets = int(num_targets)
        self.target_scale = _validate_range("target_scale", target_scale, upper=1.0)
        self.context_scale = _validate_range("context_scale", context_scale, upper=1.0)
        self.aspect_ratio = _validate_range("aspect_ratio", aspect_ratio)
        self.context_aspect_ratio = _validate_range("context_aspect_ratio", context_aspect_ratio)
        self.min_keep = int(min_keep)
        self.fixed_context_len = None if fixed_context_len is None else int(fixed_context_len)

    def __call__(
        self,
        batch_size: int,
        *,
        grid_size: int | tuple[int, int] | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
        return_blocks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, list[torch.Tensor]]:
        """Sample batch-aligned context and target patch indices.

        Args:
            batch_size: Number of images in the batch, `B`.
            grid_size: Override default 2D patch grid `H` or `(H, W)`.
            generator: Optional `torch.Generator` for exact reproducibility.
            device: Optional target device for returned index tensors.
            return_blocks: If True, return `(ctx_idx, tgt_blocks)` where `tgt_blocks` is a list of
                `num_targets` tensors of shape `(B, Mt_block)`. If False (default), return
                `(ctx_idx, tgt_idx)` where `tgt_idx` concatenates all target blocks to shape
                `(B, num_targets * Mt_block)`.

        Returns:
            If `return_blocks` is False: `(ctx_idx, tgt_idx)` with shapes `(B, Mc)` and
            `(B, K * Mt_block)`, dtype `torch.long`.
            If `return_blocks` is True: `(ctx_idx, tgt_blocks)` with `ctx_idx` of shape `(B, Mc)`
            and `tgt_blocks` a list of `K` tensors each of shape `(B, Mt_block)`, dtype `torch.long`.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        resolved = _parse_grid_2d(grid_size) if grid_size is not None else self.grid_size
        if resolved is None:
            raise ValueError("grid_size must be provided at init or call time.")
        h_grid, w_grid = resolved
        num_patches = h_grid * w_grid

        if self.fixed_context_len is not None and self.fixed_context_len >= num_patches:
            raise ValueError(
                f"fixed_context_len={self.fixed_context_len} must be < num_patches={num_patches}."
            )

        th, tw = _sample_block_size_2d(
            h_grid, w_grid, self.target_scale, self.aspect_ratio, generator, strict_subgrid=True
        )
        ch, cw = _sample_block_size_2d(
            h_grid,
            w_grid,
            self.context_scale,
            self.context_aspect_ratio,
            generator,
            strict_subgrid=False,
        )

        required_keep = self.min_keep
        if self.fixed_context_len is not None:
            required_keep = max(required_keep, self.fixed_context_len)

        contexts: list[torch.Tensor] = []
        per_block_targets: list[list[torch.Tensor]] = [[] for _ in range(self.num_targets)]

        for _ in range(batch_size):
            # Sample target blocks while guaranteeing at least one patch remains outside targets
            # so context and targets are always strictly disjoint.
            best_blocks: list[torch.Tensor] | None = None
            best_union: torch.Tensor | None = None
            best_avail_count = -1

            for attempt in range(100):
                blocks_b = [
                    _place_block_2d(h_grid, w_grid, th, tw, generator)
                    for _ in range(self.num_targets)
                ]
                union = torch.zeros(num_patches, dtype=torch.bool)
                for blk in blocks_b:
                    union[blk] = True
                avail_count = int((~union).sum().item())
                if avail_count > best_avail_count:
                    best_blocks = blocks_b
                    best_union = union
                    best_avail_count = avail_count
                if avail_count >= required_keep or (attempt >= 50 and avail_count >= 1):
                    break

            assert best_blocks is not None and best_union is not None
            if best_avail_count < 1:
                raise ValueError(
                    f"{self.num_targets} target blocks of size ({th}, {tw}) covered the entire "
                    f"({h_grid}, {w_grid}) grid."
                )

            available = (~best_union).nonzero(as_tuple=False).squeeze(1)
            target_keep = min(required_keep, available.numel())

            best_ctx: torch.Tensor | None = None
            for _ in range(20):
                ctx_mask = torch.zeros(num_patches, dtype=torch.bool)
                ctx_mask[_place_block_2d(h_grid, w_grid, ch, cw, generator)] = True
                # Always exclude every target patch to preserve strict disjointness.
                ctx_mask &= ~best_union
                cand = ctx_mask.nonzero(as_tuple=False).squeeze(1)
                if cand.numel() >= target_keep:
                    best_ctx = cand
                    break
                if best_ctx is None or cand.numel() > best_ctx.numel():
                    best_ctx = cand

            if best_ctx is None or best_ctx.numel() < target_keep:
                best_ctx = available

            contexts.append(best_ctx)
            for k, blk in enumerate(best_blocks):
                per_block_targets[k].append(blk)

        keep = min(c.numel() for c in contexts)
        if self.fixed_context_len is not None:
            keep = min(keep, self.fixed_context_len)

        ctx_idx = _trim_indices(contexts, keep, generator)  # (B, Mc)
        tgt_blocks = [
            torch.stack(blocks_k, dim=0) for blocks_k in per_block_targets
        ]  # K x (B, Mt_block)

        if device is not None:
            target_dev = torch.device(device)
            ctx_idx = ctx_idx.to(device=target_dev)
            tgt_blocks = [blk.to(device=target_dev) for blk in tgt_blocks]

        if return_blocks:
            return ctx_idx, tgt_blocks
        return ctx_idx, torch.cat(tgt_blocks, dim=1)  # (B, Mc), (B, K * Mt_block)


class MultiBlock3DMasker:
    """V-JEPA 3D tubelet multi-block mask sampler.

    Places `num_targets` spatiotemporal blocks of shared `(bt, bh, bw)` size across a
    `(T_grid, H_grid, W_grid)` tubelet grid (flat index `t * (H * W) + h * W + w`). The union of
    masked blocks forms the target set and its complement forms the visible context set; both are
    trimmed to fixed batch-aligned lengths `(B, Mc)` and `(B, Mt)` while remaining strictly
    disjoint for every clip in the batch.

    Args:
        grid_size: Default 3D tubelet grid `(T_grid, H_grid, W_grid)`. Optional if passed at call
            time.
        num_targets: Number of 3D masked blocks whose union defines the target mask (default 8).
        target_scale: `(min, max)` spatial area fraction per block.
        temporal_scale: `(min, max)` temporal span fraction per block. Defaults to `(1.0, 1.0)`
            (full-clip tubelets, matching official V-JEPA).
        aspect_ratio: `(min, max)` spatial aspect ratio per block.
        min_keep: Minimum desired visible context tokens per clip.
        fixed_context_len: Optional cap/target for `Mc` across batches.
        fixed_target_len: Optional cap/target for `Mt` across batches.
    """

    def __init__(
        self,
        grid_size: tuple[int, int, int] | None = None,
        num_targets: int = 8,
        target_scale: tuple[float, float] = (0.15, 0.2),
        temporal_scale: tuple[float, float] = (1.0, 1.0),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        min_keep: int = 10,
        fixed_context_len: int | None = None,
        fixed_target_len: int | None = None,
    ) -> None:
        if num_targets < 1:
            raise ValueError(f"num_targets must be >= 1, got {num_targets}.")
        if min_keep < 1:
            raise ValueError(f"min_keep must be >= 1, got {min_keep}.")
        if fixed_context_len is not None and fixed_context_len < 1:
            raise ValueError(f"fixed_context_len must be >= 1, got {fixed_context_len}.")
        if fixed_target_len is not None and fixed_target_len < 1:
            raise ValueError(f"fixed_target_len must be >= 1, got {fixed_target_len}.")

        self.grid_size = _parse_grid_3d(grid_size) if grid_size is not None else None
        self.num_targets = int(num_targets)
        self.target_scale = _validate_range("target_scale", target_scale, upper=1.0)
        self.temporal_scale = _validate_range("temporal_scale", temporal_scale, upper=1.0)
        self.aspect_ratio = _validate_range("aspect_ratio", aspect_ratio)
        self.min_keep = int(min_keep)
        self.fixed_context_len = None if fixed_context_len is None else int(fixed_context_len)
        self.fixed_target_len = None if fixed_target_len is None else int(fixed_target_len)

    def __call__(
        self,
        batch_size: int,
        *,
        grid_size: tuple[int, int, int] | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample batch-aligned 3D tubelet context and target indices.

        Args:
            batch_size: Number of video clips in the batch, `B`.
            grid_size: Override default 3D grid `(T_grid, H_grid, W_grid)`.
            generator: Optional `torch.Generator` for exact reproducibility.
            device: Optional target device for returned index tensors.

        Returns:
            `(ctx_idx, tgt_idx)` of shapes `(B, Mc)` and `(B, Mt)`, dtype `torch.long`, strictly
            disjoint per clip with indices in `[0, T_grid * H_grid * W_grid)`.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        resolved = _parse_grid_3d(grid_size) if grid_size is not None else self.grid_size
        if resolved is None:
            raise ValueError("grid_size=(T, H, W) must be provided at init or call time.")
        t_grid, h_grid, w_grid = resolved
        num_tokens = t_grid * h_grid * w_grid

        if self.fixed_context_len is not None and self.fixed_context_len >= num_tokens:
            raise ValueError(
                f"fixed_context_len={self.fixed_context_len} must be < num_tokens={num_tokens}."
            )
        if self.fixed_target_len is not None and self.fixed_target_len >= num_tokens:
            raise ValueError(
                f"fixed_target_len={self.fixed_target_len} must be < num_tokens={num_tokens}."
            )

        rt = _rand_scalar(generator)
        t_frac = self.temporal_scale[0] + rt * (self.temporal_scale[1] - self.temporal_scale[0])
        bt = min(t_grid, max(1, round(t_grid * t_frac)))

        rs = _rand_scalar(generator)
        ra = _rand_scalar(generator)
        s_frac = self.target_scale[0] + rs * (self.target_scale[1] - self.target_scale[0])
        ratio = self.aspect_ratio[0] + ra * (self.aspect_ratio[1] - self.aspect_ratio[0])
        keep_spatial = int(h_grid * w_grid * s_frac)
        bh = min(h_grid, max(1, round(math.sqrt(keep_spatial * ratio))))
        bw = min(w_grid, max(1, round(math.sqrt(keep_spatial / ratio))))
        if bt * bh * bw >= num_tokens:
            if bh >= bw and bh > 1:
                bh -= 1
            elif bw > 1:
                bw -= 1
            elif bt > 1:
                bt -= 1

        required_ctx = self.min_keep
        if self.fixed_context_len is not None:
            required_ctx = max(required_ctx, self.fixed_context_len)
        required_tgt = self.fixed_target_len if self.fixed_target_len is not None else 1

        contexts: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []

        for _ in range(batch_size):
            best_mask: torch.Tensor | None = None
            best_score = -1

            for attempt in range(200):
                mask = torch.zeros((t_grid, h_grid, w_grid), dtype=torch.bool)
                for _ in range(self.num_targets):
                    t0 = _randint_scalar(0, t_grid - bt + 1, generator)
                    h0 = _randint_scalar(0, h_grid - bh + 1, generator)
                    w0 = _randint_scalar(0, w_grid - bw + 1, generator)
                    mask[t0 : t0 + bt, h0 : h0 + bh, w0 : w0 + bw] = True

                tgt_count = int(mask.sum().item())
                ctx_count = num_tokens - tgt_count
                if ctx_count >= 1 and tgt_count >= 1:
                    score = min(ctx_count, required_ctx) + min(tgt_count, required_tgt)
                    if score > best_score:
                        best_score = score
                        best_mask = mask
                    if ctx_count >= required_ctx and tgt_count >= required_tgt:
                        break
                    if attempt >= 100 and ctx_count >= 1 and tgt_count >= 1:
                        break

            if best_mask is None:
                raise ValueError(
                    f"{self.num_targets} blocks of size ({bt}, {bh}, {bw}) keep covering the "
                    f"({t_grid}, {h_grid}, {w_grid}) tubelet grid."
                )

            flat = best_mask.reshape(-1)
            targets.append(flat.nonzero(as_tuple=False).squeeze(1))
            contexts.append((~flat).nonzero(as_tuple=False).squeeze(1))

        mc = min(c.numel() for c in contexts)
        mt = min(t.numel() for t in targets)
        if self.fixed_context_len is not None:
            mc = min(mc, self.fixed_context_len)
        if self.fixed_target_len is not None:
            mt = min(mt, self.fixed_target_len)

        ctx_idx = _trim_indices(contexts, mc, generator)  # (B, Mc)
        tgt_idx = _trim_indices(targets, mt, generator)  # (B, Mt)

        if device is not None:
            target_dev = torch.device(device)
            ctx_idx = ctx_idx.to(device=target_dev)
            tgt_idx = tgt_idx.to(device=target_dev)

        return ctx_idx, tgt_idx
