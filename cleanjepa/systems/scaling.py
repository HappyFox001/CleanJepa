"""PyTorch-native systems scaling helpers: selective activation checkpointing and FSDP2.

Both helpers operate cleanly on CleanJepa's flat Transformer encoders, predictors, and composite
models (`ViTEncoder`, `VideoViTEncoder`, `MaskedPredictor`, `ARPredictor`, `TokenPredictor`,
`ACPredictor`, `JEPAWorldModel`, `MultimodalJEPA`) without altering parameter or `state_dict` keys.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

_BLOCK_LIST_ATTRS = ("blocks", "layers")
_ORIG_FWD_ATTR = "_cleanjepa_ckpt_orig_forward"
_CKPT_FLAG_ATTR = "_cleanjepa_checkpointed"


def _iter_transformer_block_lists(module: nn.Module) -> Iterator[nn.ModuleList]:
    """Yield every unique non-empty `.blocks` or `.layers` `nn.ModuleList` in `module`."""
    seen: set[int] = set()
    for sub in module.modules():
        for attr in _BLOCK_LIST_ATTRS:
            candidate = getattr(sub, attr, None)
            if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
                ident = id(candidate)
                if ident not in seen:
                    seen.add(ident)
                    yield candidate


def _unwrap_block(block: nn.Module) -> None:
    """Restore a checkpoint-wrapped block's original `forward` method if wrapped."""
    orig = getattr(block, _ORIG_FWD_ATTR, None)
    if orig is not None:
        block.forward = orig  # type: ignore[method-assign]
        delattr(block, _ORIG_FWD_ATTR)
    if hasattr(block, _CKPT_FLAG_ATTR):
        delattr(block, _CKPT_FLAG_ATTR)


def _wrap_block(block: nn.Module, *, use_reentrant: bool) -> None:
    """Wrap `block.forward` with `checkpoint` while preserving `state_dict` keys."""
    orig_forward = getattr(block, _ORIG_FWD_ATTR, None)
    if orig_forward is None:
        orig_forward = block.forward
        setattr(block, _ORIG_FWD_ATTR, orig_forward)

    def _checkpointed_forward(*args: Any, **kwargs: Any) -> Any:
        # Skip checkpoint overhead during eval or no_grad inference (probing, rollouts, planning).
        if not block.training or not torch.is_grad_enabled():
            return orig_forward(*args, **kwargs)
        if not use_reentrant:
            return checkpoint(orig_forward, *args, use_reentrant=False, **kwargs)
        if kwargs or not all(isinstance(arg, torch.Tensor) for arg in args):
            tensor_indices = [i for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)]
            tensor_args = tuple(args[i] for i in tensor_indices)

            def _reentrant_call(*t_args: torch.Tensor) -> Any:
                rebuilt = list(args)
                for idx, val in zip(tensor_indices, t_args, strict=True):
                    rebuilt[idx] = val
                return orig_forward(*rebuilt, **kwargs)

            return checkpoint(_reentrant_call, *tensor_args, use_reentrant=True)
        return checkpoint(orig_forward, *args, use_reentrant=True)

    block.forward = _checkpointed_forward  # type: ignore[method-assign]
    setattr(block, _CKPT_FLAG_ATTR, True)


def apply_activation_checkpointing(
    module: nn.Module,
    *,
    every_n: int = 1,
    use_reentrant: bool = False,
) -> nn.Module:
    """Apply selective activation checkpointing to Transformer blocks in `module`.

    Recursively finds `.blocks` and `.layers` `nn.ModuleList` containers across `ViTEncoder`,
    `VideoViTEncoder`, `MaskedPredictor`, `ARPredictor`, `TokenPredictor`, `ACPredictor`, and
    composite models (`JEPAWorldModel`, `MultimodalJEPA`). Wraps each block with index
    `i % every_n == 0` in-place so `state_dict()` keys remain completely unchanged.

    Calling this function repeatedly on the same module is idempotent and cleanly updates which
    blocks are checkpointed.

    Args:
        module: Root `nn.Module` (encoder, predictor, or composite model).
        every_n: Checkpoint every `every_n`-th block (`1` checkpoints all blocks, `2` checkpoints
            even-indexed blocks `0, 2, 4, ...`). Must be `>= 1`.
        use_reentrant: Forwarded to `torch.utils.checkpoint.checkpoint` (default `False`, the
            recommended non-reentrant engine).

    Returns:
        `module` (mutated in-place) for convenient chaining.

    Raises:
        ValueError: `every_n < 1`.
    """
    if every_n < 1:
        raise ValueError(f"every_n must be >= 1, got {every_n}.")
    for block_list in _iter_transformer_block_lists(module):
        for idx, block in enumerate(block_list):
            if idx % every_n == 0:
                _wrap_block(block, use_reentrant=use_reentrant)
            else:
                _unwrap_block(block)
    return module


def remove_activation_checkpointing(module: nn.Module) -> nn.Module:
    """Remove activation checkpointing wrappers previously applied to `module`."""
    for block_list in _iter_transformer_block_lists(module):
        for block in block_list:
            _unwrap_block(block)
    return module


def count_checkpointed_blocks(module: nn.Module) -> int:
    """Return the number of unique Transformer blocks currently wrapped for checkpointing."""
    seen: set[int] = set()
    for block_list in _iter_transformer_block_lists(module):
        for block in block_list:
            if getattr(block, _CKPT_FLAG_ATTR, False):
                seen.add(id(block))
    return len(seen)


def _resolve_fsdp2_apis() -> tuple[Any, Any]:
    """Lazily import PyTorch FSDP2 APIs (`fully_shard`, `MixedPrecisionPolicy`)."""
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError as exc:
        raise RuntimeError(
            "apply_fsdp2 requires PyTorch >= 2.4 with torch.distributed.fsdp.fully_shard "
            f"(detected torch=={torch.__version__})."
        ) from exc
    return fully_shard, MixedPrecisionPolicy


def apply_fsdp2(
    module: nn.Module,
    *,
    mp_dtype: torch.dtype | None = None,
    reshard_after_forward: bool = True,
    mesh: Any | None = None,
) -> nn.Module:
    """Apply PyTorch FSDP2 (`fully_shard`) bottom-up to Transformer blocks and the root `module`.

    Shards every discovered Transformer block inside `.blocks` / `.layers` `nn.ModuleList`s first,
    then shards `module` itself. When `mp_dtype` is specified (e.g. `torch.bfloat16`), creates a
    `MixedPrecisionPolicy(param_dtype=mp_dtype, reduce_dtype=torch.float32)` to keep gradient
    reductions in FP32.

    Args:
        module: Root `nn.Module` to shard.
        mp_dtype: Optional parameter dtype for mixed-precision FSDP2 (e.g. `torch.bfloat16`).
            Gradient reductions always stay in FP32.
        reshard_after_forward: Whether to reshard parameters after forward (ZeRO-3 vs ZeRO-2).
        mesh: Optional `torch.distributed.device_mesh.DeviceMesh` forwarded to `fully_shard`.

    Returns:
        `module` after in-place FSDP2 sharding.

    Raises:
        TypeError: `mp_dtype` is neither `None` nor a `torch.dtype`.
        RuntimeError: PyTorch < 2.4 without `torch.distributed.fsdp.fully_shard`.
    """
    if mp_dtype is not None and not isinstance(mp_dtype, torch.dtype):
        raise TypeError(f"mp_dtype must be a torch.dtype or None, got {type(mp_dtype).__name__}.")

    fully_shard, mixed_precision_policy_cls = _resolve_fsdp2_apis()
    fsdp_kwargs: dict[str, Any] = {"reshard_after_forward": bool(reshard_after_forward)}
    if mp_dtype is not None:
        fsdp_kwargs["mp_policy"] = mixed_precision_policy_cls(
            param_dtype=mp_dtype,
            reduce_dtype=torch.float32,
        )
    if mesh is not None:
        fsdp_kwargs["mesh"] = mesh

    sharded: set[int] = set()
    for block_list in _iter_transformer_block_lists(module):
        for block in block_list:
            ident = id(block)
            if ident not in sharded:
                sharded.add(ident)
                fully_shard(block, **fsdp_kwargs)
    fully_shard(module, **fsdp_kwargs)
    return module
