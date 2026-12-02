"""Helpers shared by the CEM, MPPI, and gradient planners."""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel


@torch.no_grad()
def prepare_context(
    model: JEPAWorldModel,
    init_pixels: torch.Tensor,
    goal_pixels: torch.Tensor,
    action_dim: int,
    past_actions: torch.Tensor | None,
    num_candidates: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the history and goal, and repeat the history for S candidate plans.

    Args:
        model: World model in eval mode.
        init_pixels: (B, H, C, H_img, W_img) history frames.
        goal_pixels: (B, 1, C, H_img, W_img) goal frame.
        action_dim: Action dimension A.
        past_actions: Optional (B, H - 1, A) actions between history frames (zeros if omitted).
        num_candidates: Number of candidate plans S per batch item.

    Returns:
        Initial latents (B * S, H, ...), past actions (B * S, H - 1, A), and goal latents (B, 1, ...).
    """
    B, H = init_pixels.shape[:2]
    S = num_candidates
    # H history frames have H - 1 transitions between them; action[H - 1] is the first planned action.
    # Any other length would silently shift every planned action in time.
    expected = (B, H - 1, action_dim)
    if past_actions is None:
        past_actions = torch.zeros(expected, device=init_pixels.device)
    elif tuple(past_actions.shape) != expected:
        raise ValueError(f"past_actions must have shape (B, H - 1, A) = {expected}, got {tuple(past_actions.shape)}")

    init_emb = model.encode_pixels(init_pixels)  # (B, H, ...)
    goal_emb = model.encode_pixels(goal_pixels)[:, -1:]  # (B, 1, ...)
    return init_emb.repeat_interleave(S, dim=0), past_actions.repeat_interleave(S, dim=0), goal_emb


@torch.no_grad()
def rollout_costs(
    model: JEPAWorldModel,
    init_flat: torch.Tensor,
    act_seq: torch.Tensor,
    goal_emb: torch.Tensor,
    num_candidates: int,
    max_batch: int | None = None,
) -> torch.Tensor:
    """Roll out every candidate plan and score it against the goal.

    Candidates are independent in eval mode, so rolling them out `max_batch` rows at a time gives
    the same costs while bounding peak memory; patch-token models with hundreds of candidates
    otherwise need memory proportional to B * S at once. Costs use the final rollout state, as
    `JEPAWorldModel.goal_cost` does.

    Args:
        model: World model in eval mode.
        init_flat: (B * S, H, ...) repeated initial latents from `prepare_context`.
        act_seq: (B * S, H - 1 + K, A) past and candidate actions.
        goal_emb: (B, 1, ...) goal latents.
        num_candidates: Candidate plans S per batch item.
        max_batch: Rows rolled out per chunk (None: all at once).

    Returns:
        (B, S) goal costs.
    """
    rows = init_flat.size(0)
    step = rows if max_batch is None else max(1, max_batch)
    # `goal_cost` scores the final state, so each chunk keeps only that: full trajectories of
    # thousands of patch-token candidates would otherwise fill the memory the chunks save.
    final = torch.cat(
        [model.rollout(init_flat[i : i + step], act_seq[i : i + step])[:, -1:] for i in range(0, rows, step)]
    )
    final = final.reshape(rows // num_candidates, num_candidates, *final.shape[1:])  # (B, S, 1, ...)
    return model.goal_cost(final, goal_emb)
