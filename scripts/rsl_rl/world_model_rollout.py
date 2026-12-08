"""Open-loop rollouts of a world model against recorded trajectories, and their metrics.

Pure PyTorch: no simulator. The world model is a ``SystemDynamicsEnsemble`` of ``rsl_rl_rwm``.
"""

from __future__ import annotations

import torch


@torch.inference_mode()
def autoregressive_rollout(model, states: torch.Tensor, actions: torch.Tensor, history: int) -> dict[str, torch.Tensor]:
    """Let the world model predict on its own after a history of true states.

    The index convention is the one of the replay buffer: ``actions[:, t]`` is the action that led
    to ``states[:, t]``. The model therefore pairs the state at ``t`` with the action at ``t + 1``
    to predict the state at ``t + 1``, exactly as in its training loss and in imagination. (The
    evaluation logged by the upstream runner pairs them without that shift.)

    Args:
        model: The world model.
        states: Normalized true states, shape [B, history + horizon, state_dim].
        actions: Normalized actions, same length.
        history: Number of true states the model reads before predicting.

    Returns:
        ``prediction`` [B, horizon, state_dim], the mean over the ensemble heads, which is also
        what is fed back; ``epistemic`` and ``aleatoric`` [B, horizon], as the model reports them
        (standard deviation across the head means, respectively mean predicted standard deviation,
        each summed over the state dimensions); ``contact_logits`` [B, horizon, contact_dim] or None.
    """
    horizon = states.shape[1] - history
    if horizon < 1:
        raise ValueError(f"Trajectories of {states.shape[1]} steps leave nothing to predict after {history}.")
    batch = states.shape[0]
    prediction = torch.zeros(batch, horizon, states.shape[2], device=states.device)
    epistemic = torch.zeros(batch, horizon, device=states.device)
    aleatoric = torch.zeros(batch, horizon, device=states.device)
    contact_logits = []

    model.reset()
    for k in range(horizon):
        if k == 0:
            state_input = states[:, :history]
            action_input = actions[:, 1 : history + 1]
        else:
            # the recurrent state carries the past: only the last prediction and the new action go in
            state_input = prediction[:, k - 1 : k]
            action_input = actions[:, history + k : history + k + 1]
        mean, aleatoric[:, k], epistemic[:, k], _, contacts, _ = model.forward(state_input, action_input)
        prediction[:, k] = mean
        if contacts is not None:
            contact_logits.append(contacts)
    model.reset()
    return {
        "prediction": prediction,
        "epistemic": epistemic,
        "aleatoric": aleatoric,
        "contact_logits": torch.stack(contact_logits, dim=1) if contact_logits else None,
    }


def make_windows(trajectory: torch.Tensor, length: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut trajectories [N, T, D] into windows [N * W, length, D] and return their start steps."""
    num_steps = trajectory.shape[1]
    if num_steps < length:
        raise ValueError(f"Trajectories of {num_steps} steps are shorter than a window of {length}.")
    starts = torch.arange(0, num_steps - length + 1, stride, device=trajectory.device)
    windows = torch.stack([trajectory[:, s : s + length] for s in starts.tolist()], dim=1)
    return windows.flatten(0, 1), starts.repeat(trajectory.shape[0])


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    """Rank correlation of two flat tensors (ties are broken by order, which is fine for floats)."""
    x, y = x.flatten().double(), y.flatten().double()
    rank_x = torch.argsort(torch.argsort(x)).double()
    rank_y = torch.argsort(torch.argsort(y)).double()
    rank_x, rank_y = rank_x - rank_x.mean(), rank_y - rank_y.mean()
    denominator = torch.sqrt(torch.sum(rank_x**2) * torch.sum(rank_y**2))
    return float(torch.sum(rank_x * rank_y) / denominator) if denominator > 0 else float("nan")


@torch.inference_mode()
def evaluate_rollouts(
    model,
    states: torch.Tensor,
    actions: torch.Tensor,
    history: int,
    horizon: int,
    stride: int,
    state_std: torch.Tensor,
    term_slices: dict[str, slice],
    contacts: torch.Tensor | None = None,
    batch_size: int = 2048,
) -> dict[str, torch.Tensor]:
    """Prediction error and uncertainty of open-loop rollouts, over every window of the trajectories.

    Args:
        model: The world model.
        states: Normalized true states, shape [N, T, state_dim].
        actions: Normalized actions, shape [N, T, action_dim].
        history: True states read before predicting.
        horizon: Steps predicted on the model's own outputs.
        stride: Steps between the starts of two windows of the same trajectory.
        state_std: Scale of the state normalizer, to report errors in physical units.
        term_slices: Named slices of the state, for the per-term errors.
        contacts: True contact flags, shape [N, T, contact_dim], or None.
        batch_size: Windows rolled out at once.

    Returns:
        Per-window arrays over the horizon, all of shape [num_windows, horizon]: ``error`` (mean
        absolute error in normalized units), ``epistemic`` and ``aleatoric``; ``term_error``
        [num_terms, horizon], the mean absolute error of each state term in physical units;
        ``start`` [num_windows], the step each prediction starts at; ``contact_accuracy`` [horizon]
        if contacts are given.
    """
    length = history + horizon
    state_windows, starts = make_windows(states, length, stride)
    action_windows, _ = make_windows(actions, length, stride)
    contact_windows = make_windows(contacts, length, stride)[0] if contacts is not None else None

    errors, epistemics, aleatorics = [], [], []
    term_sum = torch.zeros(len(term_slices), horizon, device=states.device, dtype=torch.float64)
    contact_hits = torch.zeros(horizon, device=states.device, dtype=torch.float64)
    for begin in range(0, state_windows.shape[0], batch_size):
        chunk = slice(begin, begin + batch_size)
        out = autoregressive_rollout(model, state_windows[chunk], action_windows[chunk], history)
        abs_error = (out["prediction"] - state_windows[chunk, history:]).abs()
        errors.append(abs_error.mean(dim=-1))
        epistemics.append(out["epistemic"])
        aleatorics.append(out["aleatoric"])
        physical = abs_error * state_std.to(abs_error.device)
        for i, sl in enumerate(term_slices.values()):
            term_sum[i] += physical[:, :, sl].mean(dim=-1).sum(dim=0).double()
        if contact_windows is not None and out["contact_logits"] is not None:
            predicted = torch.sigmoid(out["contact_logits"]).round()
            contact_hits += (predicted == contact_windows[chunk, history:]).float().mean(dim=-1).sum(dim=0).double()

    num_windows = state_windows.shape[0]
    result = {
        "error": torch.cat(errors),
        "epistemic": torch.cat(epistemics),
        "aleatoric": torch.cat(aleatorics),
        "term_error": (term_sum / num_windows).float(),
        "start": starts + history,
    }
    if contact_windows is not None:
        result["contact_accuracy"] = (contact_hits / num_windows).float()
    return result
