"""Observations and rewards of the fall recovery task computed from a world-model state.

Pure PyTorch: no Isaac Lab import. In imagination there is no simulator, so every reward term of
``RewardsCfg`` is recomputed here from the state the world model predicts. Each function mirrors
the simulator term of the same name; keep the two in sync when a reward changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .layout import POLICY_NOISE, STATE_SLICES


@dataclass
class RewardParams:
    """Everything the imagined rewards need besides the state and the action."""

    step_dt: float
    """Control period [s]."""
    target_height: float
    """Pelvis height of ``stand_up_exp`` and ``track_height`` [m]."""
    stand_up_height_std: float
    stand_up_upright_std: float
    track_height_std: float
    upright_std: float
    arm_joint_ids: torch.Tensor
    """Indices of the shoulder and elbow joints, for ``joint_deviation_arms``."""
    body_joint_ids: torch.Tensor
    """Indices of the joints driven by the policy, for ``dof_vel_l2`` and ``dof_pos_limits``."""
    soft_joint_pos_limits_rel: torch.Tensor
    """Soft position limits relative to the default joint positions, shape [num_joints, 2]."""


def split_state(state: torch.Tensor) -> dict[str, torch.Tensor]:
    """Split a denormalized state of shape [N, STATE_DIM] into its named terms."""
    return {name: state[:, sl] for name, sl in STATE_SLICES.items()}


def policy_observation(state: torch.Tensor, last_action: torch.Tensor, noise: bool) -> torch.Tensor:
    """Build the policy observation from a denormalized state and the last action.

    Args:
        state: Denormalized world-model state, shape [N, STATE_DIM].
        last_action: Action that led to this state, shape [N, NUM_ACTIONS].
        noise: Whether to add the uniform observation noise of the task.

    Returns:
        The observation in the order of the ``policy`` group, shape [N, POLICY_DIM].
    """
    terms = []
    for name, half_width in POLICY_NOISE.items():
        value = state[:, STATE_SLICES[name]]
        if noise:
            value = value + (2.0 * torch.rand_like(value) - 1.0) * half_width
        terms.append(value)
    terms.append(last_action)
    return torch.cat(terms, dim=1)


def reward_terms(
    parts: dict[str, torch.Tensor],
    prev_joint_vel: torch.Tensor,
    prev_valid: torch.Tensor,
    last_action: torch.Tensor,
    action: torch.Tensor,
    feet_contact: torch.Tensor | None,
    p: RewardParams,
) -> dict[str, torch.Tensor]:
    """Unweighted reward terms of the fall recovery task for one imagined step.

    Args:
        parts: The predicted state after the step, as returned by :func:`split_state`.
        prev_joint_vel: Joint velocities before the step, shape [N, NUM_JOINTS].
        prev_valid: Whether ``prev_joint_vel`` belongs to the same imagined episode, shape [N].
        last_action: Action of the previous step, shape [N, NUM_ACTIONS].
        action: Action of this step, shape [N, NUM_ACTIONS].
        feet_contact: Predicted contact of each foot (0 or 1), shape [N, NUM_FEET], or None.
        p: The reward parameters.

    Returns:
        One tensor of shape [N] per reward term of ``RewardsCfg``.
    """
    height = parts["base_height"][:, 0]
    gravity_z = parts["projected_gravity"][:, 2]
    joint_pos = parts["joint_pos"]
    joint_vel = parts["joint_vel"]

    height_error = torch.square(height - p.target_height)
    tilt_error = torch.square(gravity_z + 1.0)

    # the simulator differentiates the velocity at the physics rate; one control step is the
    # closest an imagined rollout gets, and the first step of an episode has no previous velocity
    joint_acc = (joint_vel - prev_joint_vel) / p.step_dt
    joint_acc = torch.where(prev_valid.unsqueeze(1), joint_acc, torch.zeros_like(joint_acc))

    lower = p.soft_joint_pos_limits_rel[p.body_joint_ids, 0]
    upper = p.soft_joint_pos_limits_rel[p.body_joint_ids, 1]
    body_pos = joint_pos[:, p.body_joint_ids]
    out_of_limits = -(body_pos - lower).clip(max=0.0) + (body_pos - upper).clip(min=0.0)

    if feet_contact is None:
        feet_slide = torch.zeros_like(height)
    else:
        feet_slide = torch.sum(parts["feet_speed"] * feet_contact, dim=1)

    return {
        "stand_up_exp": torch.exp(
            -height_error / p.stand_up_height_std**2 - tilt_error / p.stand_up_upright_std**2
        ),
        "track_height": torch.exp(-height_error / p.track_height_std**2),
        "upright_exp": torch.exp(-tilt_error / p.upright_std**2),
        "base_lin_vel_xy_l2": torch.sum(torch.square(parts["base_lin_vel"][:, :2]), dim=1),
        "ang_vel_xy_l2": torch.sum(torch.square(parts["base_ang_vel"][:, :2]), dim=1),
        "feet_slide": feet_slide,
        "joint_deviation_arms": torch.sum(torch.abs(joint_pos[:, p.arm_joint_ids]), dim=1),
        "dof_torques_l2": torch.sum(torch.square(parts["joint_torque"]), dim=1),
        "dof_acc_l2": torch.sum(torch.square(joint_acc), dim=1),
        "action_rate_l2": torch.sum(torch.square(action - last_action), dim=1),
        "dof_vel_l2": torch.sum(torch.square(joint_vel[:, p.body_joint_ids]), dim=1),
        "dof_pos_limits": torch.sum(out_of_limits, dim=1),
    }
