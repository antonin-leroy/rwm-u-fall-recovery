"""Observation terms for the state and the labels of the world model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def base_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Height of the pelvis above its environment origin, shape [num_envs, 1].

    The ground is a plane at the origin height, so this is the quantity ``stand_up_exp`` and
    ``track_height`` compare to their target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return (asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]).unsqueeze(-1)


def body_planar_speed(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Horizontal speed of the selected bodies in the world frame, shape [num_envs, num_bodies]."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)


def body_contact(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Contact flag of the selected bodies as 0 or 1, shape [num_envs, num_bodies].

    Same test as the ``feet_slide`` reward: a body is in contact when its net contact force
    exceeded the threshold at any physics step of the sensor history.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    return (torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > threshold).float()


def episode_end(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Flag of the last state before the time-out reset, shape [num_envs, 1].

    The replay buffer of the world model treats this group as the end of a sequence: a training
    window may end on a flagged state but never continue past it. Without the flag about 8 % of the
    windows would run across a reset, where the robot jumps from standing to a new fallen pose.
    """
    episode_length = getattr(env, "episode_length_buf", None)
    if episode_length is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return (episode_length >= env.max_episode_length - 1).float().unsqueeze(-1)
