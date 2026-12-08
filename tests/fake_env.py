"""A stand-in for the simulator, to run the world-model code without Isaac Lab.

It produces the same observation groups and sizes as the G1 fall recovery world-model task, from a
small random linear system. Nothing about it is physical: it only checks that the pieces fit.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
TASK_DIR = REPO / "source/g1_fall_recovery/g1_fall_recovery/tasks/manager_based/g1_fall_recovery_rwm"


def load_task_module(name: str):
    """Import a pure-PyTorch module of the task package without importing Isaac Lab."""
    if "rwm_task" not in sys.modules:
        package = types.ModuleType("rwm_task")
        package.__path__ = [str(TASK_DIR)]
        sys.modules["rwm_task"] = package
    return importlib.import_module(f"rwm_task.{name}")


layout = load_task_module("layout")


class FakeEnv:
    """Vectorized environment with the interface the RSL-RL runners use."""

    def __init__(self, num_envs: int = 16, episode_length: int = 60, device: str = "cpu", seed: int = 0):
        self.num_envs = num_envs
        self.num_actions = layout.NUM_ACTIONS
        self.max_episode_length = episode_length
        self.device = device
        self.cfg = {}
        self.unwrapped = self
        self.step_dt = 0.02
        generator = torch.Generator().manual_seed(seed)
        # a stable linear system: the next state is a contraction of the state plus the action
        self._a = 0.9 * torch.eye(layout.STATE_DIM) + 0.01 * torch.randn(
            layout.STATE_DIM, layout.STATE_DIM, generator=generator
        )
        self._b = 0.1 * torch.randn(layout.NUM_ACTIONS, layout.STATE_DIM, generator=generator)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self._state = torch.randn(num_envs, layout.STATE_DIM)
        self._last_action = torch.zeros(num_envs, self.num_actions)

    def _observations(self) -> TensorDict:
        policy = torch.cat(
            [self._state[:, layout.STATE_SLICES[name]] for name in layout.POLICY_NOISE] + [self._last_action], dim=1
        )
        return TensorDict(
            {
                "policy": policy,
                "system_state": self._state.clone(),
                "system_action": self._last_action.clone(),
                "system_contact": (self._state[:, : layout.NUM_FEET] > 0).float(),
                "system_termination": (self.episode_length_buf >= self.max_episode_length - 1).float().unsqueeze(-1),
            },
            batch_size=[self.num_envs],
        )

    def get_observations(self) -> TensorDict:
        return self._observations()

    def reset(self):
        self.episode_length_buf[:] = 0
        self._state = torch.randn(self.num_envs, layout.STATE_DIM)
        self._last_action[:] = 0.0
        return self._observations(), {}

    def step(self, actions: torch.Tensor):
        actions = actions.detach().clamp(-5.0, 5.0)
        self._state = self._state @ self._a + actions @ self._b + 0.01 * torch.randn_like(self._state)
        self._last_action = actions.clone()
        self.episode_length_buf += 1
        time_outs = self.episode_length_buf >= self.max_episode_length
        rewards = -self._state.abs().mean(dim=1)
        if time_outs.any():
            ids = time_outs.nonzero().squeeze(-1)
            self._state[ids] = torch.randn(len(ids), layout.STATE_DIM)
            self._last_action[ids] = 0.0
            self.episode_length_buf[ids] = 0
        return self._observations(), rewards, time_outs.long(), {"time_outs": time_outs}


def runner_cfg(ensemble_size: int = 3, warmup: int = 0, imagination_envs: int = 0) -> dict:
    """What ``G1FallRecoveryRwmPretrainRunnerCfg.to_dict()`` hands to the runner, scaled down."""
    return {
        "num_steps_per_env": 8,
        "save_interval": 2,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 1.0,
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
            "actor_hidden_dims": [32],
            "critic_hidden_dims": [32],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "MBPOPPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.015,
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
            "policy_learning_rate": 1.0e-3,
            "system_dynamics_learning_rate": 1.0e-3,
            "system_dynamics_weight_decay": 0.0,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "system_dynamics_forecast_horizon": 4,
            "system_dynamics_loss_weights": {
                "state": 1.0, "sequence": 1.0, "bound": 1.0, "kl": 0.1,
                "extension": 1.0, "contact": 1.0, "termination": 1.0,
            },
            "system_dynamics_num_mini_batches": 2,
            "system_dynamics_mini_batch_size": 32,
            "system_dynamics_replay_buffer_size": 120,
            "system_dynamics_num_eval_trajectories": 4,
            "system_dynamics_len_eval_trajectory": 40,
            "system_dynamics_eval_traj_noise_scale": [0.1],
        },
        "system_dynamics": {
            "ensemble_size": ensemble_size,
            "history_horizon": 8,
            "architecture_config": {
                "type": "rnn", "rnn_type": "gru", "rnn_num_layers": 1, "rnn_hidden_size": 32,
                "state_mean_shape": [16], "state_logstd_shape": [16], "extension_shape": [16],
                "contact_shape": [16], "termination_shape": [16],
            },
            "freeze_auxiliary": False,
        },
        "imagination": {
            "num_envs": imagination_envs,
            "num_steps_per_env": 8 if imagination_envs else 0,
            "max_episode_length": 16 if imagination_envs else 0,
            "command_resample_interval_range": None,
            "uncertainty_penalty_weight": -0.02,
            "state_normalizer": {"mean": [0.0] * layout.STATE_DIM, "std": [1.0] * layout.STATE_DIM},
            "action_normalizer": {"mean": [0.0] * layout.NUM_ACTIONS, "std": [1.0] * layout.NUM_ACTIONS},
        },
        "load_system_dynamics": False,
        "system_dynamics_load_path": None,
        "system_dynamics_warmup_iterations": warmup,
        "system_dynamics_num_visualizations": 2,
        "system_dynamics_state_idx_dict": layout.state_plot_groups(),
        "pca_obs_buf_size": 100,
    }
