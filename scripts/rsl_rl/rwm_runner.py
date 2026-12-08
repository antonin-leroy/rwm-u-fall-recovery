"""Runner for learning a robotic world model, on top of ``MBPOOnPolicyRunner`` of ``rsl_rl_rwm``.

It adds two things to the upstream runner:

- The state and action normalizers can be measured on a short rollout instead of being typed into
  the configuration, and they are saved in every checkpoint next to the world model they belong to.
- ``imagination_infos`` exists even when nothing is imagined. Upstream clears it at every iteration
  but only creates it when imagination is on, which stops a world-model-only run after one iteration.
"""

from __future__ import annotations

import torch

from rsl_rl.runners import MBPOOnPolicyRunner

NORMALIZERS_KEY = "rwm_normalizers"


def set_normalizer(normalizer, mean: torch.Tensor, std: torch.Tensor) -> None:
    """Load a fixed mean and standard deviation into an ``EmpiricalNormalization`` module."""
    device = normalizer._mean.device
    mean = mean.to(device).reshape(1, -1)
    std = std.to(device).reshape(1, -1)
    normalizer.load_state_dict(
        {"_mean": mean, "_std": std, "_var": torch.square(std), "count": torch.tensor(0, dtype=torch.long)}
    )


class RwmRunner(MBPOOnPolicyRunner):
    """World-model runner with measured normalizers that travel with the checkpoints."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self.imagination_infos = []

    @torch.inference_mode()
    def calibrate_normalizers(
        self, num_steps: int, state_std_floor: torch.Tensor, action_std_floor: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Measure the normalizers on a rollout of the current stochastic policy.

        Args:
            num_steps: Environment steps of the rollout.
            state_std_floor: Smallest scale allowed for each state dimension.
            action_std_floor: Smallest scale allowed for each action dimension.

        Returns:
            The measured means and scales.
        """
        obs = self.env.get_observations().to(self.device)
        sums = {key: torch.zeros_like(obs[key][0], dtype=torch.float64) for key in ("system_state", "system_action")}
        squares = {key: torch.zeros_like(value) for key, value in sums.items()}
        count = 0
        for _ in range(num_steps):
            actions = self.alg.policy.act(obs)
            obs, _, dones, _ = self.env.step(actions.to(self.env.device))
            obs, dones = obs.to(self.device), dones.to(self.device)
            self.alg.policy.reset(dones)
            for key in sums:
                value = obs[key].double()
                sums[key] += value.sum(dim=0)
                squares[key] += torch.square(value).sum(dim=0)
            count += obs.batch_size[0]

        stats = {}
        for key, floor in (("system_state", state_std_floor), ("system_action", action_std_floor)):
            mean = sums[key] / count
            std = torch.sqrt(torch.clamp(squares[key] / count - torch.square(mean), min=0.0))
            stats[f"{key}_mean"] = mean.float()
            stats[f"{key}_std"] = torch.maximum(std.float(), floor.to(self.device))
        set_normalizer(self.state_normalizer, stats["system_state_mean"], stats["system_state_std"])
        set_normalizer(self.action_normalizer, stats["system_action_mean"], stats["system_action_std"])
        return stats

    def normalizer_state(self) -> dict[str, torch.Tensor]:
        return {
            "system_state_mean": self.state_normalizer._mean.detach().flatten().cpu(),
            "system_state_std": self.state_normalizer._std.detach().flatten().cpu(),
            "system_action_mean": self.action_normalizer._mean.detach().flatten().cpu(),
            "system_action_std": self.action_normalizer._std.detach().flatten().cpu(),
        }

    def save(self, path: str, infos=None):
        infos = dict(infos) if infos else {}
        infos[NORMALIZERS_KEY] = self.normalizer_state()
        super().save(path, infos)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        infos = super().load(path, load_optimizer, map_location)
        # the normalizers belong to the world model, which may come from another file than the policy
        if self.cfg["load_system_dynamics"]:
            dynamics_path = self.cfg["system_dynamics_load_path"] or path
            dynamics_infos = infos
            if dynamics_path != path:
                dynamics_infos = torch.load(dynamics_path, weights_only=False, map_location="cpu").get("infos")
            if dynamics_infos and NORMALIZERS_KEY in dynamics_infos:
                stats = dynamics_infos[NORMALIZERS_KEY]
                set_normalizer(self.state_normalizer, stats["system_state_mean"], stats["system_state_std"])
                set_normalizer(self.action_normalizer, stats["system_action_mean"], stats["system_action_std"])
                print(f"[INFO]: normalizers of the world model loaded from {dynamics_path}")
            else:
                print(f"[INFO]: {dynamics_path} holds no normalizers, keeping those of the configuration")
        return infos
