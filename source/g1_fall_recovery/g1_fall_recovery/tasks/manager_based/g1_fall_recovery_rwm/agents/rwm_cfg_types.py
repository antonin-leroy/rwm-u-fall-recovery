"""Typed configuration of the model-based runner of ``rsl_rl_rwm`` (legacy branch).

The field names are the keyword arguments ``MBPOOnPolicyRunner``, ``MBPOPPO`` and
``SystemDynamicsEnsemble`` read; ``robotic_world_model`` defines the same configuration in
``mbrl.rl.rsl_rl``. Declaring it here keeps the world-model tasks independent of that extension.
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass


@configclass
class RwmSystemDynamicsCfg:
    """The world model: a recurrent base shared by an ensemble of prediction heads."""

    ensemble_size: int = MISSING
    """Number of prediction heads. More than one gives an epistemic uncertainty (RWM-U)."""
    history_horizon: int = MISSING
    """True states the model reads before it predicts."""
    architecture_config: dict = MISSING
    """Recurrent base and head sizes."""
    freeze_auxiliary: bool = MISSING
    """Whether the contact and termination heads stop training."""


@configclass
class RwmNormalizerCfg:
    """Fixed mean and scale of a normalizer."""

    mean: list[float] = MISSING
    std: list[float] = MISSING


@configclass
class RwmImaginationCfg:
    """Rollouts of the policy inside the world model."""

    num_envs: int = MISSING
    """Imagined robots. Zero turns imagination off."""
    num_steps_per_env: int = MISSING
    """Imagined steps per robot and iteration."""
    max_episode_length: int = MISSING
    """Steps after which an imagined episode restarts from a recorded state."""
    command_resample_interval_range: list[float] | None = MISSING
    """Steps between two imagined commands. None for a task without commands."""
    uncertainty_penalty_weight: float = MISSING
    """Weight of the ensemble disagreement in the imagined reward (negative penalizes)."""
    state_normalizer: RwmNormalizerCfg = MISSING
    action_normalizer: RwmNormalizerCfg = MISSING


@configclass
class RwmPpoAlgorithmCfg:
    """PPO on simulated and imagined rollouts, with the training of the world model."""

    class_name: str = "MBPOPPO"
    value_loss_coef: float = MISSING
    use_clipped_value_loss: bool = MISSING
    clip_param: float = MISSING
    entropy_coef: float = MISSING
    num_learning_epochs: int = MISSING
    num_mini_batches: int = MISSING
    policy_learning_rate: float = MISSING
    schedule: str = MISSING
    gamma: float = MISSING
    lam: float = MISSING
    desired_kl: float = MISSING
    max_grad_norm: float = MISSING
    system_dynamics_learning_rate: float = MISSING
    system_dynamics_weight_decay: float = MISSING
    system_dynamics_forecast_horizon: int = MISSING
    """Steps the model predicts on its own outputs in its training loss."""
    system_dynamics_loss_weights: dict[str, float] = MISSING
    system_dynamics_num_mini_batches: int = MISSING
    """World-model updates per iteration."""
    system_dynamics_mini_batch_size: int = MISSING
    """Training windows per update and per head."""
    system_dynamics_replay_buffer_size: int = MISSING
    """Steps kept per simulated robot."""
    system_dynamics_num_eval_trajectories: int = MISSING
    system_dynamics_len_eval_trajectory: int = MISSING
    system_dynamics_eval_traj_noise_scale: list[float] = MISSING
