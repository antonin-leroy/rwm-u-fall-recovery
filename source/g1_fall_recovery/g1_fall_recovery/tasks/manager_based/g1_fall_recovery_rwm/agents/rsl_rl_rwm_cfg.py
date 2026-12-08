"""Runner configurations for learning a robotic world model on the G1 fall recovery task.

The PPO settings are those of ``g1_fall_recovery``. The world-model settings follow the ANYmal D
reference of ``robotic_world_model`` (legacy branch), with an ensemble of five heads (RWM-U).
"""

from isaaclab.utils import configclass

from ...g1_fall_recovery.agents.rsl_rl_ppo_cfg import PPORunnerCfg
from ..layout import ACTION_STD_FLOOR, NUM_ACTIONS, STATE_DIM, state_plot_groups, state_std_floor
from .rwm_cfg_types import RwmImaginationCfg, RwmNormalizerCfg, RwmPpoAlgorithmCfg, RwmSystemDynamicsCfg


@configclass
class G1FallRecoveryRwmPretrainRunnerCfg(PPORunnerCfg):
    """PPO from scratch in simulation; the world model is fitted to the experience of the run."""

    class_name: str = "MBPOOnPolicyRunner"
    experiment_name = "g1_fall_recovery_rwm"
    run_name = "pretrain"
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}

    system_dynamics = RwmSystemDynamicsCfg(
        # five prediction heads on a shared GRU: their disagreement is the epistemic uncertainty
        ensemble_size=5,
        history_horizon=32,
        architecture_config={
            "type": "rnn",
            "rnn_type": "gru",
            "rnn_num_layers": 2,
            "rnn_hidden_size": 256,
            "state_mean_shape": [128],
            "state_logstd_shape": [128],
            "extension_shape": [128],
            "contact_shape": [128],
            "termination_shape": [128],
        },
        freeze_auxiliary=False,
    )
    imagination = RwmImaginationCfg(
        num_envs=0,
        num_steps_per_env=0,
        max_episode_length=0,
        command_resample_interval_range=None,
        uncertainty_penalty_weight=-0.0,
        # placeholders of the right size: the training script measures the real values on a short
        # rollout and stores them in every checkpoint (see normalizer_calibration_steps)
        state_normalizer=RwmNormalizerCfg(mean=[0.0] * STATE_DIM, std=[1.0] * STATE_DIM),
        action_normalizer=RwmNormalizerCfg(mean=[0.0] * NUM_ACTIONS, std=[1.0] * NUM_ACTIONS),
    )
    algorithm = RwmPpoAlgorithmCfg(
        # -- PPO, as in g1_fall_recovery
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.015,
        num_learning_epochs=5,
        num_mini_batches=4,
        policy_learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # -- world model
        system_dynamics_learning_rate=1.0e-3,
        system_dynamics_weight_decay=0.0,
        # trained on its own predictions for 8 steps after 32 steps of history
        system_dynamics_forecast_horizon=8,
        system_dynamics_loss_weights={
            "state": 1.0,
            "sequence": 1.0,
            "bound": 1.0,
            "kl": 0.1,
            "extension": 1.0,
            "contact": 1.0,
            "termination": 1.0,
        },
        system_dynamics_num_mini_batches=20,
        # 2000 windows per head is what fits 24 GB with five heads and a 37-joint robot
        system_dynamics_mini_batch_size=2000,
        # steps kept per environment: two full episodes
        system_dynamics_replay_buffer_size=1000,
        system_dynamics_num_eval_trajectories=100,
        system_dynamics_len_eval_trajectory=400,
        system_dynamics_eval_traj_noise_scale=[0.1, 0.2, 0.4, 0.5, 0.8],
    )
    load_system_dynamics = False
    system_dynamics_load_path = None
    system_dynamics_warmup_iterations = 0
    system_dynamics_num_visualizations = 4
    system_dynamics_state_idx_dict = state_plot_groups()
    pca_obs_buf_size = 10000

    # read by scripts/rsl_rl/train.py, not by the runner
    normalizer_calibration_steps = 250
    """Environment steps used to measure the mean and scale of the state and the action."""
    normalizer_state_std_floor = state_std_floor()
    normalizer_action_std_floor = [ACTION_STD_FLOOR] * NUM_ACTIONS


@configclass
class G1FallRecoveryRwmFitRunnerCfg(G1FallRecoveryRwmPretrainRunnerCfg):
    """Fit a world model to an already trained policy, which stays frozen.

    Pass the policy with ``--checkpoint``. The policy only starts updating after the warm-up, and
    the warm-up is longer than any run, so all the run does is collect rollouts of the stochastic
    policy and train the world model on them.
    """

    run_name = "fit"
    resume = True
    max_iterations = 600
    system_dynamics_warmup_iterations = 1_000_000_000


@configclass
class G1FallRecoveryRwmImagineRunnerCfg(G1FallRecoveryRwmPretrainRunnerCfg):
    """Continue a policy mostly on imagined rollouts, penalized by the ensemble disagreement.

    Pass the policy with ``--checkpoint`` and the world model with ``--system_dynamics_load_path``.
    Not run yet: treat the imagination settings as a starting point.
    """

    run_name = "imagine"
    resume = True
    load_system_dynamics = True
    # iterations spent filling the replay buffer from the few simulated robots before imagining
    system_dynamics_warmup_iterations = 50

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 1000
        self.imagination.num_envs = 4096
        self.imagination.num_steps_per_env = 24
        self.imagination.max_episode_length = 256
        # reward penalty per unit of ensemble disagreement; set it from the disagreement measured
        # by evaluate_world_model.py (upstream v2.0 uses -0.02 for ANYmal D and -0.001 for G1)
        self.imagination.uncertainty_penalty_weight = -0.02
