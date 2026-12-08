"""G1 fall recovery environments for learning a robotic world model (RWM / RWM-U).

Training needs the ``rsl_rl_rwm`` fork of RSL-RL (legacy branch); ``scripts/setup_rwm.sh`` installs
it. The imagination task also needs the ``mbrl`` extension of ``robotic_world_model`` and is only
registered when that extension is installed.
"""

import importlib.util

import gymnasium as gym

_AGENTS = f"{__name__}.agents.rsl_rl_rwm_cfg"

gym.register(
    id="G1-Fall-Recovery-RWM-Pretrain-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1FallRecoveryRwmEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:G1FallRecoveryRwmPretrainRunnerCfg",
    },
)

gym.register(
    id="G1-Fall-Recovery-RWM-Fit-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1FallRecoveryRwmFitEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:G1FallRecoveryRwmFitRunnerCfg",
    },
)

if importlib.util.find_spec("mbrl") is not None:
    gym.register(
        id="G1-Fall-Recovery-RWM-Imagine-v0",
        entry_point=f"{__name__}.envs:G1FallRecoveryMBRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:G1FallRecoveryRwmImagineEnvCfg",
            "rsl_rl_cfg_entry_point": f"{_AGENTS}:G1FallRecoveryRwmImagineRunnerCfg",
        },
    )
