"""Test a trained world model against the simulator, in and out of its training distribution.

For each condition the policy runs one episode in simulation and the world model then has to
predict stretches of it on its own: it reads 32 true states, then predicts the next ``--horizon``
states from the actions alone. The script records how far the prediction drifts from the simulator
and how uncertain the ensemble says it is, so that the two can be compared.

Conditions:

- ``training``: actions sampled from the policy, as when the world model was fitted.
- ``mean``: the deterministic policy.
- ``noise <s>``: the deterministic policy plus Gaussian action noise of standard deviation ``s``.
- ``other policy``: actions sampled from another checkpoint (``--ood_checkpoint``), e.g. an early one.
- ``push <v>``: the deterministic policy, with a velocity kick of up to ``v`` m/s once the robot stands.

Example (on the pod):

    python scripts/rsl_rl/evaluate_world_model.py --task G1-Fall-Recovery-RWM-Fit-v0 --headless \
        --checkpoint logs/rsl_rl/g1_fall_recovery_rwm/<run>/model_600.pt --output eval_world_model.npz
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate a world model against the simulator.")
parser.add_argument("--num_envs", type=int, default=512, help="Robots simulated per condition.")
parser.add_argument("--task", type=str, default="G1-Fall-Recovery-RWM-Fit-v0", help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--horizon", type=int, default=100, help="Steps the world model predicts on its own.")
parser.add_argument("--stride", type=int, default=20, help="Steps between two predictions in one episode.")
parser.add_argument("--action_noise", type=float, nargs="*", default=[0.5, 1.0, 2.0], help="Action noise levels.")
parser.add_argument("--ood_checkpoint", type=str, default=None, help="Another policy checkpoint to roll out.")
parser.add_argument("--push", type=float, nargs="*", default=[1.0, 2.0], help="Velocity kicks to test (m/s).")
parser.add_argument("--push_time", type=float, default=6.0, help="When the kick happens (s).")
parser.add_argument("--long_envs", type=int, default=128, help="Robots whose whole episode is imagined in one go.")
parser.add_argument("--output", type=str, required=True, help="Output .npz path.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import os

import gymnasium as gym
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import g1_fall_recovery.tasks  # noqa: F401
from g1_fall_recovery.tasks.manager_based.g1_fall_recovery_rwm.layout import STATE_SLICES, STATE_UNITS

from rwm_runner import RwmRunner
from world_model_rollout import autoregressive_rollout, evaluate_rollouts, spearman


@torch.inference_mode()
def record_episode(env, act, push: float = 0.0, push_step: int = -1) -> dict[str, torch.Tensor]:
    """Run one episode from a fresh reset and return what the world model observes, as [N, T, D]."""
    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    # the last step of the episode is the time-out reset, which must stay out of the recording
    num_steps = int(env.unwrapped.max_episode_length) - 1
    groups = ("system_state", "system_action", "system_contact")
    record = {key: [obs[key].clone()] for key in groups}
    for step in range(1, num_steps):
        if step == push_step:
            velocity = robot.data.root_vel_w.clone()
            velocity[:, :2] += (2.0 * torch.rand_like(velocity[:, :2]) - 1.0) * push
            robot.write_root_velocity_to_sim(velocity)
        obs, _, dones, _ = env.step(act(obs))
        if dones.any():
            raise RuntimeError(f"{int(dones.sum())} robots were reset at step {step}: the recording would be cut.")
        for key in groups:
            record[key].append(obs[key].clone())
    return {key: torch.stack(value, dim=1) for key, value in record.items()}


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    if not args_cli.checkpoint:
        raise ValueError("Pass the world-model checkpoint with --checkpoint.")
    checkpoint = os.path.abspath(args_cli.checkpoint)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg.load_system_dynamics = True
    agent_cfg.system_dynamics_load_path = None
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = args_cli.device if args_cli.device is not None else agent_cfg.device
    if getattr(env_cfg.events, "upward_assist", None) is not None:
        raise ValueError("This task still has the training assist on: use G1-Fall-Recovery-RWM-Fit-v0.")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device

    print(f"[INFO]: loading the policy and the world model from {checkpoint}")
    runner = RwmRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    infos = runner.load(checkpoint, load_optimizer=False)
    if not infos or "rwm_normalizers" not in infos:
        raise ValueError("This checkpoint has no world-model normalizers: it was not written by scripts/rsl_rl/train.py.")
    policy = runner.alg.policy
    policy.eval()
    model = runner.alg.system_dynamics
    model.eval()
    history = runner.cfg["system_dynamics"]["history_horizon"]
    step_dt = env.unwrapped.step_dt

    def mean_action(obs):
        return policy.act_inference(obs)

    conditions = {"training": (policy.act, 0.0), "mean": (mean_action, 0.0)}
    for scale in args_cli.action_noise:
        conditions[f"noise {scale:g}"] = (
            lambda obs, scale=scale: mean_action(obs) + scale * torch.randn(env.num_envs, env.num_actions, device=device),
            0.0,
        )
    if args_cli.ood_checkpoint:
        other = copy.deepcopy(policy)
        other.load_state_dict(torch.load(args_cli.ood_checkpoint, weights_only=False, map_location=device)["model_state_dict"])
        other.eval()
        conditions["other policy"] = (other.act, 0.0)
    for push in args_cli.push:
        conditions[f"push {push:g}"] = (mean_action, push)

    state_scale = (runner.state_normalizer._std + runner.state_normalizer.eps).flatten()
    output = {
        "conditions": np.array(list(conditions)),
        "terms": np.array(list(STATE_SLICES)),
        "units": np.array([STATE_UNITS[name] for name in STATE_SLICES]),
        "history": np.int32(history),
        "horizon": np.int32(args_cli.horizon),
        "dt": np.float32(step_dt),
        "push_time": np.float32(args_cli.push_time),
        "ensemble_size": np.int32(runner.cfg["system_dynamics"]["ensemble_size"]),
    }
    print(f"\n{'condition':<14}{'error @1':>10}{'@10':>8}{'@50':>8}{'@' + str(args_cli.horizon):>8}{'epistemic':>11}{'spearman':>10}")
    for name, (act, push) in conditions.items():
        record = record_episode(env, act, push, push_step=int(round(args_cli.push_time / step_dt)))
        with torch.inference_mode():
            states = runner.state_normalizer(record["system_state"])
            actions = runner.action_normalizer(record["system_action"])
            result = evaluate_rollouts(
                model,
                states,
                actions,
                history=history,
                horizon=args_cli.horizon,
                stride=args_cli.stride,
                state_std=state_scale,
                term_slices=STATE_SLICES,
                contacts=record["system_contact"],
            )
        error, epistemic = result["error"], result["epistemic"]
        # does a more uncertain prediction also turn out more wrong, one value per prediction?
        rank = spearman(epistemic.mean(dim=1), error.mean(dim=1))
        at = [0, min(9, args_cli.horizon - 1), min(49, args_cli.horizon - 1), args_cli.horizon - 1]
        print(
            f"{name:<14}" + "".join(f"{error[:, i].mean().item():>{w}.3f}" for i, w in zip(at, (10, 8, 8, 8)))
            + f"{epistemic.mean().item():>11.3f}{rank:>10.2f}"
        )
        key = name.replace(" ", "_")
        for field, value in result.items():
            output[f"{key}/{field}"] = value.cpu().numpy()
        output[f"{key}/spearman"] = np.float32(rank)
        # one long prediction per robot: the model reads the start of the episode, then imagines all the rest
        with torch.inference_mode():
            n = min(args_cli.long_envs, env.num_envs)
            long = autoregressive_rollout(model, states[:n], actions[:n], history)
            predicted = runner.state_normalizer.inverse(long["prediction"])
            simulated = record["system_state"][:n, history:]
            output[f"{key}/long_error"] = (long["prediction"] - states[:n, history:]).abs().mean(dim=-1).cpu().numpy()
            output[f"{key}/long_epistemic"] = long["epistemic"].cpu().numpy()
            for label, index in (("height", STATE_SLICES["base_height"].start), ("gravity_z", STATE_SLICES["projected_gravity"].start + 2)):
                output[f"{key}/long_sim_{label}"] = simulated[:, :, index].cpu().numpy()
                output[f"{key}/long_pred_{label}"] = predicted[:, :, index].cpu().numpy()
        # the pelvis height of the simulated episodes, to see what each condition does to the robot
        height = record["system_state"][:, :, STATE_SLICES["base_height"]].squeeze(-1)
        output[f"{key}/sim_height_mean"] = height.mean(dim=0).cpu().numpy()

    np.savez_compressed(args_cli.output, **output)
    print(f"\n[INFO]: errors are mean absolute errors in normalized units; saved to {args_cli.output}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
