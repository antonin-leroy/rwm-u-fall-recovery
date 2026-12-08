"""Checks of the world-model code that need no simulator.

    python -m pytest tests -q

Needs PyTorch and ``rsl_rl_rwm`` (legacy branch). The simulator side (observation terms,
environment configurations) is not covered here and can only be checked inside Isaac Lab.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl"))

from fake_env import FakeEnv, layout, load_task_module, runner_cfg  # noqa: E402

from rsl_rl.runners import MBPOOnPolicyRunner  # noqa: E402
from rsl_rl.storage.replay_buffer import ReplayBuffer  # noqa: E402
from rwm_runner import NORMALIZERS_KEY, RwmRunner  # noqa: E402
from world_model_rollout import autoregressive_rollout, evaluate_rollouts, make_windows, spearman  # noqa: E402

imagination = load_task_module("imagination")


def test_layout_sizes():
    assert layout.STATE_DIM == 123
    assert layout.POLICY_DIM == 106
    assert len(layout.state_std_floor()) == layout.STATE_DIM
    covered = sorted(i for ids in layout.state_plot_groups().values() for i in ids)
    assert covered == list(range(layout.STATE_DIM))


def test_upstream_runner_stops_without_imagination(tmp_path):
    """Documents why RwmRunner exists: the upstream runner cannot fit a world model alone."""
    runner = MBPOOnPolicyRunner(FakeEnv(), runner_cfg(), log_dir=str(tmp_path), device="cpu")
    with pytest.raises(AttributeError, match="imagination_infos"):
        runner.learn(num_learning_iterations=2)


def test_pretrain_calibrate_save_load(tmp_path):
    env = FakeEnv()
    runner = RwmRunner(env, runner_cfg(), log_dir=str(tmp_path / "run"), device="cpu")
    stats = runner.calibrate_normalizers(
        20, torch.tensor(layout.state_std_floor()), torch.full((layout.NUM_ACTIONS,), layout.ACTION_STD_FLOOR)
    )
    assert stats["system_state_mean"].shape == (layout.STATE_DIM,)
    assert bool((stats["system_state_std"] >= torch.tensor(layout.state_std_floor())).all())
    assert torch.allclose(runner.state_normalizer._std.flatten(), stats["system_state_std"])

    runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
    checkpoint = tmp_path / "run" / "model_3.pt"
    assert checkpoint.exists()
    saved = torch.load(checkpoint, weights_only=False)
    assert NORMALIZERS_KEY in saved["infos"] and "system_dynamics_state_dict" in saved

    # a fresh runner picks the world model and its normalizers back up from the checkpoint
    cfg = runner_cfg()
    cfg["load_system_dynamics"] = True
    other = RwmRunner(FakeEnv(seed=1), cfg, log_dir=None, device="cpu")
    assert not torch.allclose(other.state_normalizer._std, runner.state_normalizer._std)
    other.load(str(checkpoint), load_optimizer=False)
    assert torch.allclose(other.state_normalizer._std, runner.state_normalizer._std)
    assert torch.allclose(other.state_normalizer._mean, runner.state_normalizer._mean)
    for a, b in zip(other.alg.system_dynamics.parameters(), runner.alg.system_dynamics.parameters()):
        assert torch.equal(a, b)


def test_fit_keeps_the_policy_frozen(tmp_path):
    """With a warm-up longer than the run, only the world model changes."""
    runner = RwmRunner(FakeEnv(), runner_cfg(warmup=10**9), log_dir=str(tmp_path), device="cpu")
    policy_before = copy.deepcopy(runner.alg.policy.state_dict())
    dynamics_before = copy.deepcopy(runner.alg.system_dynamics.state_dict())
    runner.learn(num_learning_iterations=3)
    for key, value in runner.alg.policy.state_dict().items():
        assert torch.equal(value, policy_before[key]), key
    changed = [k for k, v in runner.alg.system_dynamics.state_dict().items() if not torch.equal(v, dynamics_before[k])]
    assert changed


def test_policy_checkpoint_without_world_model_loads(tmp_path):
    """A plain PPO checkpoint (policy only) must load into the world-model runner."""
    runner = RwmRunner(FakeEnv(), runner_cfg(), log_dir=None, device="cpu")
    path = tmp_path / "ppo.pt"
    torch.save({"model_state_dict": runner.alg.policy.state_dict(), "iter": 2999, "infos": None}, path)
    other = RwmRunner(FakeEnv(), runner_cfg(), log_dir=None, device="cpu")
    other.load(str(path), load_optimizer=False)
    assert other.current_learning_iteration == 2999


def test_episode_end_flag_keeps_windows_inside_an_episode():
    """The replay buffer never samples a window that runs across a flagged state."""
    num_envs, episode, length = 3, 20, 8
    buffer = ReplayBuffer([1, 1, 0, 0, 1], 60, "cpu")
    for step in range(60):
        in_episode = step % episode
        value = torch.full((num_envs, 1, 1), float(step // episode))  # the episode index, as the "state"
        flag = torch.full((num_envs, 1, 1), float(in_episode == episode - 1))
        buffer.insert([value, value, None, None, flag])
    states = next(buffer.mini_batch_generator(length, 1, 2000))[0]
    assert bool((states.min(dim=1)[0] == states.max(dim=1)[0]).all())


def test_rollout_matches_the_training_alignment():
    """One open-loop step must be the prediction the training loss is computed on."""
    torch.manual_seed(0)
    runner = RwmRunner(FakeEnv(), runner_cfg(ensemble_size=3), log_dir=None, device="cpu")
    model, history = runner.alg.system_dynamics, 8
    states = torch.randn(5, history + 3, layout.STATE_DIM)
    actions = torch.randn(5, history + 3, layout.NUM_ACTIONS)
    out = autoregressive_rollout(model, states, actions, history)
    assert out["prediction"].shape == (5, 3, layout.STATE_DIM)
    assert out["contact_logits"].shape == (5, 3, layout.NUM_FEET)
    assert bool((out["epistemic"] > 0).all())

    model.reset()
    with torch.inference_mode():
        expected, *_ = model.forward(states[:, :history], actions[:, 1 : history + 1])
        second, *_ = model.forward(expected.unsqueeze(1), actions[:, history + 1 : history + 2])
    model.reset()
    assert torch.allclose(out["prediction"][:, 0], expected, atol=1e-6)
    assert torch.allclose(out["prediction"][:, 1], second, atol=1e-6)


def test_evaluate_rollouts_shapes_and_spearman():
    runner = RwmRunner(FakeEnv(), runner_cfg(), log_dir=None, device="cpu")
    states = torch.randn(4, 50, layout.STATE_DIM)
    actions = torch.randn(4, 50, layout.NUM_ACTIONS)
    contacts = (torch.rand(4, 50, layout.NUM_FEET) > 0.5).float()
    result = evaluate_rollouts(
        runner.alg.system_dynamics, states, actions, history=8, horizon=12, stride=10,
        state_std=torch.ones(layout.STATE_DIM), term_slices=layout.STATE_SLICES, contacts=contacts, batch_size=7,
    )
    windows = 4 * len(range(0, 50 - 20 + 1, 10))
    assert result["error"].shape == (windows, 12)
    assert result["epistemic"].shape == (windows, 12)
    assert result["term_error"].shape == (len(layout.STATE_SLICES), 12)
    assert result["contact_accuracy"].shape == (12,)
    assert int(result["start"].min()) == 8
    assert make_windows(states, 20, 10)[0].shape == (windows, 20, layout.STATE_DIM)

    x = torch.arange(100.0)
    assert spearman(x, x**3) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)


def _reward_params(**overrides):
    params = dict(
        step_dt=0.02, target_height=0.74, stand_up_height_std=0.5, stand_up_upright_std=1.0, track_height_std=0.5,
        upright_std=1.0, arm_joint_ids=torch.tensor([3, 4]), body_joint_ids=torch.arange(layout.NUM_ACTIONS),
        soft_joint_pos_limits_rel=torch.tensor([[-1.0, 1.0]]).repeat(layout.NUM_JOINTS, 1),
    )
    params.update(overrides)
    return imagination.RewardParams(**params)


def test_imagined_rewards_match_the_task_formulas():
    state = torch.zeros(2, layout.STATE_DIM)
    # robot 0 stands perfectly, robot 1 lies on its side 0.5 m below the target
    state[:, layout.STATE_SLICES["projected_gravity"]] = torch.tensor([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    state[:, layout.STATE_SLICES["base_height"]] = torch.tensor([[0.74], [0.24]])
    state[1, layout.STATE_SLICES["base_lin_vel"]] = torch.tensor([3.0, 4.0, 9.0])
    state[1, layout.STATE_SLICES["joint_pos"].start + 3] = -0.5  # an arm joint, inside the limits
    state[1, layout.STATE_SLICES["joint_pos"].start + 0] = 1.25  # a body joint, 0.25 rad past its limit
    state[1, layout.STATE_SLICES["joint_vel"]] = 1.0
    state[1, layout.STATE_SLICES["joint_torque"]] = 2.0
    state[1, layout.STATE_SLICES["feet_speed"]] = torch.tensor([0.5, 2.0])
    parts = imagination.split_state(state)
    action, last_action = torch.ones(2, layout.NUM_ACTIONS), torch.zeros(2, layout.NUM_ACTIONS)
    terms = imagination.reward_terms(
        parts, torch.zeros(2, layout.NUM_JOINTS), torch.tensor([True, True]), last_action, action,
        torch.tensor([[1.0, 1.0], [1.0, 0.0]]), _reward_params(),
    )
    exp = torch.exp
    assert terms["stand_up_exp"][0] == pytest.approx(1.0)
    assert terms["stand_up_exp"][1] == pytest.approx(float(exp(torch.tensor(-0.25 / 0.25 - 1.0))))
    assert terms["track_height"][1] == pytest.approx(float(exp(torch.tensor(-1.0))))
    assert terms["upright_exp"][1] == pytest.approx(float(exp(torch.tensor(-1.0))))
    assert terms["base_lin_vel_xy_l2"][1] == pytest.approx(25.0)
    assert terms["feet_slide"][1] == pytest.approx(0.5)  # only the foot in contact counts
    assert terms["joint_deviation_arms"][1] == pytest.approx(0.5)
    assert terms["dof_torques_l2"][1] == pytest.approx(4.0 * layout.NUM_JOINTS)
    assert terms["dof_acc_l2"][1] == pytest.approx((1.0 / 0.02) ** 2 * layout.NUM_JOINTS)
    assert terms["action_rate_l2"][1] == pytest.approx(float(layout.NUM_ACTIONS))
    assert terms["dof_vel_l2"][1] == pytest.approx(float(layout.NUM_ACTIONS))
    assert terms["dof_pos_limits"][1] == pytest.approx(0.25)
    assert all(float(value[0]) == 0.0 for name, value in terms.items()
               if name in ("base_lin_vel_xy_l2", "dof_torques_l2", "dof_acc_l2", "dof_vel_l2", "dof_pos_limits"))

    # without a previous velocity the acceleration term is skipped
    first = imagination.reward_terms(
        parts, torch.zeros(2, layout.NUM_JOINTS), torch.tensor([False, False]), last_action, action, None,
        _reward_params(),
    )
    assert float(first["dof_acc_l2"][1]) == 0.0 and float(first["feet_slide"][1]) == 0.0


def test_imagined_policy_observation_layout():
    state = torch.arange(float(layout.STATE_DIM)).repeat(2, 1)
    last_action = -torch.ones(2, layout.NUM_ACTIONS)
    obs = imagination.policy_observation(state, last_action, noise=False)
    assert obs.shape == (2, layout.POLICY_DIM)
    for name, sl in layout.POLICY_SLICES.items():
        expected = last_action if name == "actions" else state[:, layout.STATE_SLICES[name]]
        assert torch.equal(obs[:, sl], expected), name
    noisy = imagination.policy_observation(state, last_action, noise=True)
    assert float((noisy - obs)[:, layout.POLICY_SLICES["joint_vel"]].abs().max()) <= 1.5
    assert torch.equal(noisy[:, layout.POLICY_SLICES["actions"]], last_action)
