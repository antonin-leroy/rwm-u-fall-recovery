"""Fall recovery environment that can also be stepped in imagination by a world model.

``ManagerBasedMBRLEnv`` (from ``robotic_world_model``) owns the imagined rollout loop. This class
tells it how to read a predicted state: which part is the policy observation and what each reward
term is worth. The arithmetic lives in ``imagination.py``, which has no simulator dependency.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mbrl.mbrl.envs import ManagerBasedMBRLEnv

from ..g1_fall_recovery.g1_fall_recovery_env_cfg import BODY_JOINTS
from .imagination import RewardParams, policy_observation, reward_terms, split_state
from .layout import NUM_ACTIONS, NUM_FEET, NUM_JOINTS, STATE_DIM, STATE_SLICES

ARM_JOINTS = [".*_shoulder_.*", ".*_elbow_.*"]


class G1FallRecoveryMBRLEnv(ManagerBasedMBRLEnv):
    """G1 fall recovery with imagined rollouts."""

    def _init_additional_attributes(self):
        robot = self.scene["robot"]
        dims = self.observation_manager.group_obs_dim
        if robot.num_joints != NUM_JOINTS or dims["system_state"][0] != STATE_DIM:
            raise RuntimeError(
                f"The state layout expects {NUM_JOINTS} joints and a state of {STATE_DIM} values, but the"
                f" environment has {robot.num_joints} joints and a state of {dims['system_state'][0]} values."
                " Update layout.py."
            )
        if dims["system_action"][0] != NUM_ACTIONS or dims["system_contact"][0] != NUM_FEET:
            raise RuntimeError("The action or contact size does not match layout.py.")

        rewards = self.cfg.rewards
        default_joint_pos = robot.data.default_joint_pos[0]
        self.reward_params = RewardParams(
            step_dt=self.step_dt,
            target_height=rewards.stand_up_exp.params["target_height"],
            stand_up_height_std=rewards.stand_up_exp.params["height_std"],
            stand_up_upright_std=rewards.stand_up_exp.params["upright_std"],
            track_height_std=rewards.track_height.params["std"],
            upright_std=rewards.upright_exp.params["std"],
            arm_joint_ids=torch.tensor(robot.find_joints(ARM_JOINTS)[0], device=self.device),
            body_joint_ids=torch.tensor(robot.find_joints(BODY_JOINTS)[0], device=self.device),
            soft_joint_pos_limits_rel=robot.data.soft_joint_pos_limits[0] - default_joint_pos.unsqueeze(-1),
        )

    def _init_additional_imagination_attributes(self):
        self.prev_joint_vel = torch.zeros(self.num_imagination_envs, NUM_JOINTS, device=self.device)
        self.prev_valid = torch.zeros(self.num_imagination_envs, dtype=torch.bool, device=self.device)

    def _reset_additional_imagination_attributes(self, env_ids):
        self.prev_valid[env_ids] = False

    def get_imagination_observation(self, state_history, action_history, observation_noise=True):
        state = self.imagination_state_normalizer.inverse(state_history[:, -1])
        self.obs_last_action = self.imagination_action_normalizer.inverse(action_history[:, -1])
        # the state the next reward compares to is this one, wherever the episode started
        self.prev_joint_vel = state[:, STATE_SLICES["joint_vel"]].clone()
        self.prev_valid[:] = True
        obs = policy_observation(state, self.obs_last_action, noise=observation_noise)
        self.last_obs = TensorDict({"policy": obs}, batch_size=[self.num_imagination_envs], device=self.device)
        return self.last_obs

    def _parse_imagination_states(self, imagination_states_denormalized):
        return split_state(imagination_states_denormalized)

    def _parse_extensions(self, extensions):
        return None

    def _parse_contacts(self, contacts):
        feet_contact = torch.sigmoid(contacts).round() if contacts is not None else None
        return {"feet_contact": feet_contact}

    def _parse_terminations(self, terminations):
        # the termination head only marks the time-out of a simulated episode, which is not a
        # property of the state: imagined episodes end on their own length limit
        return None

    def _compute_imagination_reward_terms(
        self, parsed_imagination_states, rollout_action, parsed_extensions, parsed_contacts
    ):
        terms = reward_terms(
            parsed_imagination_states,
            self.prev_joint_vel,
            self.prev_valid,
            self.obs_last_action,
            rollout_action,
            parsed_contacts["feet_contact"],
            self.reward_params,
        )
        missing = set(self.reward_term_names) - set(terms)
        if missing:
            raise RuntimeError(f"No imagined counterpart for the reward terms {sorted(missing)}: add them to imagination.py.")
        self.imagination_reward_per_step = terms
        state = torch.cat([parsed_imagination_states[name] for name in STATE_SLICES], dim=1)
        obs = policy_observation(state, rollout_action, noise=False)
        self.last_obs = TensorDict({"policy": obs}, batch_size=[self.num_imagination_envs], device=self.device)
