"""G1 fall recovery environments with the observation groups a robotic world model learns from.

The task itself (robot, rewards, events, curriculum) is the one of ``g1_fall_recovery``, unchanged.
These configurations only add what the world model reads: its state, its action input and its
labels. The group names are the ones the model-based runner of ``rsl_rl_rwm`` looks for.
"""

import dataclasses

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..g1_fall_recovery import mdp
from ..g1_fall_recovery.g1_fall_recovery_env_cfg import G1FallRecoveryEnvCfg, ObservationsCfg
from . import observations as rwm_mdp

FEET = ".*_ankle_roll_link"


@configclass
class RwmObservationsCfg(ObservationsCfg):
    """Policy observations of the task plus the groups of the world model."""

    @configclass
    class SystemStateCfg(ObsGroup):
        """Input and output of the world model. The order must match ``layout.STATE_TERMS``."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_torque = ObsTerm(func=mdp.joint_effort)
        # not in the policy observation, but the main rewards are a function of it
        base_height = ObsTerm(func=rwm_mdp.base_height)
        # for the feet slide reward
        feet_speed = ObsTerm(
            func=rwm_mdp.body_planar_speed, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)}
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemActionCfg(ObsGroup):
        """Action input of the world model: the action that led to the state."""

        pred_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemContactCfg(ObsGroup):
        """Binary labels predicted by the auxiliary head: the contact of each foot."""

        feet_contact = ObsTerm(
            func=rwm_mdp.body_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "threshold": 1.0},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemTerminationCfg(ObsGroup):
        """End-of-sequence flag. The task has no failure termination, only the time-out."""

        episode_end = ObsTerm(func=rwm_mdp.episode_end)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    system_state: SystemStateCfg = SystemStateCfg()
    system_action: SystemActionCfg = SystemActionCfg()
    system_contact: SystemContactCfg = SystemContactCfg()
    system_termination: SystemTerminationCfg = SystemTerminationCfg()


@configclass
class G1FallRecoveryRwmEnvCfg(G1FallRecoveryEnvCfg):
    """Training from scratch: PPO learns to stand up while the world model is fitted to its experience."""

    observations: RwmObservationsCfg = RwmObservationsCfg()


@configclass
class G1FallRecoveryRwmFitEnvCfg(G1FallRecoveryRwmEnvCfg):
    """The task as a trained policy sees it, for fitting or testing a world model on that policy.

    Both training aids are keyed on the step counter of the environment, which restarts at zero in
    a new run: the upward assist would pull at full strength again and the posture penalties would
    be back at their starting weights. Here the assist is off and every reward weight is at its
    final value.
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.upward_assist = None
        for field in dataclasses.fields(self.curriculum):
            term = getattr(self.curriculum, field.name)
            if term is None:
                continue
            getattr(self.rewards, term.params["term_name"]).weight = term.params["weight"]
            setattr(self.curriculum, field.name, None)


@configclass
class G1FallRecoveryRwmImagineEnvCfg(G1FallRecoveryRwmFitEnvCfg):
    """A few simulated robots that ground a policy optimized mostly on imagined rollouts."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
