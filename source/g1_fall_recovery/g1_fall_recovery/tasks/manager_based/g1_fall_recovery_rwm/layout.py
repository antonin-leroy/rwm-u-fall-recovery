"""Layout of the world-model state for the G1 fall recovery task.

Pure Python: no Isaac Lab import, so the scripts and the tests can load it anywhere.

The state is what the world model reads and predicts. It is the clean policy observation
(without the last action) plus the quantities the rewards need and the policy does not see:
the joint torques, the pelvis height and the horizontal speed of the feet.
"""

NUM_JOINTS = 37
"""Joints of the Isaac Lab G1: 23 body joints driven by the policy and 14 finger joints."""

NUM_ACTIONS = 23
"""Body joints driven by the policy (see ``BODY_JOINTS`` in the task configuration)."""

NUM_FEET = 2

STATE_TERMS: dict[str, int] = {
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "joint_pos": NUM_JOINTS,
    "joint_vel": NUM_JOINTS,
    "joint_torque": NUM_JOINTS,
    "base_height": 1,
    "feet_speed": NUM_FEET,
}
"""Terms of the ``system_state`` observation group, in order, with their sizes."""


def _slices(terms: dict[str, int]) -> dict[str, slice]:
    out, start = {}, 0
    for name, size in terms.items():
        out[name] = slice(start, start + size)
        start += size
    return out


STATE_SLICES: dict[str, slice] = _slices(STATE_TERMS)
STATE_DIM: int = sum(STATE_TERMS.values())

POLICY_TERMS: dict[str, int] = {
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "joint_pos": NUM_JOINTS,
    "joint_vel": NUM_JOINTS,
    "actions": NUM_ACTIONS,
}
"""Terms of the ``policy`` observation group of the fall recovery task, in order."""

POLICY_SLICES: dict[str, slice] = _slices(POLICY_TERMS)
POLICY_DIM: int = sum(POLICY_TERMS.values())

POLICY_NOISE: dict[str, float] = {
    "base_lin_vel": 0.1,
    "base_ang_vel": 0.2,
    "projected_gravity": 0.05,
    "joint_pos": 0.01,
    "joint_vel": 1.5,
}
"""Half-width of the uniform observation noise of the task, reapplied on imagined observations."""

STATE_STD_FLOOR: dict[str, float] = {
    "base_lin_vel": 0.3,
    "base_ang_vel": 0.5,
    "projected_gravity": 0.3,
    "joint_pos": 0.1,
    "joint_vel": 1.0,
    "joint_torque": 0.3,
    "base_height": 0.1,
    "feet_speed": 0.2,
}
"""Smallest standard deviation the state normalizer may use for each term.

The normalizer is measured on a short rollout. A term that barely moves in that rollout (the
fingers, or the height while the robot is still on the ground) would otherwise get a tiny scale
and dominate the loss.
"""

ACTION_STD_FLOOR: float = 0.3

STATE_UNITS: dict[str, str] = {
    "base_lin_vel": "m/s",
    "base_ang_vel": "rad/s",
    "projected_gravity": "1",
    "joint_pos": "rad",
    "joint_vel": "rad/s",
    "joint_torque": "Nm",
    "base_height": "m",
    "feet_speed": "m/s",
}


def state_std_floor() -> list[float]:
    """Per-dimension floor of the state normalizer, in the order of the state."""
    return [STATE_STD_FLOOR[name] for name, size in STATE_TERMS.items() for _ in range(size)]


def state_plot_groups() -> dict[str, list[int]]:
    """Indices of each state term, labelled for the trajectory plots of the runner."""
    labels = {
        "base_lin_vel": r"$v$\n$[m/s]$",
        "base_ang_vel": r"$\omega$\n$[rad/s]$",
        "projected_gravity": r"$g$\n$[1]$",
        "joint_pos": r"$q$\n$[rad]$",
        "joint_vel": r"$\dot{q}$\n$[rad/s]$",
        "joint_torque": r"$\tau$\n$[Nm]$",
        "base_height": r"$h$\n$[m]$",
        "feet_speed": r"$v_f$\n$[m/s]$",
    }
    return {labels[name]: list(range(sl.start, sl.stop)) for name, sl in STATE_SLICES.items()}
