"""Figures of a world-model evaluation, from the file written by ``evaluate_world_model.py``.

    python scripts/analysis/plot_world_model.py eval_world_model.npz media/

Three figures, each in a light and a dark version:

- ``wm-drift``: how the prediction error grows over the horizon, on the training distribution.
- ``wm-uncertainty``: whether the ensemble disagreement tracks the error, across the test
  conditions (two bar charts in the same order) and across the predictions of the training condition.
- ``wm-terms``: the error of each part of the state in physical units.
- ``wm-getup``: whole episodes imagined from their first states, against the simulator.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

EVAL, OUT = sys.argv[1:3]
THEMES = {
    "light": dict(bg="#fcfcfb", fg="#0b0b0b", fg2="#52514e", grid="#e2e1dc", series="#2a78d6"),
    "dark": dict(bg="#1a1a19", fg="#f0efec", fg2="#c3c2b7", grid="#3a3936", series="#3987e5"),
}
TERM_TITLES = {
    "base_lin_vel": "pelvis linear velocity", "base_ang_vel": "pelvis angular velocity",
    "projected_gravity": "gravity direction", "joint_pos": "joint positions", "joint_vel": "joint velocities",
    "joint_torque": "joint torques", "base_height": "pelvis height", "feet_speed": "feet speed",
}
NUM_BINS = 10

data = np.load(EVAL)
conditions = [str(name) for name in data["conditions"]]
terms = [str(name) for name in data["terms"]]
units = [str(unit) for unit in data["units"]]
history, horizon, dt = int(data["history"]), int(data["horizon"]), float(data["dt"])
seconds = (np.arange(horizon) + 1) * dt


def field(condition, name):
    return data[f"{condition.replace(' ', '_')}/{name}"].astype(np.float64)


def style(ax, th, grid="y"):
    ax.set_facecolor(th["bg"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis=grid, color=th["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, th, name, mode):
    path = os.path.join(OUT, f"{name}-{mode}.png")
    fig.savefig(path, dpi=120, facecolor=th["bg"])
    plt.close(fig)
    print("wrote", path)


def drift(th, mode):
    """Error over the horizon on the training distribution: median and spread over the predictions."""
    error = field("training", "error")
    p = np.percentile(error, [5, 25, 50, 75, 95], axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=th["bg"])
    style(ax, th)
    ax.fill_between(seconds, p[0], p[4], color=th["series"], alpha=0.12, lw=0)
    ax.fill_between(seconds, p[1], p[3], color=th["series"], alpha=0.28, lw=0)
    ax.plot(seconds, p[2], color=th["series"], lw=2)
    ax.set_title(
        f"Prediction error of the world model left on its own\n"
        f"{error.shape[0]} predictions, each after {history} true states ({history * dt:.2f} s)",
        loc="left", fontsize=11, color=th["fg"], pad=10,
    )
    ax.set_xlabel("time predicted without correction (s)")
    ax.set_ylabel("mean absolute error (normalized state)")
    ax.set_xlim(0, seconds[-1])
    ax.set_ylim(0, None)
    ax.text(0.02, 0.95, "line: median\ndark band: 25-75 %\nlight band: 5-95 %", color=th["fg2"], fontsize=9,
            transform=ax.transAxes, va="top")
    fig.tight_layout()
    save(fig, th, "wm-drift", mode)


def uncertainty(th, mode):
    """Does the disagreement of the ensemble say when the prediction is wrong?"""
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(15, 4.8), facecolor=th["bg"], gridspec_kw={"width_ratios": [1, 1, 1.5]}
    )

    # left and middle: one bar per test condition, same order in both, so the two rankings can be compared
    rows = np.arange(len(conditions))[::-1]
    panels = (
        (left, "error", "Prediction error", "mean absolute error (normalized state)"),
        (middle, "epistemic", "Ensemble disagreement", "epistemic uncertainty (normalized state)"),
    )
    for ax, name, title, label in panels:
        style(ax, th, grid="x")
        ax.barh(rows, [field(c, name).mean() for c in conditions], height=0.5, color=th["series"])
        ax.set_yticks(rows, conditions if ax is left else [""] * len(conditions))
        ax.set_title(f"{title}\nper test condition, averaged over the horizon", loc="left", fontsize=11,
                     color=th["fg"], pad=10)
        ax.set_xlabel(label)

    # right: the predictions of the training condition, grouped by how uncertain the model was
    style(right, th)
    epistemic = field("training", "epistemic").mean(axis=1)
    error = field("training", "error").mean(axis=1)
    groups = np.array_split(np.argsort(epistemic), NUM_BINS)
    centers = np.arange(1, NUM_BINS + 1)
    p = np.array([np.percentile(error[g], [25, 50, 75]) for g in groups]).T
    right.fill_between(centers, p[0], p[2], color=th["series"], alpha=0.28, lw=0)
    right.plot(centers, p[1], color=th["series"], lw=2, marker="o", markersize=8, markeredgecolor=th["bg"],
               markeredgewidth=2)
    right.set_title(
        f"Within the training condition\n{len(error)} predictions in {NUM_BINS} groups of equal size,"
        f" rank correlation {float(field('training', 'spearman')):.2f}",
        loc="left", fontsize=11, color=th["fg"], pad=10,
    )
    right.set_xlabel("group, from least to most uncertain")
    right.set_ylabel("mean absolute error (normalized state)")
    right.set_xticks(centers)
    right.set_ylim(0, None)
    right.text(0.02, 0.95, "line: median\nband: 25-75 %", color=th["fg2"], fontsize=9, transform=right.transAxes,
               va="top")
    fig.tight_layout()
    save(fig, th, "wm-uncertainty", mode)


def per_term(th, mode):
    """Error of each state term in its own unit, on the training distribution."""
    term_error = field("training", "term_error")
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), facecolor=th["bg"], sharex=True)
    for ax, name, unit, values in zip(axes.flat, terms, units, term_error):
        style(ax, th)
        ax.plot(seconds, values, color=th["series"], lw=2)
        ax.set_title(f"{TERM_TITLES.get(name, name)} ({unit})", loc="left", fontsize=10, color=th["fg"])
        ax.set_xlim(0, seconds[-1])
        ax.set_ylim(0, None)
    for ax in axes[-1]:
        ax.set_xlabel("time predicted (s)")
    fig.suptitle("Mean absolute error per part of the state, training condition", x=0.01, ha="left", fontsize=11,
                 color=th["fg"])
    fig.tight_layout()
    save(fig, th, "wm-terms", mode)


def getup(th, mode):
    """The rest of an episode imagined from its first states: three robots, then all of them."""
    sim, pred = field("training", "long_sim_height"), field("training", "long_pred_height")
    time = (history + np.arange(sim.shape[1])) * dt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=th["bg"])
    zoom = min(3.0, time[-1])  # the robot stands up within the first seconds: the top row shows only those

    for i, ax in enumerate(axes[0]):
        style(ax, th)
        ax.plot(time, sim[i], color=th["fg2"], lw=2, label="simulator")
        ax.plot(time, pred[i], color=th["series"], lw=2, label="world model")
        ax.set_title(f"Robot {i + 1}: pelvis height (m), first {zoom:.0f} s", loc="left", fontsize=10, color=th["fg"])
        ax.set_ylim(0, 0.9)
        ax.set_xlim(0, zoom)
        ax.set_xlabel("time in the episode (s)")
        ax.axvspan(0, history * dt, color=th["grid"], lw=0)
    first = axes[0, 0]
    first.annotate("seen", (history * dt, 0.86), xytext=(4, 0), textcoords="offset points", color=th["fg2"],
                   fontsize=9, va="top")
    first.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=th["fg"])

    panels = (
        ("Pelvis height error (m)", np.abs(pred - sim)),
        ("Error on the whole state (normalized)", field("training", "long_error")),
        ("Ensemble disagreement", field("training", "long_epistemic")),
    )
    for ax, (title, values) in zip(axes[1], panels):
        style(ax, th)
        p = np.percentile(values, [25, 50, 75], axis=0)
        ax.fill_between(time, p[0], p[2], color=th["series"], alpha=0.28, lw=0)
        ax.plot(time, p[1], color=th["series"], lw=2)
        ax.set_title(f"{title}, whole episode\nmedian and 25-75 % over {values.shape[0]} robots", loc="left",
                     fontsize=10, color=th["fg"])
        ax.set_ylim(0, None)
        ax.set_xlabel("time in the episode (s)")
        ax.set_xlim(0, time[-1])
    fig.suptitle(
        f"An episode imagined by the world model: it sees the first {history * dt:.2f} s, then only the actions",
        x=0.01, ha="left", fontsize=11, color=th["fg"],
    )
    fig.tight_layout()
    save(fig, th, "wm-getup", mode)


os.makedirs(OUT, exist_ok=True)
for mode, th in THEMES.items():
    plt.rcParams.update({"font.size": 11, "text.color": th["fg"], "axes.labelcolor": th["fg2"],
                         "xtick.color": th["fg2"], "ytick.color": th["fg2"]})
    drift(th, mode)
    uncertainty(th, mode)
    per_term(th, mode)
    if "training/long_sim_height" in data:
        getup(th, mode)
