# RWM-U on G1 fall recovery

A learned world model with uncertainty (RWM-U) for the Unitree G1 getting up from the ground, in Isaac Lab.

The task, the robot and the PPO policy come from [`g1-fall-recovery`](https://github.com/antonin-leroy/g1-fall-recovery).
The world model, its training loop and the imagination environment are **Chenhao Li's released code**, used unmodified as pinned dependencies:

- [`rsl_rl_rwm`](https://github.com/leggedrobotics/rsl_rl_rwm), branch `legacy` (tag `rwm-v1.0`, commit `18eebcd`): the GRU ensemble and the model-based runner.
- [`robotic_world_model`](https://github.com/leggedrobotics/robotic_world_model), branch `legacy` (v1.0, commit `82147f9`): the Isaac Lab extension with imagined rollouts.

Papers: *Robotic World Model* (Li, Krause, Hutter, 2025) and *Uncertainty-Aware Robotic World Model* (RWM-U, arXiv 2504.16680).
The `legacy` branches are used because they target Isaac Lab 2.2, the closest to the Isaac Lab 2.3.2 of this task; the current upstream release needs Isaac Lab 3.1.

What this repository adds is the adaptation to fall recovery: the state the world model predicts, the rewards recomputed from a predicted state, a way to fit the model to an already trained policy, and an evaluation of whether the ensemble's uncertainty tracks its error.

## Status

First run in Isaac Lab 2.3.2 on 2026-12-08 (RTX PRO 4000, 4096 robots); see [First results](#first-results).

| Part | State |
|---|---|
| Fitting a world model to the trained policy (`G1-Fall-Recovery-RWM-Fit-v0`, `train.py`) | runs in Isaac Lab |
| Evaluation against the simulator and figures (`evaluate_world_model.py`, `plot_world_model.py`) | run in Isaac Lab on both trained models |
| Runner, normalizers, checkpoints, frozen policy, open-loop rollout, imagined rewards | covered by the simulator-free tests in `tests/` |
| Training from scratch (`G1-Fall-Recovery-RWM-Pretrain-v0`) | not run yet |
| Training in imagination (`G1-Fall-Recovery-RWM-Imagine-v0`) | not run yet, settings are a first guess |
| `scripts/setup_rwm.sh` | not run yet: the first run loaded the fork through `PYTHONPATH` instead (see below) |
| ANYmal D reference task | not run yet |

## First results

One night of compute, one seed, no tuning: read these as a first look, not as a benchmark.

Two world models were fitted to the same frozen policy (`g1_fall_recovery`, checkpoint 2999), five heads each:

| Model | History | Training | Wall-clock |
|---|---|---|---|
| `h32` | 32 steps (0.64 s), the upstream setting | 250 iterations | 31 min |
| `h8` | 8 steps (0.16 s) | 600 iterations | 60 min |

The two differ in history **and** in training length, so their comparison is not controlled. Each was tested on 512 simulated robots per condition, about 10,000 two-second predictions per condition. Figures are in `media/`.

### The model can imagine the get-up

![An episode imagined by the h8 world model](media/h8/wm-getup-light.png)

The `h8` model sees 0.16 s of an episode, then only the actions. Its pelvis height stays within 2.1 cm of the simulator (median over 128 robots) half-way through the get-up and within 1.6 cm at 2 s; the error then grows to about 5 cm from 4 s on. The robots shown are the first three of the evaluation, not selected.

Prediction error on the training distribution, `h8`, mean absolute error:

| | after 0.02 s | after 1 s | after 2 s |
|---|---|---|---|
| pelvis height | 0.2 cm | 0.6 cm | 1.8 cm |
| joint positions | 0.004 rad | 0.019 rad | 0.059 rad |
| joint torques | 0.46 Nm | 0.85 Nm | 2.2 Nm |
| feet contact, accuracy | 99.3 % | 98.0 % | 88.0 % |

Predictions hold for about one second and then degrade quickly (`media/h8/wm-drift-light.png`). The actions come from a policy that was reacting to the real robot: once the imagined robot has drifted, those actions no longer balance it. This open-loop test is therefore harsher than imagined training, where the policy acts on the imagined state.

With the upstream 32-step history the get-up is over before the model predicts anything, and the `h32` model's imagined robot slowly sinks while standing (`media/h32/wm-getup-light.png`, 20 cm of height error after 4 s).

### Does the ensemble know when it is wrong?

![Error and ensemble disagreement per condition, h8](media/h8/wm-uncertainty-light.png)

| Condition (`h8`) | Error | Ensemble disagreement | Rank correlation inside the condition |
|---|---|---|---|
| training (stochastic policy) | 0.14 | 1.47 | 0.86 |
| deterministic policy | 0.15 | 1.28 | 0.94 |
| action noise 0.5 | 0.13 | 1.35 | 0.94 |
| action noise 1 | 0.31 | 4.71 | -0.20 |
| action noise 2 (robots fall) | 0.97 | 9.72 | -0.22 |
| early policy, checkpoint 150 (never stands) | 0.68 | 4.85 | -0.20 |
| kick up to 1 m/s | 0.17 | 1.34 | 0.92 |
| kick up to 2 m/s | 0.20 | 1.46 | 0.94 |

Error is the mean absolute error on the normalized state, averaged over the two seconds; the disagreement is the standard deviation across the five heads, summed over the state.

What works:

- **Unfamiliar situations are flagged.** Strong action noise and the early policy raise the disagreement three to seven times.
- **On familiar data the ranking is good.** Predictions the ensemble is more unsure about are more wrong (rank correlation 0.86, monotone over ten groups).
- **The rare phase is flagged.** The get-up is about 5 % of the data: predictions that start in it are four times more wrong and 2.6 times more uncertain than the others.

What does not:

- **Disturbances the model cannot see.** A kick raises the error by 13 to 36 % and the disagreement by at most 14 %: nothing in the model's inputs tells it the kick happened.
- **The scale is not trustworthy across situations.** The early policy is more than twice as wrong as action noise 1 for the same disagreement.
- **No ranking far from the data.** Inside the strongly unfamiliar conditions the rank correlation is slightly negative.

Not measured: calibration in the strict sense (whether the predicted spread matches the size of the errors), anything on the 14 finger joints separately, more than one seed, and whether a policy trained in imagination with this penalty works.

The raw evaluation files, logs and the two checkpoints are not in git. The exact commands of the run are in `scripts/pod_pipeline_2026-12-08.sh`.

## What the world model predicts

It reads 32 past states and actions and predicts the next state, then is trained to keep going on its own predictions for 8 steps. Five prediction heads share one GRU; their disagreement is the epistemic uncertainty.

| State term | Size | Why |
|---|---|---|
| pelvis linear and angular velocity, gravity direction | 9 | policy observation |
| joint positions and velocities (all 37 joints) | 74 | policy observation |
| joint torques | 37 | torque penalty |
| pelvis height | 1 | the main rewards compare it to 0.74 m; the policy does not observe it |
| horizontal speed of each foot | 2 | feet slide penalty |

Total 123 values, without observation noise. A separate head predicts whether each foot is in contact. The action input is the 23 joint targets.

The task has no failure termination, only the 10 s time-out. The last state of each episode is flagged so that no training window runs across a reset, where the robot jumps from standing back to a fallen pose.

## Run it

On a machine with Isaac Lab 2.3.2, from the repository root, in the Isaac Lab Python environment:

```bash
bash scripts/setup_rwm.sh
```

This clones the two upstream repositories into `third_party/` and installs them. **It replaces the `rsl-rl-lib` of the environment** with the fork (3.1.0) and prints the version that was there, so it can be restored with `pip install rsl-rl-lib==<version>`.

To leave the environment untouched instead, clone `rsl_rl_rwm` at the commit above into `third_party/` and put it first on the path; this is what the first run used:

```bash
export PYTHONPATH=$PWD/third_party/rsl_rl_rwm:$PWD/source/g1_fall_recovery:$PYTHONPATH
```

The task also needs `mdp/fallen_states.pt`, the bank of fallen poses, which is not in git: copy it from `g1-fall-recovery` or regenerate it with `scripts/make_fallen_bank.py`.

### 0. Reproduce the reference first (ANYmal D)

Before trusting anything on the G1, check that Chenhao's own task trains on this machine:

```bash
python scripts/rsl_rl/train.py --task Template-Isaac-Velocity-Flat-Anymal-D-Pretrain-v0 --headless
```

This is upstream's task and configuration (2000 iterations, a single head, i.e. RWM without the ensemble), run through this repository's `train.py` because of the runner issue described in the notes below. Upstream wrote it for Isaac Lab 2.2; whether it runs unchanged on 2.3.2 is not checked yet.

### 1. Fit a world model to the trained policy

```bash
python scripts/rsl_rl/train.py --task G1-Fall-Recovery-RWM-Fit-v0 --headless \
    --checkpoint /path/to/g1_fall_recovery/<run>/model_2999.pt
```

The policy stays frozen (checked in `tests/`): the run only collects rollouts of the stochastic policy and trains the world model on them, for 600 iterations. Checkpoints go to `logs/rsl_rl/g1_fall_recovery_rwm/<date>_fit/`; the iteration count continues from the policy checkpoint, so a policy saved at 2999 ends at `model_3599.pt`. Watch `autoregressive_error` and the state plots in TensorBoard.

For a first check that everything loads, add `--num_envs 256 --max_iterations 5`.

**History length.** The policy stands the robot up in about 0.8 s, and the model reads `history_horizon` real states before it predicts. With upstream's 32 steps (0.64 s), almost the whole get-up is history and never a prediction target. To make the model predict the get-up, shorten it, for example `agent.system_dynamics.history_horizon=8` on the command line, and pass the same override to `evaluate_world_model.py`.

To train the policy and the world model together from scratch instead (the upstream recipe, about as long as the original PPO run plus the world-model updates): `--task G1-Fall-Recovery-RWM-Pretrain-v0`, without `--checkpoint`.

### 2. Test it against the simulator

```bash
python scripts/rsl_rl/evaluate_world_model.py --headless \
    --checkpoint logs/rsl_rl/g1_fall_recovery_rwm/<run>/model_3599.pt \
    --ood_checkpoint /path/to/g1_fall_recovery/<run>/model_150.pt \
    --output eval_world_model.npz
python scripts/analysis/plot_world_model.py eval_world_model.npz media/
```

The world model reads 32 true states and then predicts 100 steps (2 s) from the actions alone. This is repeated on the training distribution and outside it: deterministic policy, added action noise, an early checkpoint of the policy, velocity kicks. The question is whether the ensemble disagreement rises where the error rises, across conditions and prediction by prediction (rank correlation).

### 3. Train the policy in imagination (experimental)

```bash
python scripts/rsl_rl/train.py --task G1-Fall-Recovery-RWM-Imagine-v0 --headless \
    --checkpoint /path/to/policy.pt \
    --system_dynamics_load_path logs/rsl_rl/g1_fall_recovery_rwm/<run>/model_3599.pt
```

64 simulated robots keep the replay buffer filled; 4096 imagined robots produce the experience PPO learns from, with the reward lowered by `0.02 × ensemble disagreement`. That weight has to be set from the disagreement measured in step 2.

### Tests without a simulator

```bash
pip install torch tensordict matplotlib tensorboard GitPython onnx pytest third_party/rsl_rl_rwm
python -m pytest tests -q
```

## Layout

```
source/g1_fall_recovery/g1_fall_recovery/tasks/manager_based/
  g1_fall_recovery/          the original task, unchanged
  g1_fall_recovery_rwm/
    layout.py                state and observation layout, single source of truth
    observations.py          pelvis height, feet speed, feet contact, episode-end flag
    env_cfg.py               Pretrain / Fit / Imagine environments
    imagination.py           policy observation and rewards from a predicted state (pure PyTorch)
    envs.py                  the environment that can be stepped in imagination
    agents/                  runner configurations
scripts/rsl_rl/
  train.py                   original script + the world-model runner
  rwm_runner.py              upstream runner + measured normalizers saved in the checkpoints
  world_model_rollout.py     open-loop rollouts and metrics (pure PyTorch)
  evaluate_world_model.py    in- and out-of-distribution test against the simulator
scripts/analysis/plot_world_model.py
tests/                       simulator-free tests
```

## Notes on the upstream code

Found while reading the `legacy` branches; relevant when comparing numbers with the papers.

- **Uncertainty.** The epistemic uncertainty is the standard deviation across the head means, summed over the normalized state dimensions. The aleatoric one is the mean predicted standard deviation, summed the same way.
- **Imagination uses one head per robot**, drawn at random at each imagined reset, not the ensemble mean. The evaluation here feeds back the ensemble mean.
- **Training loss.** Mean squared error on a sample from the predicted Gaussian plus a bound on the predicted standard deviation, not a negative log-likelihood. Each head sees a bootstrap resample of the batch.
- **Action alignment.** The replay buffer stores the action that led to each state, so the model pairs the state at `t` with the action at `t+1`. The training loss and imagination do this; the `autoregressive_error` logged during training pairs them without the shift. `world_model_rollout.py` uses the aligned version.
- **Normalizers.** Upstream reads the state and action normalizers from the configuration and does not save them. Here they are measured on a short rollout of the policy and stored in every checkpoint.
- **World-model-only runs.** With imagination off, the upstream runner stops with an `AttributeError` on `imagination_infos` (reproduced in `tests/`). `RwmRunner` defines the attribute.

## Licence

The upstream code is not copied into this repository; it is installed from its own repositories under its own licences (BSD-3-Clause for `rsl_rl_rwm`, Apache 2.0 for `robotic_world_model`).
