# RWM-U on G1 fall recovery

A learned world model with uncertainty for a Unitree G1 getting up from the ground, in Isaac Lab.

A trained PPO get-up policy ([g1-fall-recovery](https://github.com/antonin-leroy/g1-fall-recovery)) generates the data. A world model learns to predict the robot's next state from its past states and actions. It is Chenhao Li's model from [RWM-U](https://arxiv.org/abs/2504.16680): a GRU with five prediction heads, whose disagreement is the uncertainty. The question: does it predict the get-up, and does it know when it is wrong?

Chenhao's code ([rsl_rl_rwm](https://github.com/leggedrobotics/rsl_rl_rwm), branch `legacy`) is used unmodified and not copied into this repository.

## Results

One night of compute, one seed, no tuning. The model reads 8 real steps (0.16 s), then predicts on its own from the actions. It was tested on 512 simulated robots.

### 1. An imagined episode

![An episode imagined by the world model](media/h8/wm-getup-light.png)

The model sees the first 0.16 s (grey band), then imagines the rest of the episode from the actions alone. Grey is the simulator, blue is the model.

- **Top**: the first three robots of the test, not selected. The imagined get-up follows the real one closely, down to the short pause of robot 2 at 0.45 m.
- **Bottom left**: pelvis height error over 128 robots, about 2 cm during the first 2.5 s and 5 cm after 4 s.
- **Bottom middle and right**: the error on the whole state, and the disagreement between the five heads. Both are high during the get-up, low once standing, rise when the imagined robot drifts, then level off. The uncertainty follows the error over time, but its level does not say how large the error is.

### 2. How long a prediction holds

![Prediction error over two seconds](media/h8/wm-drift-light.png)

About 10,000 predictions, each starting from real states. The error stays low for about one second, then grows quickly. A standing robot is unstable: the recorded actions were correcting the real robot, so once the imagined robot drifts they no longer hold it up.

### 3. Error on each part of the state

![Error per part of the state](media/h8/wm-terms-light.png)

The same predictions, in physical units. After 1 s: pelvis height 6 mm, joint angles 0.02 rad, joint torques 0.85 Nm. Feet contacts are predicted right 98 % of the time.

### 4. Does the model know when it is wrong?

![Error and uncertainty per test condition](media/h8/wm-uncertainty-light.png)

The robots are run in situations the model has and has not seen: the training setting, the policy without noise, extra action noise (at 2, the robots fall), an early policy that never stands up, and a kick at 6 s.

- **Left and middle**: error and uncertainty per situation. When the robot leaves familiar ground, with strong noise or the early policy, both rise together.
- **Right**: the 10,240 predictions of the training setting, sorted by uncertainty into ten groups. The most uncertain group is almost three times more wrong than the most confident one: the uncertainty ranks predictions well (rank correlation 0.86).

Where it fails:

- **The kick.** It raises the error but barely the uncertainty, because nothing in the model's inputs shows the kick.
- **The scale.** The early policy is twice as wrong as moderate noise for the same uncertainty.
- **Far from the data.** Once the robots have fallen, the uncertainty no longer ranks the predictions.

### 5. Why 8 steps and not 32

![An episode imagined with a 32-step history](media/h32/wm-getup-light.png)

Chenhao's setting reads 32 steps (0.64 s) before predicting. The robot stands up in about 0.8 s, so the get-up is over before the model predicts anything. Trained this way (250 iterations instead of 600, so the comparison is not exact), the imagined robot slowly sinks. The other figures of this model are in `media/h32/`.

## Commands

From the repository root, in an Isaac Lab 2.3.2 environment. The task needs the fallen-pose bank `mdp/fallen_states.pt` from g1-fall-recovery.

```bash
# Chenhao's code, without touching the installed packages
git clone --branch legacy https://github.com/leggedrobotics/rsl_rl_rwm.git third_party/rsl_rl_rwm
git -C third_party/rsl_rl_rwm checkout 18eebcd
export PYTHONPATH=$PWD/third_party/rsl_rl_rwm:$PWD/source/g1_fall_recovery:$PYTHONPATH

# fit a world model to a trained policy (the policy stays frozen)
python scripts/rsl_rl/train.py --task G1-Fall-Recovery-RWM-Fit-v0 --headless \
    --checkpoint /path/to/policy/model_2999.pt agent.system_dynamics.history_horizon=8

# test it against the simulator
python scripts/rsl_rl/evaluate_world_model.py --headless \
    --checkpoint logs/rsl_rl/g1_fall_recovery_rwm/<run>/model_3599.pt \
    --ood_checkpoint /path/to/policy/model_150.pt \
    --output eval.npz agent.system_dynamics.history_horizon=8

# figures
python scripts/analysis/plot_world_model.py eval.npz media/

# tests without a simulator
python -m pytest tests -q
```
