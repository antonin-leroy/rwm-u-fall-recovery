#!/usr/bin/env bash
# Install what the world-model tasks need, into the Python environment of Isaac Lab.
#
#   bash scripts/setup_rwm.sh            # uses `python`
#   PYTHON=/path/to/python bash scripts/setup_rwm.sh
#
# It checks out Chenhao Li's released code at fixed commits into third_party/ and installs it in
# editable mode:
#   - rsl_rl_rwm (legacy branch): RSL-RL with the world model and the model-based runner.
#     This REPLACES the rsl-rl-lib of the environment. The previous version is printed so it can
#     be restored with `pip install rsl-rl-lib==<version>`.
#   - robotic_world_model (legacy branch): the `mbrl` Isaac Lab extension with the imagination
#     environment and the ANYmal D reference tasks.
# Nothing else is upgraded (--no-deps): Isaac Lab already ships PyTorch and tensordict.
set -euo pipefail

PYTHON="${PYTHON:-python}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="$ROOT/third_party"

RSL_RL_URL="https://github.com/leggedrobotics/rsl_rl_rwm.git"
RSL_RL_COMMIT="18eebcdd7145284c8d5eed5d8ed1a4b96c649693"   # tag rwm-v1.0, branch legacy
RWM_URL="https://github.com/leggedrobotics/robotic_world_model.git"
RWM_COMMIT="82147f9170a4f50fc44bcc2351ea925da9561e23"      # v1.0, branch legacy

checkout() {  # url, commit, directory
    if [ ! -d "$3/.git" ]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --branch legacy "$1" "$3"
    fi
    GIT_LFS_SKIP_SMUDGE=1 git -C "$3" fetch --quiet origin legacy
    GIT_LFS_SKIP_SMUDGE=1 git -C "$3" checkout --quiet "$2"
    echo "[setup] $(basename "$3") at $(git -C "$3" rev-parse --short HEAD)"
}

"$PYTHON" -c "import isaaclab" 2>/dev/null || {
    echo "[setup] '$PYTHON' cannot import isaaclab: activate the Isaac Lab environment or set PYTHON." >&2
    exit 1
}

mkdir -p "$THIRD_PARTY"
checkout "$RSL_RL_URL" "$RSL_RL_COMMIT" "$THIRD_PARTY/rsl_rl_rwm"
checkout "$RWM_URL" "$RWM_COMMIT" "$THIRD_PARTY/robotic_world_model"

echo "[setup] rsl-rl-lib before: $("$PYTHON" -m pip show rsl-rl-lib 2>/dev/null | sed -n 's/^Version: //p')"
"$PYTHON" -m pip install --no-deps -e "$THIRD_PARTY/rsl_rl_rwm"
"$PYTHON" -m pip install --no-deps -e "$THIRD_PARTY/robotic_world_model/source/mbrl"
"$PYTHON" -m pip install --no-deps -e "$ROOT/source/g1_fall_recovery"
echo "[setup] rsl-rl-lib after:  $("$PYTHON" -m pip show rsl-rl-lib 2>/dev/null | sed -n 's/^Version: //p')"

"$PYTHON" - <<'EOF'
import importlib.util

import tensordict  # noqa: F401
from rsl_rl.runners import MBPOOnPolicyRunner  # noqa: F401
from rsl_rl.modules import SystemDynamicsEnsemble  # noqa: F401

assert importlib.util.find_spec("mbrl") is not None, "the mbrl extension is not importable"
print("[setup] world-model runner and mbrl extension found")
EOF

if [ ! -f "$ROOT/source/g1_fall_recovery/g1_fall_recovery/tasks/manager_based/g1_fall_recovery/mdp/fallen_states.pt" ]; then
    echo "[setup] note: mdp/fallen_states.pt is missing. Copy it from g1-fall-recovery or run scripts/make_fallen_bank.py."
fi
echo "[setup] done"
