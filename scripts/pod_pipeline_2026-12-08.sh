#!/bin/bash
# Stop the 32-step fit at iteration 3250, fit an 8-step model, evaluate both, plot. Logs in /workspace/rwm_logs.
LOGS=/workspace/rwm_logs
RUNS=/workspace/rwm/repo/logs/rsl_rl/g1_fall_recovery_rwm
H32=$RUNS/2026-12-08_22-45-33_fit
OLD=/workspace/g1_fall_recovery/logs/rsl_rl/g1_fall_recovery/2026-11-05_10-35-29
cd /workspace/rwm
say() { echo "$(date -u +%H:%M:%S) $*" >> $LOGS/pipeline.log; }

until [ -f $H32/model_3250.pt ]; do sleep 5; done
sleep 8
pkill -f "scripts/rsl_rl/train.py" ; sleep 10; pkill -9 -f "scripts/rsl_rl/train.py"; sleep 5
say "32-step fit stopped at 3250"

./run.sh python scripts/rsl_rl/train.py --task G1-Fall-Recovery-RWM-Fit-v0 --headless --checkpoint $OLD/model_2999.pt \
    agent.system_dynamics.history_horizon=8 agent.run_name=fit_h8 > $LOGS/fit_h8.log 2>&1 < /dev/null
say "8-step fit ended: $(grep -c 'Learning iteration' $LOGS/fit_h8.log) iterations, $(grep -c Traceback $LOGS/fit_h8.log) tracebacks"

H8=$(ls -d $RUNS/*_fit_h8 | tail -1)
CK8=$(ls -t $H8/model_*.pt | head -1)
./run.sh python scripts/rsl_rl/evaluate_world_model.py --headless --checkpoint $CK8 --ood_checkpoint $OLD/model_150.pt \
    --output $LOGS/eval_h8.npz agent.system_dynamics.history_horizon=8 > $LOGS/eval_h8.log 2>&1 < /dev/null
say "8-step eval ended ($CK8)"
./run.sh python scripts/rsl_rl/evaluate_world_model.py --headless --checkpoint $H32/model_3250.pt --ood_checkpoint $OLD/model_150.pt \
    --output $LOGS/eval_h32.npz > $LOGS/eval_h32.log 2>&1 < /dev/null
say "32-step eval ended"
for m in h8 h32; do
    MPLBACKEND=Agg ./run.sh python scripts/analysis/plot_world_model.py $LOGS/eval_$m.npz $LOGS/fig_$m > $LOGS/plot_$m.log 2>&1
done
say "PIPELINE DONE"
