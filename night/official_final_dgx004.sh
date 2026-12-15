#!/bin/bash
# The numbers for the report, with the course's evaluate.py (300 validation scenes, sample seeds 0 2 3):
#   final           loop version v1, grasps by width (60 mm firmer), order correction
#   baseline-goal   the course's baseline planner (released policy, 16 candidates, subgoals, tau 0.25) on the same
#                   GPU with the same number of workers, for the compute ratio (mean agent_s per episode)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
K='{"candidates":1,"generate":16,"execute":2,"tau":0.25,"temperature":0,"servo_gain":0.5,"scene":"checkpoints/scene/s1/scene.pt","props":"checkpoints/props/p2/props.pt","reach":"checkpoints/reach/r3/reach.pt","grip_table":"checkpoints/scene/grip_table.npz","grip_map":"2:4,5:4","order":true}'
bash night/official_evaluate.sh final checkpoints/policy/rsi2-v1/policy.pt "$K"
mkdir -p runs/official/baseline-goal
$PY -m assignment.training.planning.evaluate $SRC/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model $WORLD_MODEL \
  --kind goal --goals $GOALS --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 --gpus 0 --workers 26 \
  --out-dir runs/official/baseline-goal --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' > runs/logs/official-baseline-goal.log 2>&1
$PY - <<'PYEOF' >> runs/official/progress.txt
import glob, json, numpy as np
for f in sorted(glob.glob('runs/official/baseline-goal/*.json')):
    r = json.load(open(f)); s = r['summary']
    print(f"baseline planner, sample seed {r['sample_seed']}: episodes {s['episodes']}  mean boxes {s['mean_max_placed']:.3f}  mean agent_s {np.mean([e['agent_s'] for e in r['episodes']]):.1f}")
PYEOF
