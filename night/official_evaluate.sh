#!/bin/bash
# The course's official evaluation, assignment/training/planning/evaluate.py, for one of our agents: the 300
# validation scenes, sample seeds 0 2 3, target count 4, horizon 1795 (the Stage 5 command of the training README;
# only the agent that is built differs: --agent planners.grasp:Planner). One JSON report per sample seed in
# runs/official/<name>/.
# usage: official_evaluate.sh <name> <policy.pt> '<agent kwargs json>' [scenes=300] ["seeds"="0 2 3"] [workers=26] [agent=planners.grasp:Planner]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
name=$1; policy=$2; kwargs=$3; scenes=${4:-300}; seeds=${5:-"0 2 3"}; workers=${6:-26}; agent=${7:-planners.grasp:Planner}
case $policy in /*) ;; *) policy=$REPO/$policy;; esac
mkdir -p runs/official/$name
PYTHONPATH=$REPO:$REPO/colab $PY -m assignment.training.planning.evaluate $policy --world-model $WORLD_MODEL \
  --kind goal --goals $GOALS --agent $agent --name $name \
  --scenes $scenes --target-count 4 --horizon 1795 --sample-seeds $seeds --gpus 0 --workers $workers \
  --out-dir runs/official/$name --configs "$kwargs" > runs/logs/official-$name.log 2>&1
echo "$(date '+%m-%d %H:%M') evaluate.py $name: $(grep -c '"mean_max_placed"' runs/logs/official-$name.log) reports" >> runs/official/progress.txt
$PY - "$name" <<'PYEOF' >> runs/official/progress.txt
import glob, json, sys, numpy as np
for f in sorted(glob.glob(f'runs/official/{sys.argv[1]}/*.json')):
    r = json.load(open(f)); s = r['summary']
    print(f"    sample seed {r['sample_seed']}: episodes {s['episodes']}  mean boxes {s['mean_max_placed']:.3f}  full {s['reached']['placed>=4']:.1%}  success {s['success']:.1%}  mean agent_s {np.mean([e['agent_s'] for e in r['episodes']]):.1f}")
PYEOF
