#!/bin/bash
# Run inside an existing GPU allocation: closed-loop evaluation of one policy checkpoint.
# usage: eval_step.sh <tag> <policy.pt> <scenes> "<seeds>" '<planner kwargs json>' [planner] [workers]
# Environment: WM = world model (encoder) to use instead of the released one, absolute path; EVAL_LOG = log name.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
tag=$1; policy=$2; scenes=$3; seeds=$4; kwargs=${5:-'{"candidates":1,"generate":1}'}
planner=${6:-planners.imle:Planner}; workers=${7:-26}
[ -e "$REPO/runs/setup/skip-eval-$tag" ] && { echo "eval $tag skipped"; exit 0; }   # touch that file to drop a queued evaluation
( cd colab && PYTHONPATH=$REPO $PY eval_planner.py --planner "$planner" --kwargs "$kwargs" --policy "$REPO/$policy" \
    --world-model "${WM:-$WORLD_MODEL}" --goals "$GOALS" --scenes $scenes --seeds $seeds --workers $workers \
    --out "$REPO/runs/eval/$tag" ) > runs/logs/${EVAL_LOG:-eval-$tag}.log 2>&1
echo "eval $tag ($(date +%H:%M)): $(tail -1 runs/logs/${EVAL_LOG:-eval-$tag}.log)"
