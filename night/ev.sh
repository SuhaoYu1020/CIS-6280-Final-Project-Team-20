#!/bin/bash
# Closed-loop evaluation on the validation scenes (official protocol, colab/eval_planner.py; resumable).
# usage: ev.sh <tag> <policy.pt> '<planner kwargs json>' [planner] [workers] ["seeds"] [scenes]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
tag=$1; policy=$2; kwargs=$3; planner=${4:-planners.temp:Planner}; workers=${5:-26}; seeds=${6:-0}; scenes=${7:-300}
case $policy in /*) ;; *) policy=$REPO/$policy;; esac
[ -f "$policy" ] || { echo "eval $tag: policy $policy not found" | tee -a runs/night-results.txt; exit 1; }
( cd colab && PYTHONPATH=$REPO $PY eval_planner.py --planner "$planner" --kwargs "$kwargs" --policy "$policy" \
    --world-model $WORLD_MODEL --goals $GOALS --scenes $scenes --seeds $seeds --workers $workers \
    --out $REPO/runs/eval/$tag ) > runs/logs/eval-$tag.log 2>&1
echo "eval $tag ($(date +%H:%M) $(hostname)): $(tail -n 1 runs/logs/eval-$tag.log)" | tee -a runs/night-results.txt
