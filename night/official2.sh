#!/bin/bash
# The official evaluation script for the distilled policy grp-r4 (told the box group, sees ReachNet's offset):
# without any grasp correction, and with the hand position steered (fingers by the policy in both).
# usage: official2.sh bench | heldout
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
pkill -TERM -u $USER -f "[n]ight/rsi3_collect.sh"
pkill -TERM -u $USER -f "[n]ight/fastsim.py"
while pgrep -u $USER -f "[n]ight/fastsim.py" > /dev/null; do sleep 5; done
P=checkpoints/policy/grp-r4/policy.pt
S='"candidates":1,"temperature":0,"execute":2,"servo_gain":0.5,"scene":"checkpoints/scene/s1/scene.pt"'
G='"props":"checkpoints/props/p2/props.pt","reach":"checkpoints/reach/r3/reach.pt","grip_table":"checkpoints/scene/grip_table.npz","grip_map":"2:1,5:4","retarget":false'
log() { echo "$(date '+%m-%d %H:%M') official script, $1: $(tail -n 1 runs/logs/eval-$2.log)" >> runs/rsi3/progress.txt; }
if [ "$1" = bench ]; then
  bash night/ev.sh grp-r4-position $P "{$S,$G,\"reach_gain\":0.5}" planners.grasp:Planner 26 0 300
  log "benchmark 300 scenes, grp-r4 told the box, hand position steered" grp-r4-position
  bash night/ev.sh grp-r4-told $P "{$S,$G,\"reach_gain\":0}" planners.grasp:Planner 26 0 300
  log "benchmark 300 scenes, grp-r4 told the box" grp-r4-told
else
  GOALS_OVERRIDE=$REPO/dataset/confirm/goals.npz bash night/ev.sh cf-grp-r4-position $P "{$S,$G,\"reach_gain\":0.5}" planners.grasp:Planner 26 0 600
  log "600 held-out scenes, grp-r4 told the box, hand position steered" cf-grp-r4-position
  GOALS_OVERRIDE=$REPO/dataset/confirm/goals.npz bash night/ev.sh cf-grp-r4-told $P "{$S,$G,\"reach_gain\":0}" planners.grasp:Planner 26 0 600
  log "600 held-out scenes, grp-r4 told the box" cf-grp-r4-told
fi
