#!/bin/bash
# The Experiment B runs of night/official_rubric_dgx004.sh, resumable: sample seed 0, the course's evaluate.py on
# the 300 validation scenes. Runs that already have a report are skipped.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
S='"generate":16,"tau":0.25,"execute":2,"servo_gain":0.5,"scene":"checkpoints/scene/s1/scene.pt"'
G='"props":"checkpoints/props/p2/props.pt","reach":"checkpoints/reach/r3/reach.pt","grip_table":"checkpoints/scene/grip_table.npz"'
V1=checkpoints/policy/rsi2-v1/policy.pt
run() { ls runs/official/$1/*.json > /dev/null 2>&1 || bash night/official_evaluate.sh "$@"; }
run v1-scene $V1 "{\"candidates\":1,\"temperature\":0,$S}" 300 0 26 planners.scene:Planner
run scene-p1 checkpoints/policy/scene-p1/policy.pt "{\"candidates\":1,\"temperature\":0,$S}" 300 0 26 planners.scene:Planner
run selfb2 checkpoints/policy/self-b-r2/policy.pt '{"candidates":1,"temperature":0,"generate":16,"tau":0.25,"execute":2}' 300 0 26 planners.temp:Planner
run grp-r4-told checkpoints/policy/grp-r4/policy.pt "{\"candidates\":1,\"temperature\":0,$S,$G,\"grip_map\":\"2:1,5:4\",\"retarget\":false,\"reach_gain\":0}" 300 0
run grp-r4-position checkpoints/policy/grp-r4/policy.pt "{\"candidates\":1,\"temperature\":0,$S,$G,\"grip_map\":\"2:1,5:4\",\"retarget\":false,\"reach_gain\":0.5}" 300 0
