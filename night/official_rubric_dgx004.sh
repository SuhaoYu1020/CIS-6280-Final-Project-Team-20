#!/bin/bash
# The runs the grading rubric asks for, all with the course's evaluate.py on the 300 validation scenes.
#   Experiment A (world-model ranking of candidates), sample seeds 0 2 3:
#     one-t05     the final system with one sample at start noise 0.5 (no ranking)
#     wm16-t05    the same with 16 samples ranked by the world model (rollout, final latent closest to the subgoal)
#   Experiment B (evidence for each stage), sample seed 0 (at start noise 0 the three seeds coincide, see final):
#     selfb2      the self-imitation policy this work started from, no features
#     scene-p1    + scene features and placement correction
#     v1-scene    + one round of the self-improvement loop
#     v1-width    + grasps by width (60 mm boxes the 55 mm way)
#     v1-order    + order correction                      (final = + firmer shape for 60 mm boxes)
#     grp-r4-told / grp-r4-position   the distilled policy without / with the hand position steered
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
S='"generate":16,"tau":0.25,"execute":2,"servo_gain":0.5,"scene":"checkpoints/scene/s1/scene.pt"'
G='"props":"checkpoints/props/p2/props.pt","reach":"checkpoints/reach/r3/reach.pt","grip_table":"checkpoints/scene/grip_table.npz"'
V1=checkpoints/policy/rsi2-v1/policy.pt
bash night/official_evaluate.sh one-t05  $V1 "{\"candidates\":1,\"temperature\":0.5,$S,$G,\"grip_map\":\"2:4,5:4\",\"order\":true}"
bash night/official_evaluate.sh wm16-t05 $V1 "{\"candidates\":16,\"temperature\":0.5,\"select\":\"goal\",$S,$G,\"grip_map\":\"2:4,5:4\",\"order\":true}"
bash night/official_evaluate.sh v1-order $V1 "{\"candidates\":1,\"temperature\":0,$S,$G,\"grip_map\":\"2:1,5:4\",\"order\":true}" 300 0
bash night/official_evaluate.sh v1-width $V1 "{\"candidates\":1,\"temperature\":0,$S,$G,\"grip_map\":\"2:1,5:4\"}" 300 0
bash night/official_evaluate.sh v1-scene $V1 "{\"candidates\":1,\"temperature\":0,$S}" 300 0 26 planners.scene:Planner
bash night/official_evaluate.sh scene-p1 checkpoints/policy/scene-p1/policy.pt "{\"candidates\":1,\"temperature\":0,$S}" 300 0 26 planners.scene:Planner
bash night/official_evaluate.sh selfb2 checkpoints/policy/self-b-r2/policy.pt '{"candidates":1,"temperature":0,"generate":16,"tau":0.25,"execute":2}' 300 0 26 planners.temp:Planner
bash night/official_evaluate.sh grp-r4-told checkpoints/policy/grp-r4/policy.pt "{\"candidates\":1,\"temperature\":0,$S,$G,\"grip_map\":\"2:1,5:4\",\"retarget\":false,\"reach_gain\":0}" 300 0
bash night/official_evaluate.sh grp-r4-position checkpoints/policy/grp-r4/policy.pt "{\"candidates\":1,\"temperature\":0,$S,$G,\"grip_map\":\"2:1,5:4\",\"retarget\":false,\"reach_gain\":0.5}" 300 0
