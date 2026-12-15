#!/bin/bash
# Self-improvement with grasps by box width, one learning round: distil the grasp corrections into the policy.
#   1. training set: the full stacks collected with the corrections on (dataset/rsi3), with the eleven scene
#      features and the five box-group features (60 mm boxes as 55 mm ones, as the corrections treat them)
#   2. finetune <init> with the five extra inputs (new weights zero) on these episodes only
#   3. ask the collectors for two held-out evaluations: the new policy WITHOUT the grasp corrections (it is only
#      told the box group; placement correction on), and with them
# usage: rsi3_round.sh <name> [init policy]     Environment: STEPS (30000), LR (1e-4),
#   FEATURES (scene+group; scene+group+reach: the policy also sees the offsets that ReachNet reads),
#   NO_LEARNER=1 (leave out the episodes in which the policy drove without the corrections),
#   DAGGER=1 (train on the stored labels; keep failed learner episodes up to the lost box: fastsim.py --learner-prob)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
name=$1; init=${2:-$REPO/checkpoints/policy/rsi2-v1/policy.pt}
log() { echo "$(date '+%m-%d %H:%M') round $name: $*" | tee -a runs/rsi3/progress.txt; }
M=/tmp/$USER/rsi3-merged-$name
rm -rf $M
log "merge: $($PY night/align_merge.py --features ${FEATURES:-scene+group} --sixty-as-55 ${DAGGER:+--dagger} ${NO_LEARNER:+--no-learner} --out $M --quantile 1 --own dataset/rsi3 2>&1 | tail -n 1)"
[ -f $M/cache/index.json ] || { log "merge failed"; exit 1; }
$PY -m assignment.training.training.train_policy --cache $M/cache --latents $M/latents --out checkpoints/policy/$name \
  --context 3 --max-sigma 0.04 --min-placed 4 --root own --init $init --lr ${LR:-1e-4} \
  --steps ${STEPS:-30000} --warmup 1000 --save-every 1000000 > runs/logs/train-$name.log 2>&1
code=$?
rm -rf $M
[ $code = 0 ] && [ -f checkpoints/policy/$name/policy.pt ] || { log "policy training failed (exit $code)"; exit 1; }
log "policy trained: $(grep '"eval"' runs/logs/train-$name.log | tail -n 1 | cut -c1-110)"
F="--grip-source net --props checkpoints/props/p2/props.pt --reach checkpoints/reach/r3/reach.pt --grip-map 2:1,5:4"
echo "$REPO/checkpoints/policy/$name/policy.pt $F" > runs/rsi3/eval-$name-told.want
echo "$REPO/checkpoints/policy/$name/policy.pt $F --grip-table checkpoints/scene/grip_table.npz --finger-retarget --reach-gain 0.5 --reach-usual group" > runs/rsi3/eval-$name-corrected.want
