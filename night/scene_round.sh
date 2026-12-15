#!/bin/bash
# A policy that sees the scene features (night/scene.py), end to end on one node:
#   1. SceneNet from stored frames with state                         -> checkpoints/scene/<s>/scene.pt
#   2. training set: the policy's own full stacks with the eleven feature columns from the simulator state
#   3. finetune a policy with eleven extra inputs per frame from <init> (new weights zero), on the own full stacks only
#   4. closed loop on the 600 held-out scenes with the features from SceneNet, with and without the proportional
#      correction of the placement
# usage: scene_round.sh <name> <scene name> [init policy]      Environment: STEPS (40000), FRAMES (folders with frames)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
name=$1; sn=$2; init=${3:-$REPO/checkpoints/policy/self-b-r2/policy.pt}
log() { echo "$(date '+%m-%d %H:%M') scene $name: $*" | tee -a runs/rsi/progress.txt; }
if [ ! -f checkpoints/scene/$sn/scene.pt ]; then
  $PY night/scene.py --out checkpoints/scene/$sn ${FRAMES:-dataset/scene/c1} > runs/logs/train-scene-$sn.log 2>&1
  log "SceneNet $sn: $(tail -n 1 runs/logs/train-scene-$sn.log | cut -c1-420)"
fi
[ -f checkpoints/scene/$sn/scene.pt ] || { log "no SceneNet, stopping"; exit 1; }
M=/tmp/$USER/scene-merged-$name
rm -rf $M
log "merge: $($PY night/align_merge.py --features scene --out $M --quantile 1 --own dataset/rsi dataset/scene 2>&1 | tail -n 1)"
$PY -m assignment.training.training.train_policy --cache $M/cache --latents $M/latents --out checkpoints/policy/$name \
  --context 3 --max-sigma 0.04 --min-placed 4 --root own --init $init --lr ${LR:-1e-4} --steps ${STEPS:-40000} --warmup 1000 \
  --save-every 1000000 > runs/logs/train-$name.log 2>&1
code=$?
rm -rf $M
[ $code = 0 ] && [ -f checkpoints/policy/$name/policy.pt ] || { log "policy training failed (exit $code)"; exit 1; }
log "policy trained: $(grep '"eval"' runs/logs/train-$name.log | tail -n 1 | cut -c1-110)"
for gain in 0.5 0; do
  tag=cf-$name-servo$gain
  $PY night/fastsim.py --policy checkpoints/policy/$name/policy.pt --scene checkpoints/scene/$sn/scene.pt --servo-gain $gain \
    --out runs/fast/$tag --scene-list dataset/confirm/seeds.txt --workers 26 --noise 0 --execute 2 > runs/logs/fast-$tag.log 2>&1
  log "600 held-out scenes, correction gain $gain: $(tail -n 2 runs/logs/fast-$tag.log | head -n 1)"
done
