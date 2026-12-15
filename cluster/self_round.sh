#!/bin/bash
# One round of self-imitation of the diffusion policy, on a GPU that is ours alone:
#   the policy drives the simulator on training scenes -> keep only the episodes that END with all four boxes
#   stacked -> finetune on the full-stack demonstrations plus these own successes (the policy's executed blocks
#   are the labels, no teacher) -> evaluate on the 300 validation scenes.
# usage: self_round.sh <name> <driving policy, relative to the repo> <episodes> [earlier round folders ...]
# Environment: NOISE (start noise while collecting, default 0.5), EXEC (blocks per plan, default 2), REPEAT (how
# many times an own episode is listed against one demonstration, default 2), STEPS (default 60000), LR (default
# 1e-4), CONTEXT (frames of the policy, default 3), INIT (weights to start from, default: the driving policy),
# TAGP (prefix of the evaluation tags, default vast), WORKERS (default 24).
export NVIDIA_DRIVER_CAPABILITIES=all
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
name=$1; driver=$2; episodes=$3; shift 3
noise=${NOISE:-0.5}; exec=${EXEC:-2}; tagp=${TAGP:-vast}
echo "self-imitation $name: driver $driver, $episodes episodes at start noise $noise ($(date))"
if [ ! -d dataset/self/$name ]; then
  $PY -m assignment.training.data.collect_dagger --policy $REPO/$driver --world-model $WORLD_MODEL \
    --teacher checkpoints/bc/step-050000.pt --out dataset/self/$name --episodes $episodes --workers ${WORKERS:-24} \
    --temperature $noise --execute $exec --teacher-prob 0 --seed $RANDOM >> runs/logs/self-$name.log 2>&1
  echo "collect $name exit $? ($(date +%H:%M)): $(grep '"mean_boxes"' runs/logs/self-$name.log | tail -n 1 | cut -c1-230)"
fi
$PY cluster/dagger_merge.py --rounds dataset/self/$name "$@" --out dataset/self/merged-$name --repeat ${REPEAT:-2} \
  --labels executed --min-final 4 2>&1 | tail -n 1 | cut -c1-300
$PY -m assignment.training.training.train_policy --cache dataset/self/merged-$name/cache \
  --latents dataset/self/merged-$name/latents --out checkpoints/policy/self-$name --init $REPO/${INIT:-$driver} \
  --context ${CONTEXT:-3} --max-sigma 0.04 --min-placed 4 --lr ${LR:-1e-4} --steps ${STEPS:-60000} --warmup 1000 \
  --save-every 100000 >> runs/logs/train-self-$name.log 2>&1
echo "finetune $name exit $? ($(date +%H:%M)): $(grep '"eval"' runs/logs/train-self-$name.log | tail -n 1 | cut -c1-200)"
rm -rf dataset/self/merged-$name   # a 6.5 GB copy of the demonstrations; the round folders are kept
[ "${EVALS:-1}" = 0 ] && { echo "self-imitation $name done without evaluation $(date)"; exit 0; }
for t in 0 0.5; do
  bash cluster/eval_step.sh $tagp-self-$name-temp$t-exec$exec checkpoints/policy/self-$name/policy.pt 300 0 \
    "{\"candidates\":1,\"temperature\":$t,\"execute\":$exec}" planners.temp:Planner ${WORKERS:-24}
done
echo "self-imitation $name done $(date)"
