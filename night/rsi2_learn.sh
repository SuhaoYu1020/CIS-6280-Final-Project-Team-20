#!/bin/bash
# Self-improvement with scene features, learner (one node, next to its collector). Whenever NEW (default 2000) new
# episodes exist: training set = every own episode that ended with four boxes (collected with or without features;
# the feature columns come from the recorded simulator state), finetune the current policy on it, publish the next
# version and ask for its held-out evaluation. Stop: touch runs/rsi2/STOP.   Environment: NEW, STEPS (30000), LR (1e-4)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
M=/tmp/$USER/rsi2-merged
count() { cat dataset/rsi2/*/results.jsonl 2>/dev/null | wc -l; }
last=${START_COUNT:-0}
echo "[rsi2 learn] started $(date)"
while [ ! -f runs/rsi2/STOP ]; do
  until [ $(( $(count) - last )) -ge ${NEW:-2000} ] || [ -f runs/rsi2/STOP ]; do sleep 60; done
  [ -f runs/rsi2/STOP ] && break
  last=$(count)
  read ver policy < runs/rsi2/current.txt
  next=v$(( ${ver#v} + 1 ))
  rm -rf $M
  line=$($PY night/align_merge.py --features scene --out $M --quantile 1 --own dataset/rsi dataset/scene dataset/rsi2 2>&1 | tail -n 1)
  echo "$(date '+%m-%d %H:%M') merge for $next: $line" >> runs/rsi2/progress.txt
  $PY -m assignment.training.training.train_policy --cache $M/cache --latents $M/latents --out checkpoints/policy/rsi2-$next \
    --context 3 --max-sigma 0.04 --min-placed 4 --root own --init $policy --lr ${LR:-1e-4} --steps ${STEPS:-30000} --warmup 1000 \
    --save-every 1000000 > runs/logs/train-rsi2-$next.log 2>&1
  code=$?
  rm -rf $M
  if [ $code = 0 ] && [ -f checkpoints/policy/rsi2-$next/policy.pt ]; then
    echo "$next $REPO/checkpoints/policy/rsi2-$next/policy.pt" > runs/rsi2/current.txt.new && mv runs/rsi2/current.txt.new runs/rsi2/current.txt
    echo "$(date '+%m-%d %H:%M') published $next (from $ver, $last episodes collected so far)" >> runs/rsi2/progress.txt
    echo "$REPO/checkpoints/policy/rsi2-$next/policy.pt" > runs/rsi2/eval-$next.want
  else
    echo "$(date '+%m-%d %H:%M') training of $next failed (exit $code)" >> runs/rsi2/progress.txt
    sleep 300
  fi
done
echo "[rsi2 learn] stopped $(date)"
