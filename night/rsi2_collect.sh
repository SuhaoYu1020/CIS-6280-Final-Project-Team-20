#!/bin/bash
# Self-improvement with scene features, collector (one per node). The current policy (runs/rsi2/current.txt:
# "<version> <policy.pt>") reads SceneNet's features next to the latent and drives random training-split scenes with
# the placement correction on (start noise NOISE, default 0.25); latents, executed blocks, outcomes and the
# simulator state are recorded. Between batches it picks up a newer policy and runs the held-out evaluations the
# learner asks for (runs/rsi2/eval-<version>.want: 600 scenes, start noise 0). Stop: touch runs/rsi2/STOP
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
node=$(hostname -s); S=checkpoints/scene/${SCENE:-s1}/scene.pt
echo "[rsi2 collect $node] started $(date)"
while [ ! -f runs/rsi2/STOP ]; do
  read ver policy < runs/rsi2/current.txt
  for want in runs/rsi2/eval-*.want; do
    [ -f "$want" ] || continue
    v=$(basename $want .want); v=${v#eval-}
    if mkdir runs/rsi2/eval-$v.claim 2>/dev/null; then
      $PY night/fastsim.py --policy $(cat $want) --scene $S --servo-gain 0.5 --out runs/fast/cf-rsi2-$v \
        --scene-list dataset/confirm/seeds.txt --workers 26 --noise 0 --execute 2 > runs/logs/rsi2-eval-$v.log 2>&1
      echo "$(date '+%m-%d %H:%M') heldout $v $node $(tail -n 2 runs/logs/rsi2-eval-$v.log | head -n 1)" >> runs/rsi2/progress.txt
      continue 2
    fi
  done
  out=dataset/rsi2/$ver-$node-$(date +%d%H%M%S)
  $PY night/fastsim.py --policy $policy --scene $S --servo-gain 0.5 --out $out --episodes ${EPISODES:-300} --workers 26 \
    --noise ${NOISE:-0.25} --execute 2 --record --seed $(( $(date +%s) % 1000000 * 10 + ${node: -1} )) \
    > runs/logs/rsi2-collect-$node.log 2>&1
  echo "$(date '+%m-%d %H:%M') collect $ver $node $(tail -n 2 runs/logs/rsi2-collect-$node.log | head -n 1)" >> runs/rsi2/progress.txt
done
echo "[rsi2 collect $node] stopped $(date)"
