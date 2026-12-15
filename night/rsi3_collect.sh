#!/bin/bash
# Self-improvement with grasps by box width, collector (one per node). The current policy (runs/rsi3/current.txt:
# "<version> <policy.pt> <extra fastsim options>") drives random training-split scenes with the placement correction
# and the extra options (the grasp corrections; box identity from the camera), start
# noise NOISE (default 0.25); latents, executed blocks, outcomes and the simulator state are recorded in
# dataset/rsi3/<version>-<node>-<time>. Between batches it picks up a newer current.txt and runs the held-out
# evaluations asked for in runs/rsi3/eval-<name>.want (one line: "<policy.pt> <extra fastsim options>"; 600 scenes,
# start noise 0). Stop: touch runs/rsi3/STOP
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
node=$(hostname -s); S=checkpoints/scene/${SCENE:-s1}/scene.pt
echo "[rsi3 collect $node] started $(date)"
while [ ! -f runs/rsi3/STOP ]; do
  for want in runs/rsi3/eval-*.want; do
    [ -f "$want" ] || continue
    v=$(basename $want .want); v=${v#eval-}
    if mkdir runs/rsi3/eval-$v.claim 2>/dev/null; then
      read policy opts < $want
      $PY night/fastsim.py --policy $policy --scene $S --servo-gain 0.5 $opts --out runs/fast/cf-rsi3-$v \
        --scene-list dataset/confirm/seeds.txt --workers 26 --noise 0 --execute 2 > runs/logs/rsi3-eval-$v.log 2>&1
      echo "$(date '+%m-%d %H:%M') heldout $v $node $(tail -n 2 runs/logs/rsi3-eval-$v.log | head -n 1)" >> runs/rsi3/progress.txt
      continue 2
    fi
  done
  read ver policy opts < runs/rsi3/current.txt
  out=dataset/rsi3/$ver-$node-$(date +%d%H%M%S)
  $PY night/fastsim.py --policy $policy --scene $S --servo-gain 0.5 $opts --out $out --episodes ${EPISODES:-300} --workers 26 \
    --noise ${NOISE:-0.25} --execute 2 --record --seed $(( $(date +%s) % 1000000 * 10 + ${node: -1} )) \
    > runs/logs/rsi3-collect-$node.log 2>&1
  echo "$(date '+%m-%d %H:%M') collect $ver $node $(tail -n 2 runs/logs/rsi3-collect-$node.log | head -n 1)" >> runs/rsi3/progress.txt
done
echo "[rsi3 collect $node] stopped $(date)"
