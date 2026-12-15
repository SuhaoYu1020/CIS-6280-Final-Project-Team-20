#!/bin/bash
# Self-improvement loop, collector (one per node): the current policy (runs/rsi/current.txt: "<version> <policy.pt>")
# drives random training-split scenes in batches; latents, executed blocks, outcomes, simulator state and the
# placement offsets are recorded (night/fastsim.py --record). Between batches it picks up a newer policy, and it
# runs a held-out evaluation (600 scenes, start noise 0) when the learner asks for one (runs/rsi/eval-<version>.want).
# Stop all collectors: touch runs/rsi/STOP        Environment: EPISODES (per batch, default 300), NOISE (default 0.25)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
node=$(hostname -s); n=0
mkdir -p runs/rsi dataset/rsi runs/fast
echo "[rsi collect $node] started $(date)"
while [ ! -f runs/rsi/STOP ]; do
  read ver policy < runs/rsi/current.txt
  for want in runs/rsi/eval-*.want; do   # a held-out evaluation nobody has taken yet
    [ -f "$want" ] || continue
    v=$(basename $want .want); v=${v#eval-}
    if mkdir runs/rsi/eval-$v.claim 2>/dev/null; then
      p=$(cat $want)
      $PY night/fastsim.py --policy $p --out runs/fast/cf-rsi-$v --scene-list dataset/confirm/seeds.txt --workers 26 \
        --noise 0 --execute 2 > runs/logs/rsi-eval-$v.log 2>&1
      echo "$(date '+%m-%d %H:%M') heldout $v $node $(tail -n 2 runs/logs/rsi-eval-$v.log | head -n 1)" >> runs/rsi/progress.txt
      continue 2
    fi
  done
  n=$((n+1)); out=dataset/rsi/$ver-$node-$(date +%d%H%M%S)
  $PY night/fastsim.py --policy $policy --out $out --episodes ${EPISODES:-300} --workers 26 --noise ${NOISE:-0.25} \
    --execute 2 --record --seed $(( $(date +%s) % 1000000 * 10 + ${node: -1} )) > runs/logs/rsi-collect-$node.log 2>&1
  echo "$(date '+%m-%d %H:%M') collect $ver $node $(tail -n 2 runs/logs/rsi-collect-$node.log | head -n 1)" >> runs/rsi/progress.txt
done
echo "[rsi collect $node] stopped $(date)"
