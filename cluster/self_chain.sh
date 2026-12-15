#!/bin/bash
# Several rounds of self-imitation in a row (cluster/self_round.sh), deciding by itself who drives the next round.
# usage: self_chain.sh <line name> <first driving policy> <its mean boxes at start noise 0> <rounds> <episodes per round>
# After a round the new policy drives the next one unless it scored more than 0.10 boxes below the best policy of
# the line so far (300 validation scenes, start noise 0); then the best policy drives again. The own successes of
# all rounds are kept in the training set. At the end the best policy is evaluated on the seeds in FINAL_SEEDS
# (default "2 3"; start noise 0). Environment as for self_round.sh.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
line=$1; driver=$2; best_score=$3; rounds=$4; episodes=$5
best=$driver; earlier=""; tagp=${TAGP:-vast}
for r in $(seq 1 $rounds); do
  name=$line-r$r
  bash cluster/self_round.sh $name $driver $episodes $earlier
  earlier="$earlier dataset/self/$name"
  new=checkpoints/policy/self-$name/policy.pt
  score=$(tail -n 1 runs/logs/eval-$tagp-self-$name-temp0-exec${EXEC:-2}.log 2>/dev/null | sed -n 's/.*mean boxes \([0-9.]*\).*/\1/p')
  if [ -z "$score" ] || [ ! -f $new ]; then echo "chain $line: round $r gave no result, stopping"; break; fi
  if awk "BEGIN{exit !($score > $best_score)}"; then best=$new; best_score=$score; fi
  if awk "BEGIN{exit !($score >= $best_score-0.10)}"; then driver=$new; else driver=$best; fi
  echo "chain $line: round $r scored $score; best so far $best_score ($best); next driver $driver"
done
echo "chain $line: rounds done $(date); best $best_score ($best)"
echo $best > runs/setup/best-$line.txt
[ -n "${FINAL_SEEDS-2 3}" ] && bash cluster/eval_step.sh $tagp-self-$line-best-temp0-exec${EXEC:-2}-seeds "$best" 300 "${FINAL_SEEDS-2 3}" \
  "{\"candidates\":1,\"temperature\":0,\"execute\":${EXEC:-2}}" planners.temp:Planner ${WORKERS:-24}
echo "chain $line done $(date)"
