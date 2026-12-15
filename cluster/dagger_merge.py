"""Training set for finetuning the policy on teacher-labelled on-policy data (collect_dagger.py).

Writes a cache folder and a latents folder in the format train_policy.py reads: the demonstration frames
first, unchanged, then every recorded on-policy block with the teacher's block as its action. The
normalization statistics of the demonstrations are kept, so a released policy can be finetuned (--init).
On-policy episodes get sigma 0 (they pass any --max-sigma filter) and can be listed --repeat times, which
makes them that many times more likely to be sampled (the demonstrations have about 3.5 M blocks).

  python cluster/dagger_merge.py --rounds dataset/dagger/round1 --out dataset/dagger/merged1 --repeat 4

Self-imitation (no teacher): --labels executed --min-final 4 lists only the on-policy episodes that ended with
all four boxes stacked, with the blocks the policy itself executed as their actions. They get placed = 4, so
train_policy.py --min-placed 4 trains on the full-stack demonstrations plus the policy's own successes.
"""
import argparse
import glob
import json
from pathlib import Path
import shutil

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--cache', type=Path, default=Path('dataset/derived/jepa-cache-4cube-20k'))
p.add_argument('--latents', type=Path, default=Path('dataset/derived/latents-smwm-c3'))
p.add_argument('--rounds', type=Path, nargs='+', required=True, help='Folders written by collect_dagger.py')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--repeat', type=int, default=1)
p.add_argument('--min-length', type=int, default=4)
p.add_argument('--labels', choices=('label', 'executed'), default='label',
               help='Action of an on-policy block: the teacher label (DAgger) or the block that was executed')
p.add_argument('--min-final', type=int, default=None,
               help='List only on-policy episodes that ENDED with at least this many boxes stacked')
args = p.parse_args()

index = json.loads((args.cache/'index.json').read_text())
stats = json.loads((args.latents/'latents.json').read_text())
total, dim, adim = index['frames'], stats['dim'], index['action_dim']


def read(path):
    """The arrays of one shard, in memory. Open .npz handles are not kept: five rounds are more than 1024 files."""
    with np.load(path) as s:
        return {k: s[k] for k in ('z', args.labels, 'start', 'length', 'scene_seed', 'max_placed', 'final_placed', 'teacher')}


shards = [read(f) for r in args.rounds for f in sorted(glob.glob(str(r/'r*.npz')))]
if not shards:
    raise SystemExit('no shards found')
extra = sum(len(s['z']) for s in shards)
(args.out/'cache').mkdir(parents=True, exist_ok=True)
(args.out/'latents').mkdir(parents=True, exist_ok=True)
for src, dst, dtype, width in ((args.cache/'actions.f32', args.out/'cache'/'actions.f32', np.float32, adim),
                               (args.latents/'latents.f16', args.out/'latents'/'latents.f16', np.float16, dim)):
    shutil.copyfile(src, dst)
    with open(dst, 'ab') as f:
        for s in shards:
            f.write(np.ascontiguousarray(s[args.labels if dtype == np.float32 else 'z'], dtype).reshape(-1, width).tobytes())
    assert dst.stat().st_size == (total+extra)*width*np.dtype(dtype).itemsize, dst
episodes, row, kept, blocks = list(index['episodes']), total, 0, 0
for n, s in enumerate(shards):
    for i, (start, length) in enumerate(zip(s['start'].tolist(), s['length'].tolist())):
        final = int(s['final_placed'][i])
        if length >= args.min_length and (args.min_final is None or final >= args.min_final):
            # the last recorded block of an episode is never a training target
            entry = dict(episode_id=f'dagger-{n}-{i}', root='dagger', split='train', scene_seed=int(s['scene_seed'][i]),
                         start=row+start, length=length, sigma=0., outcome='dagger',
                         placed=int(s['max_placed'][i]) if args.min_final is None else final,
                         control_steps=index['stride']*(length-1))
            episodes += [entry]*args.repeat
            kept, blocks = kept+1, blocks+length-1
    row += len(s['z'])
index.update(frames=total+extra, episodes=episodes, dagger=dict(rounds=[str(r) for r in args.rounds], episodes=kept,
                                                               blocks=blocks, repeat=args.repeat))
stats.update(frames=total+extra, cache=str(args.out/'cache'))
(args.out/'cache'/'index.json').write_text(json.dumps(index))
(args.out/'latents'/'latents.json').write_text(json.dumps(stats))
placed = np.concatenate([s['max_placed'] for s in shards])
final = np.concatenate([s['final_placed'] for s in shards])
print(json.dumps(dict(on_policy_episodes=kept, on_policy_blocks=blocks, repeat=args.repeat, demonstration_frames=total,
                      collected=len(placed), reached_4=round(float((placed >= 4).mean()), 3),
                      ended_with_4=round(float((final >= 4).mean()), 3),
                      mean_boxes=round(float(placed.mean()), 3), teacher_drove=round(float(np.concatenate(
                          [s['teacher'] for s in shards]).mean()), 3))))
