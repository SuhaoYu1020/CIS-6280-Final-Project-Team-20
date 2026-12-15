"""Training set for a policy that sees the alignment features (night/align.py) next to the frozen latent.

The latents file gets five extra columns [has, valid, dx, dy, dz]:
  course demonstrations      zeros (stored without simulator state: has = 0)
  own episodes               from the recorded simulator state, with Gaussian noise of --noise-mm on the offsets (the
                             size of AlignNet's error; at test time the features come from the camera frame)
  pushed scripted episodes   the same; their labels are the controller's clean actions, which show how to bring a
                             misaligned box back over the tower
Own episodes are kept by outcome (ended with four boxes, largest placement offset at most the
--quantile among the own full stacks), scripted ones if they ended with four boxes. Every kept episode gets
placed = 4 and sigma = 0, so train_policy.py --min-placed 4 trains on the full-stack course demonstrations plus these.
The mean/std of the extra columns are 0/1 (they are stored in their own units).
"""
import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--cache', type=Path, default=os.environ.get('CACHE'))
p.add_argument('--latents', type=Path, default=os.environ.get('LATENTS'))
p.add_argument('--own', type=Path, nargs='*', default=[Path('dataset/rsi')], help='Folders whose subfolders hold fastsim shards')
p.add_argument('--scripted', type=Path, nargs='*', default=[], help='Folders with collect_scripted.py shards that have state')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--repeat', type=int, default=2)
p.add_argument('--scripted-repeat', type=int, default=2)
p.add_argument('--quantile', type=float, default=.5)
p.add_argument('--noise-mm', type=float, default=3.)
p.add_argument('--min-length', type=int, default=4)
p.add_argument('--features', choices=('align', 'scene', 'scene+group', 'scene+group+reach'), default='align',
               help='align: 5 alignment features (night/align.py); scene: 11 scene features (night/scene.py); '
                    'scene+group: those and the 5 box-group features of night/grip.py (width and material of the box '
                    'that the hand reaches for or holds, from the scene configuration); scene+group+reach: also the '
                    'four numbers ReachNet reads (offset of the free hand to the box it comes down on), with 1 mm noise')
p.add_argument('--consistent-grasps', action='store_true',
               help='With scene+group: write anchor_mask.npy that leaves out, in own episodes, the frames around every '
                    'grasp that was not made the way the demonstrations grasp this box (finger targets at the lift more '
                    'than --grasp-rad from the configuration for its group, or the hand more than --grasp-mm from the '
                    'position for its width). The policy then learns how to grasp only from consistent examples.')
p.add_argument('--dagger', action='store_true',
               help='Own shards with `label` (fastsim.py --learner-prob): train on the labels (the corrected blocks) '
                    'instead of the executed ones, and keep learner episodes that did not end with four boxes up '
                    'to the block in which a lifted box was lost (before it the labels say what should have been done)')
p.add_argument('--no-learner', action='store_true',
               help='Leave out own episodes in which the policy drove without the grasp corrections '
                    '(fastsim.py --learner-prob: per-episode flag `learner`)')
p.add_argument('--sixty-as-55', action='store_true',
               help='With scene+group: 60 mm boxes get the group of 55 mm ones (purple: purple 55), as '
                    'fastsim.py --grip-map 2:1,5:4 does at test time')
p.add_argument('--grasp-rad', type=float, default=.3)
p.add_argument('--grasp-mm', type=float, default=6.)
p.add_argument('--scripted-root', default='scripted', help="Source name of the scripted episodes (train_policy.py --root)")
args = p.parse_args()
if args.features.startswith('scene'):
    from scene import FEATURES, features_from_state as scene_features   # noqa: E402
else:
    from align import FEATURES, features_from_state as scene_features   # noqa: E402
if args.features.startswith('scene+group'):
    from grip import GROUP_FEATURES, REACH_FEATURES, box_props, group, group_features, reach_features   # noqa: E402
    from grip import FingerTracker   # noqa: E402
    FEATURES += GROUP_FEATURES+(REACH_FEATURES if args.features.endswith('reach') else 0)
    props = {}
    grip_table = dict(np.load(Path(__file__).resolve().parents[1]/'checkpoints/scene/grip_table.npz', allow_pickle=True))
grasp_count = dict(grasps=0, consistent=0)
dagger_count = dict(learner=0, truncated=0)


def grasp_mask(shard):
    """(frames,) bool for one own shard: False around the grasps that differ from the demonstrations' for the box."""
    keep = np.ones(len(shard['state']), bool)
    for start, n, seed in zip(shard['start'].tolist(), shard['length'].tolist(), shard['scene_seed'].tolist()):
        st, a = shard['state'][start:start+n], shard['executed'][start:start+n].reshape(n, 5, -1)
        xyz, hand, held, member = st[:, :12].reshape(n, 4, 3), st[:, 12:15], st[:, 15:19] > .5, st[:, 19:23] > .5
        tr, targets = FingerTracker(grip_table), []
        for b in a:
            targets.append(tr.targets.copy())
            tr.update(b)
        for j in range(4):
            g = held[:, j] & ~member[:, j]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], g.astype(int), [0]])))
            for t, e in zip(edges[::2].tolist(), edges[1::2].tolist()):     # every grip of this box
                if e-t < 2 or t < 5:
                    continue
                up = xyz[t:e, j, 2] > xyz[t, j, 2]+.05
                lift = t+int(np.argmax(up)) if up.any() else min(t+8, n-1)
                grp = props[seed][j]
                moved = np.linalg.norm(xyz[t-4, j, :2]-xyz[0, j, :2]) > .01     # not in its start slot: no reference
                ok = (not moved and np.linalg.norm(targets[lift]-grip_table['table'][grp]) < args.grasp_rad
                      and np.linalg.norm(1e3*(hand[t-4, :2]-xyz[t-4, j, :2])-grip_table['reach'][grp]) < args.grasp_mm)
                grasp_count['grasps'] += 1
                grasp_count['consistent'] += int(ok)
                if not ok:     # chunks of 16 blocks that contain blocks from 10 before the grip to 2 after the lift
                    keep[start+max(0, t-10-15):start+min(n, lift+3)] = False
    return keep


def features_from_state(shard, noise_mm, rng):
    feats = scene_features(shard['state'], noise_mm, rng)
    if not args.features.startswith('scene+group'):
        return feats
    extra = np.zeros((len(feats), GROUP_FEATURES), np.float32)
    for start, length, seed in zip(shard['start'].tolist(), shard['length'].tolist(), shard['scene_seed'].tolist()):
        if seed not in props:
            props[seed] = [(4 if m == 'purple' else 1) if args.sixty_as_55 and w == 60 else group(m, w)
                           for m, w, _ in box_props(seed)[1]]
        extra[start:start+length] = group_features(shard['state'][start:start+length], props[seed])
    if args.features.endswith('reach'):
        extra = np.concatenate([extra, reach_features(shard['state'], 1., rng)], 1)
    return np.concatenate([feats, extra], 1)


rng = np.random.default_rng(0)
index = json.loads((args.cache/'index.json').read_text())
stats = json.loads((args.latents/'latents.json').read_text())
total, dim, adim = index['frames'], stats['dim'], index['action_dim']
old = lambda f: time.time()-os.path.getmtime(f) > 60


def read(path, keys, optional=()):
    """The arrays of one shard, in memory (open .npz handles are not kept: many rounds are more than 1024 files);
    None if the shard was written without simulator state."""
    with np.load(path) as s:
        if not all(k in s.files for k in keys):
            return None
        return {k: s[k] for k in tuple(keys)+tuple(k for k in optional if k in s.files)}


def first_loss(state):
    """Block in which a box that had been lifted 5 cm is no longer held without having joined the tower, or None."""
    n = len(state)
    xyz, held, member = state[:, :12].reshape(n, 4, 3), state[:, 15:19] > .5, state[:, 19:23] > .5
    best = None
    for j in range(4):
        g = held[:, j] & ~member[:, j]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], g.astype(int), [0]])))
        for t, e in zip(edges[::2].tolist(), edges[1::2].tolist()):
            if (xyz[t:e, j, 2] > xyz[t, j, 2]+.05).any() and not member[e:min(e+6, n), j].any():
                best = e if best is None else min(best, e)
                break
    return best


common = ('z', 'state', 'start', 'length', 'scene_seed', 'final_placed')
own = [read(f, common+('executed', 'offset_max'), ('label', 'learner')) for d in args.own
       for f in sorted(glob.glob(str(d/'*'/'r*.npz')), key=os.path.getmtime) if old(f)]
own = [s for s in own if s is not None]
scr = [read(f, common+('label',)) for d in args.scripted for f in sorted(glob.glob(str(d/'r*.npz'))) if old(f)]
scr = [s for s in scr if s is not None]
final = np.concatenate([s['final_placed'] for s in own]) if own else np.zeros(0)
worst = np.concatenate([s['offset_max'] for s in own]) if own else np.zeros(0)
full = (final >= 4) & np.isfinite(worst)
limit = float(np.quantile(worst[full], args.quantile)) if args.quantile < 1 and full.any() else float('inf')
keep_own = full & (worst <= limit)

(args.out/'cache').mkdir(parents=True, exist_ok=True)
(args.out/'latents').mkdir(parents=True, exist_ok=True)
# actions: the demonstrations, then own executed blocks, then the scripted clean labels
with open(args.out/'cache'/'actions.f32', 'wb') as f:
    src = np.memmap(args.cache/'actions.f32', np.float32, 'r')
    for a in range(0, len(src), 1 << 26):
        f.write(src[a:a+(1 << 26)].tobytes())
    for s in own:
        f.write(np.ascontiguousarray(s['label'] if args.dagger and 'label' in s else s['executed'], np.float32).reshape(-1, adim).tobytes())
    for s in scr:
        f.write(np.ascontiguousarray(s['label'], np.float32).reshape(-1, adim).tobytes())
# latents with the feature columns
with open(args.out/'latents'/'latents.f16', 'wb') as f:
    src = np.memmap(args.latents/'latents.f16', np.float16, 'r', shape=(total, dim))
    for a in range(0, total, 1 << 19):
        part = np.asarray(src[a:a+(1 << 19)])
        f.write(np.concatenate([part, np.zeros((len(part), FEATURES), np.float16)], 1).tobytes())
    masks = [np.ones(total, bool)]
    for s in own+scr:
        feats = features_from_state(s, args.noise_mm, rng)
        f.write(np.concatenate([s['z'].astype(np.float16), feats.astype(np.float16)], 1).tobytes())
        if args.consistent_grasps:
            masks.append(grasp_mask(s) if 'executed' in s else np.ones(len(s['z']), bool))
    if args.consistent_grasps:
        np.save(args.out/'anchor_mask.npy', np.concatenate(masks))
episodes, row, n, kept, kept_scr = list(index['episodes']), total, 0, 0, 0
for group, name, repeat in ((own, 'own', args.repeat), (scr, 'scripted', args.scripted_repeat)):
    for k, s in enumerate(group):
        for i, (start, length) in enumerate(zip(s['start'].tolist(), s['length'].tolist())):
            ok = keep_own[n] if name == 'own' else int(s['final_placed'][i]) >= 4
            if name == 'own':
                n += 1
                if args.no_learner and 'learner' in s and s['learner'][i]:
                    ok = False
                elif args.dagger and not ok and 'learner' in s and s['learner'][i]:
                    cut = first_loss(s['state'][start:start+length])
                    if cut is not None and cut >= 40:      # a failed learner episode: its part before the loss
                        ok, length = True, cut
                        dagger_count['truncated'] += 1
                dagger_count['learner'] += int('learner' in s and bool(s['learner'][i]))
            if ok and length >= args.min_length:
                entry = dict(episode_id=f'{name}-{k}-{i}', root=name if name == 'own' else args.scripted_root, split='train',
                             scene_seed=int(s['scene_seed'][i]),
                             start=row+start, length=length, sigma=0., outcome=name, placed=4,
                             control_steps=index['stride']*(length-1))
                episodes += [entry]*repeat
                kept, kept_scr = kept+(name == 'own'), kept_scr+(name == 'scripted')
        row += len(s['z'])
index.update(frames=row, episodes=episodes)
stats.update(frames=row, dim=dim+FEATURES, mean=list(stats['mean'])+[0.]*FEATURES, std=list(stats['std'])+[1.]*FEATURES,
             cache=str(args.out/'cache'), align_features=FEATURES)
(args.out/'cache'/'index.json').write_text(json.dumps(index))
(args.out/'latents'/'latents.json').write_text(json.dumps(stats))
print(json.dumps(dict(own_collected=len(final), own_full=int(full.sum()), own_kept=kept, offset_limit_mm=round(limit, 1),
                      scripted_collected=int(sum(len(s['length']) for s in scr)), scripted_kept=kept_scr,
                      frames=row, latent_dim=dim+FEATURES, **grasp_count, **dagger_count)))
