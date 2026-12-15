"""The grasp configuration that the demonstrations use depends on the box, and the policy cannot see the box well
enough to choose it.

The demonstration controller closes the hand to a finger configuration calibrated per box width (50, 55, 60 mm) and
material (the heavy, slippery purple boxes get more flexion). The policy uses the 50 mm configuration for most
boxes: a 60 mm box gripped with it ends in the tower in 85% of the grips (45-73% for tall purple boxes), with the
right configuration in 93-95%.

The finger actions are increments of the joint targets (0.15 rad per unit and control step, clipped to the actuator
range), so the targets follow exactly from the executed actions (FingerTracker), and a controller on top of the
policy can move them to the demonstrations' configuration for the box in the hand (GripServo).

  python night/grip.py --out checkpoints/scene/grip_table.npz dataset/scripted-probe    # the table from demonstrations
  python night/grip.py --check dataset/rsi2/v2-*                                         # the policy against it
"""
import argparse
import glob
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FINGER_SCALE = .15     # rad per action unit and control step (cube_pick/sharpa.py)
WIDTHS = (50, 55, 60)
GROUPS = 5            # width 50, 55, 60 (60 mm: every material); purple 50, purple 55


def box_props(seed):
    """Scene seed -> per object (start slot order of the environment): (material, width mm, height mm)."""
    sys.path.insert(0, str(ROOT))
    from cube_pick.varied_boxes import varied_box_scene
    return seed, [(o.material, int(round(1e3*o.size[0])), int(round(1e3*o.size[2]))) for o in varied_box_scene(seed).objects]


def group(material, width):
    """Row of the table: the 60 mm boxes share one configuration, the narrower ones differ for purple."""
    return WIDTHS.index(width)+(3 if material == 'purple' and width < 60 else 0)


GROUP_FEATURES = 5     # [valid, width 50, width 55, width 60, purple] of the box the hand reaches for or holds
REACH_USUAL, REACH_NEAR, REACH_HIGH = (9.3, 40.0), 50., 200.   # as night/reach.py


def group_onehot(g):
    out = np.zeros(GROUP_FEATURES, np.float32)
    g = 2 if g == 5 else g
    if g is not None and g >= 0:
        out[0], out[1+g % 3], out[4] = 1, 1, float(g >= 3)
    return out


def current_box(states):
    """(N, 25) simulator snapshots -> (N,) index of the box that the hand holds (not yet part of the tower) or, with
    a free hand, comes down on (night/reach.py: within 5 cm of the usual position, up to 20 cm above); -1: none."""
    n = len(states)
    xyz, hand, held, member = states[:, :12].reshape(n, 4, 3), states[:, 12:15], states[:, 15:19] > .5, states[:, 19:23] > .5
    carried = held & ~member
    out = np.full(n, -1, np.int64)
    one = carried.sum(1) == 1
    out[one] = carried[one].argmax(1)
    free = ~held & ~member & (xyz[:, :, 2] < .1)
    d = np.linalg.norm(1e3*(hand[:, None, :2]-xyz[:, :, :2])-np.array(REACH_USUAL), axis=2)
    d[~free] = np.inf
    j = d.argmin(1)
    dz = 1e3*(hand[:, 2]-xyz[np.arange(n), j, 2])
    reach = ~carried.any(1) & (d.min(1) < REACH_NEAR) & (dz > 0) & (dz < REACH_HIGH)
    out[reach] = j[reach]
    return out


REACH_FEATURES = 4     # [valid, dx, dy, dz] / 50 mm: hand point minus the box the free hand comes down on (ReachNet)


def reach_features(states, noise_mm=0., rng=None):
    """(N, 25) snapshots -> (N, 4): what ReachNet reads from the frame (night/reach.py), from the simulator state."""
    n = len(states)
    xyz, hand, held, member = states[:, :12].reshape(n, 4, 3), states[:, 12:15], states[:, 15:19] > .5, states[:, 19:23] > .5
    free = ~held & ~member & (xyz[:, :, 2] < .1)
    d = np.linalg.norm(1e3*(hand[:, None, :2]-xyz[:, :, :2])-np.array(REACH_USUAL), axis=2)
    d[~free] = np.inf
    j = d.argmin(1)
    off = 1e3*(hand-xyz[np.arange(n), j])
    valid = ~(held & ~member).any(1) & (d.min(1) < REACH_NEAR) & (off[:, 2] > 0) & (off[:, 2] < REACH_HIGH)
    out = np.zeros((n, REACH_FEATURES), np.float32)
    out[valid, 0] = 1
    out[valid, 1:] = off[valid]/50.
    if noise_mm and rng is not None:
        out[:, 1:] += out[:, :1]*rng.normal(0, noise_mm/50., (n, 3)).astype(np.float32)
    return out


def group_features(states, groups):
    """(N, 25) snapshots of one episode and the groups of its four boxes -> (N, 5) features."""
    box = current_box(states)
    out = np.zeros((len(states), GROUP_FEATURES), np.float32)
    g = np.asarray(groups)[np.maximum(box, 0)]
    ok = box >= 0
    out[ok, 0] = 1
    out[ok, 1+g[ok] % 3] = 1
    out[ok, 4] = g[ok] >= 3
    return out


class FingerTracker:
    """Finger joint targets from the executed actions."""

    def __init__(self, table):
        self.low, self.high = table['low'], table['high']
        self.targets = table['reference'].copy()

    def update(self, block):
        for a in np.clip(block[:, 3:], -1, 1):
            self.targets = np.clip(self.targets+FINGER_SCALE*a, self.low, self.high)


def servo_step(targets, goal, gain, block, limit=1.):
    """Finger actions of a block (5, 22) that move the targets a share `gain` of the way to `goal` within the block,
    on top of what the block already does."""
    after = targets+FINGER_SCALE*np.clip(block[:, 3:], -1, 1).sum(0)
    step = gain*(goal-after)/FINGER_SCALE/len(block)
    out = block.copy()
    out[:, 3:] = np.clip(out[:, 3:]+np.clip(step, -limit, limit)[None], -1, 1)
    return out


def grasps(folders, limit=10**9, constants=None):
    """Every first grip of a box in recorded rollouts: scene seed, object, joined, finger targets at the lift."""
    rows, vecs = [], []
    files = [f for folder in folders for f in sorted(glob.glob(str(folder)+'/r*.npz'))][:limit]
    for f in files:
        with np.load(f) as s:
            if 'state' not in s.files:
                continue
            state, ex, starts, lengths, seeds = s['state'], s['executed'], s['start'].tolist(), s['length'].tolist(), s['scene_seed'].tolist()
        for start, n, seed in zip(starts, lengths, seeds):
            st, a = state[start:start+n], ex[start:start+n].reshape(n, 5, 25)
            xyz, held, member = st[:, :12].reshape(n, 4, 3), st[:, 15:19] > .5, st[:, 19:23] > .5
            tr, targets = FingerTracker(constants), []
            for b in a:               # the state of block t is seen before block t is executed
                targets.append(tr.targets.copy())
                tr.update(b)
            targets = np.array(targets)
            for j in range(4):
                g = held[:, j] & ~member[:, j]
                if not g.any():
                    continue
                t = int(np.argmax(g))
                up = xyz[t:, j, 2] > xyz[t, j, 2]+.05
                if t < 5 or not up.any():
                    continue
                lift = t+int(np.argmax(up))
                rows.append((seed, j, bool(member[t:, j].any()), int(member[t].sum())))
                vecs.append(targets[lift])
    return rows, np.array(vecs)


def constants_from_env():
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    sys.path.insert(0, str(ROOT))
    from cube_pick.varied_boxes import VariedBoxEnv
    env = VariedBoxEnv(seed=1000001, resolution=64)
    env.reset()
    out = dict(low=env.low[3:].astype(np.float64), high=env.high[3:].astype(np.float64), reference=env.targets[3:].astype(np.float64),
               joints=np.array(env.joint_names[3:]))
    env.close()
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+')
    p.add_argument('--out', type=Path, default=None, help='Build the table from demonstration rollouts and save it here')
    p.add_argument('--check', action='store_true', help='Compare rollouts with the table')
    p.add_argument('--table', type=Path, default=ROOT/'checkpoints/scene/grip_table.npz')
    p.add_argument('--limit', type=int, default=10**9)
    args = p.parse_args()
    np.set_printoptions(precision=2, suppress=True, linewidth=250)
    const = constants_from_env() if args.out else dict(np.load(args.table, allow_pickle=True))
    rows, vecs = grasps(args.folders, args.limit, const)
    with ProcessPoolExecutor(12) as pool:
        cfg = dict(pool.map(box_props, sorted({r[0] for r in rows}), chunksize=16))
    props = [cfg[r[0]][r[1]] for r in rows]
    g = np.array([group(m, w) for m, w, _ in props]); tall = np.array([h > 70 for _, _, h in props]); ok = np.array([r[2] for r in rows])
    if args.out:
        table = np.stack([vecs[g == k].mean(0) for k in range(GROUPS)])
        print('finger targets at the lift in the demonstrations, spread inside a group (rad, largest joint):')
        for k in range(GROUPS):
            m = g == k
            print(f'  group {k} ({"purple" if k >= 3 else "other / all 60 mm"}, width {WIDTHS[k % 3]}): n {m.sum():4d}  std max {vecs[m].std(0).max():.3f}  '
                  f'short minus tall, largest {np.abs(vecs[m & ~tall].mean(0)-vecs[m & tall].mean(0)).max():.3f}  distance to group 0 {np.linalg.norm(table[k]-table[0]):.2f}')
        np.savez(args.out, table=table, **const)
        print('saved', args.out, '| joints', len(const['joints']))
        return
    table = const['table']
    d_own = np.linalg.norm(vecs-table[g], axis=1)
    nearest = np.argmin(np.linalg.norm(vecs[:, None]-table[None], axis=2), axis=1)
    print(f'{len(rows)} first grips that lifted the box, joined {ok.mean():.1%}; the configuration nearest to the policy\'s is the right one in {np.mean(nearest == g):.1%}')
    for k in range(GROUPS):
        m = g == k
        print(f'  group {k} ({"purple" if k >= 3 else "other / all 60"}, width {WIDTHS[k % 3]}): n {m.sum():4d}  joined {ok[m].mean():.0%} | the policy uses the configuration of group: ' +
              '  '.join(f'{c}: {np.mean(nearest[m] == c):.0%} (joined {ok[m & (nearest == c)].mean():.0%})' for c in range(GROUPS) if (m & (nearest == c)).sum() >= 15))
    edges = [0, .15, .3, .6, 1.2, 9]
    print('  distance of the finger targets at the lift to the demonstrations\' configuration for this box (rad):')
    for a, b in zip(edges[:-1], edges[1:]):
        mm = (d_own >= a) & (d_own < b)
        if mm.sum() > 20:
            print(f'    {a:4.2f}-{b:4.2f}: {mm.mean():5.1%} of the grips, joined {ok[mm].mean():.1%}; tall boxes {ok[mm & tall].mean():.1%}, short {ok[mm & ~tall].mean():.1%}')
    right = nearest == g
    print(f'  nearest configuration is the right one: {right.mean():.1%} of the grips, joined {ok[right].mean():.1%} (tall {ok[right & tall].mean():.1%}, short {ok[right & ~tall].mean():.1%}); '
          f'a wrong one: joined {ok[~right].mean():.1%} (tall {ok[~right & tall].mean():.1%}, short {ok[~right & ~tall].mean():.1%})')

if __name__ == '__main__':
    main()
