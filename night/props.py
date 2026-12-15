"""Which box is which: width and material of the four boxes, read from the first camera frame of an episode.

The demonstration controller grasps every box at a position and with a finger configuration that depend on its
width (50, 55 or 60 mm) and on whether it is purple (heavy and slippery): the hand point is placed (11.9, 40.8),
(6.4, 34.0) or (2.6, 42.0) mm from the box centre, and the finger targets differ by up to 1.6 rad (night/grip.py).
The policy does neither: it uses about one position and mostly the 50 mm configuration for every box, and a 60 mm
box is 7 pixels wide in the 128-pixel views against 6 for a 50 mm box.

PropsNet reads the first frame (all four boxes in their start slots, the hand away) and predicts for each start slot
the box group of night/grip.py (width 50 / 55 / 60, purple 50 / purple 55) and whether the box is tall. Labels come
from the scene configuration; at test time only the camera frame is used.

  python night/props.py collect --out dataset/props/p1 --scenes 16000 --workers 24     # first frames with labels
  python night/props.py train --out checkpoints/props/p1 dataset/props/p1
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'night')]
GROUPS = 6     # the five groups of night/grip.py and, as a sixth class, purple 60 mm boxes (group 2 there)


def collect_worker(rank, seeds, out, resolution, horizon):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    try:
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        from grip import group
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), rank)
        frames, labels = [], []
        for seed in seeds:
            env.reset(('init', int(seed)))
            env.env.resolution = resolution
            frames.append(np.concatenate(list(env.env.render()), axis=1))
            objs = env.env.config.objects
            labels.append([[group(o.material, int(round(1e3*o.size[0]))), int(o.size[2] > .07),
                            int(round(1e3*o.size[0])), ('blue', 'orange', 'purple').index(o.material)] for o in objs])
        np.savez_compressed(out/f'p{rank:03d}.npz', frames=np.stack(frames), labels=np.asarray(labels, np.int16),
                            scene=np.asarray(seeds, np.int64))
    except Exception:
        (out/f'error-{rank}.txt').write_text(traceback.format_exc())


def collect(args):
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    seeds = rng.choice(np.arange(args.scene_low, args.scene_high), args.scenes, replace=False)
    t0 = time.time()
    procs = [mp.get_context('spawn').Process(target=collect_worker, args=(r, seeds[r::args.workers], args.out, 128, 1795))
             for r in range(args.workers)]
    for q in procs:
        q.start()
    for q in procs:
        q.join()
    errors = sorted(args.out.glob('error-*.txt'))
    print(json.dumps(dict(scenes=args.scenes, files=len(list(args.out.glob('p*.npz'))), errors=len(errors),
                          minutes=round((time.time()-t0)/60, 1))), flush=True)
    if errors:
        print(errors[0].read_text())


CROP = 36      # pixels: side of the patch cut out around a start slot in each of the two views


def slot_centres(frames, labels):
    """Where the four start slots are in the two camera views, from the data: the mean frame of the scenes with a
    purple box in a slot minus that of the scenes with an orange one differs only on that box. -> (4, 2, 2) int
    (slot, view, (row, column in the 128x256 frame))."""
    out = np.zeros((4, 2, 2), np.int64)
    f = frames.astype(np.float32)
    for k in range(4):
        diff = np.abs(f[labels[:, k, 3] == 2].mean(0)-f[labels[:, k, 3] == 1].mean(0)).sum(2)
        for v in range(2):
            d = diff[:, 128*v:128*(v+1)]
            d = np.where(d > .5*d.max(), d, 0)
            rows, cols = np.indices(d.shape)
            out[k, v] = round(float((rows*d).sum()/d.sum())), 128*v+round(float((cols*d).sum()/d.sum()))
    return out


def build():
    import torch
    from torch import nn
    from align import block

    class PropsNet(nn.Module):
        """(B, 128, 256, 3) uint8 first frames -> (B, 4, 6): per start slot five group logits and a tall logit.
        Each slot is read from a patch of each view around its fixed place in the image, by one network for all
        slots (with the slot as an extra input: the viewing angle differs)."""

        def __init__(self, centres, width=48, classes=5):
            super().__init__()
            w = width
            self.classes = classes
            self.config = dict(centres=np.asarray(centres).tolist(), width=width, classes=classes)
            c = np.asarray(centres)
            h = CROP//2
            c[:, :, 0] = np.clip(c[:, :, 0], h, 128-h)
            for v in range(2):
                c[:, v, 1] = np.clip(c[:, v, 1], 128*v+h, 128*(v+1)-h)
            self.centres = c
            self.net = nn.Sequential(block(6+4, w, 1), block(w, 2*w, 2), block(2*w, 4*w, 2), block(4*w, 4*w, 2),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4*w, 256), nn.SiLU(),
                                     nn.Linear(256, classes+1))

        def patches(self, frames):
            """-> (B*4, 10, CROP, CROP): both views' patches of every slot and the slot as four constant planes."""
            img = frames.permute(0, 3, 1, 2).float()/255.
            h, out = CROP//2, []
            for k in range(4):
                views = [img[:, :, r-h:r+h, c-h:c+h] for r, c in self.centres[k]]
                onehot = torch.zeros(len(img), 4, CROP, CROP, device=img.device)
                onehot[:, k] = 1
                out.append(torch.cat(views+[onehot], 1))
            return torch.stack(out, 1).flatten(0, 1)

        def forward(self, frames, jitter=False):
            x = self.patches(frames)
            if jitter:
                x = torch.cat([(x[:, :6]*(1+.05*torch.randn(len(x), 1, 1, 1, device=x.device))).clamp(0, 1), x[:, 6:]], 1)
                shift = torch.randint(-2, 3, (2,))
                x = torch.roll(x, (int(shift[0]), int(shift[1])), (2, 3))
            return self.net(x).view(len(frames), 4, self.classes+1)

        @torch.no_grad()
        def groups(self, frames):
            """-> (B, 4) numpy: the group of the box in each start slot (the environment's object order)."""
            return self.props(frames)[0]

        @torch.no_grad()
        def props(self, frames):
            """-> two (B, 4) numpy arrays: the group of the box in each start slot and whether it is tall."""
            with torch.autocast('cuda', torch.bfloat16, enabled=frames.is_cuda):
                out = self(frames).float()
            return out[:, :, :self.classes].argmax(2).cpu().numpy(), (out[:, :, self.classes] > 0).cpu().numpy()

    return PropsNet


def load_props(path, device='cuda'):
    import torch
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build()(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval()


def train(args):
    import torch
    from torch import nn
    args.out.mkdir(parents=True, exist_ok=True)
    frames, labels, scene = [], [], []
    for folder in args.folders:
        for f in sorted(glob.glob(str(folder)+'/p*.npz')):
            with np.load(f) as s:
                frames.append(s['frames']); labels.append(s['labels']); scene.append(s['scene'])
    frames, labels, scene = (np.concatenate(a) for a in (frames, labels, scene))
    labels = labels.copy()
    labels[:, :, 0] = np.where((labels[:, :, 2] == 60) & (labels[:, :, 3] == 2), 5, labels[:, :, 0])
    test = np.arange(len(frames)) % 10 == 0
    centres = slot_centres(frames[:4000], labels[:4000])
    print(json.dumps(dict(stage='start', scenes=len(frames), held_out=int(test.sum()),
                          groups=np.bincount(labels[:, :, 0].ravel(), minlength=GROUPS).tolist(),
                          slot_centres=centres.tolist())), flush=True)
    device = 'cuda'
    torch.manual_seed(0)
    x, y = torch.from_numpy(frames).to(device), torch.from_numpy(labels.astype(np.int64)).to(device)
    tr, te = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (~test, test))
    model = build()(centres, classes=GROUPS).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.05)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        out = torch.cat([model(x[idx[a:a+512]]).float() for a in range(0, len(idx), 512)])
        model.train()
        g, t = out[:, :, :GROUPS].argmax(2), y[idx]
        right = g == t[:, :, 0]
        conf = torch.zeros(GROUPS, GROUPS, dtype=torch.long, device=device)
        conf.index_put_((t[:, :, 0].reshape(-1), g.reshape(-1)), torch.ones_like(g.reshape(-1)), accumulate=True)
        return dict(box_right=round(float(right.float().mean()), 4), all_four_right=round(float(right.all(1).float().mean()), 4),
                    per_slot=[round(float(v), 4) for v in right.float().mean(0)],
                    tall_right=round(float(((out[:, :, GROUPS] > 0) == (t[:, :, 1] > 0)).float().mean()), 4),
                    confusion=conf.tolist())

    t0 = time.time()
    for step in range(1, args.steps+1):
        idx = tr[torch.randint(len(tr), (args.batch,), device=device)]
        with torch.autocast('cuda', torch.bfloat16):
            out = model(x[idx], jitter=True).float()
        t = y[idx]
        loss = nn.functional.cross_entropy(out[:, :, :GROUPS].reshape(-1, GROUPS), t[:, :, 0].reshape(-1)) \
            + nn.functional.binary_cross_entropy_with_logits(out[:, :, GROUPS], t[:, :, 1].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, minutes=round((time.time()-t0)/60, 1), loss=round(float(loss), 4),
                                  held_out=evaluate(te))), flush=True)
    torch.save(dict(state_dict=model.state_dict(), config=model.config,
                    info=dict(folders=[str(f) for f in args.folders], scenes=len(frames), held_out=evaluate(te))),
               args.out/'props.pt')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--scenes', type=int, default=16000)
    c.add_argument('--workers', type=int, default=24)
    c.add_argument('--scene-low', type=int, default=1_000_000)
    c.add_argument('--scene-high', type=int, default=2_000_000)
    c.add_argument('--seed', type=int, default=0)
    t = sub.add_parser('train')
    t.add_argument('folders', nargs='+', type=Path)
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--steps', type=int, default=12000)
    t.add_argument('--batch', type=int, default=96)
    t.add_argument('--lr', type=float, default=5e-4)
    args = p.parse_args()
    collect(args) if args.cmd == 'collect' else train(args)


if __name__ == '__main__':
    main()
