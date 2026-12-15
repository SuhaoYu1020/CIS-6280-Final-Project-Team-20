"""Grasp alignment: where is the hand relative to the box it is coming down on, read from the camera frame.

The hand comes straight down on a box, at a fixed horizontal offset of its reference point (the mean of the thumb
and middle fingertips) to the box centre of about (9, 40) mm. Its deviation from that is set eight blocks before the
grip (correlation 0.94 with the deviation at the grip) and is not corrected on the way down. Grips that are more than
about 13 mm off (13% of them) end in the tower in 71% of the cases, the others in 92%.

ReachNet predicts, for the reach (no box is gripped, and the hand point is within 5 cm horizontally of its usual
position over a resting box that is not in the tower, up to 20 cm above its centre): the offset hand - box in x, y, z. During the descent
(more than 30 mm above the box centre, before the fingers close) the wrist x/y actions then get the correction
-gain * (offset - usual offset) / 75, as for the placement (night/fastsim.py --reach --reach-gain).

Labels come from the simulator state stored with the frames; at test time only the camera views are used.
  python night/reach.py --out checkpoints/reach/r1 <folders with f000-*.npz that hold `state`> ...
"""
import argparse
import glob
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from align import SCALE, block

USUAL = (9.3, 40.0)    # mm: hand point minus box centre while coming down, in successful grasps
# the same by the number of boxes already in the tower (median four blocks before the grip, joined grips, 7,000 grips)
USUAL_BY_COUNT = ((6.1, 41.1), (10.3, 39.3), (9.4, 37.9), (11.1, 37.9))
NEAR = 50.             # mm: how far from that usual position still counts as coming down on this box
HIGH = 200.            # mm: and how far above the box centre


def reach(state):
    """(25,) simulator snapshot -> (valid, dx, dy, dz) in mm: hand point minus the nearest resting free box."""
    xyz, hand, held, member = state[:12].reshape(4, 3), state[12:15], state[15:19] > .5, state[19:23] > .5
    if (held & ~member).any():
        return False, 0., 0., 0.
    free = np.flatnonzero(~held & ~member & (xyz[:, 2] < .1))
    if not len(free):
        return False, 0., 0., 0.
    d = np.linalg.norm(1e3*(hand[:2]-xyz[free, :2])-np.array(USUAL), axis=1)   # distance from the usual position
    j = free[np.argmin(d)]
    off = 1e3*(hand-xyz[j])
    if d.min() < NEAR and 0 < off[2] < HIGH:
        return True, float(off[0]), float(off[1]), float(off[2])
    return False, 0., 0., 0.


def reach_box(state):
    """Index of the box that reach() refers to, or None."""
    xyz, hand, held, member = state[:12].reshape(4, 3), state[12:15], state[15:19] > .5, state[19:23] > .5
    if (held & ~member).any():
        return None
    free = np.flatnonzero(~held & ~member & (xyz[:, 2] < .1))
    if not len(free):
        return None
    d = np.linalg.norm(1e3*(hand[:2]-xyz[free, :2])-np.array(USUAL), axis=1)
    return int(free[np.argmin(d)]) if d.min() < NEAR else None


def reach_slot(state, first):
    """Which start slot (object index of the environment) the box of reach() stands in; 4 if it has been moved."""
    j = reach_box(state)
    if j is None:
        return 4
    return j if np.linalg.norm(state[3*j:3*j+2]-first[3*j:3*j+2]) < .03 else 4


class ReachNet(nn.Module):
    """(B, 128, 256, 3) uint8 frames -> (B, outputs): reach logit, dx, dy, dz (in units of SCALE mm) and, with
    outputs=9, five logits for the start slot of that box (the last: none of them)."""

    def __init__(self, width=32, outputs=4):
        super().__init__()
        w = width
        self.config = dict(width=width, outputs=outputs)
        self.net = nn.Sequential(block(5, w, 1), block(w, 2*w, 2), block(2*w, 4*w, 2), block(4*w, 6*w, 2),
                                 block(6*w, 8*w, 2), block(8*w, 8*w, 2), nn.Flatten(), nn.Linear(8*w*4*8, 512), nn.SiLU(),
                                 nn.Dropout(.1), nn.Linear(512, outputs))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 128), torch.linspace(-1, 1, 256), indexing='ij')
        self.register_buffer('coords', torch.stack([yy, xx])[None], persistent=False)

    def forward(self, frames, jitter=False):
        img = frames.permute(0, 3, 1, 2).float()/255.
        if jitter:
            img = (img*(1+.1*torch.randn(len(img), 1, 1, 1, device=img.device))).clamp(0, 1)
        return self.net(torch.cat([img, self.coords.expand(len(img), -1, -1, -1)], 1))

    @torch.no_grad()
    def offsets(self, frames):
        """-> (B, 5): valid (0/1), dx, dy, dz in mm, start slot of the box (-1: unknown)."""
        with torch.autocast('cuda', torch.bfloat16, enabled=frames.is_cuda):
            out = self(frames).float()
        valid = (out[:, :1] > 0).float()
        slot = out[:, 4:].argmax(1, keepdim=True).float() if out.size(1) > 4 else torch.full_like(valid, -1.)
        slot = torch.where((slot > 3.5) | (valid < .5), torch.full_like(slot, -1.), slot)
        return torch.cat([valid, valid*out[:, 1:4]*SCALE, slot], 1)


def load_reach(path, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ReachNet(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=14000)
    p.add_argument('--max-files', type=int, default=0, help='>0: use only this many frame files (spread over the folders)')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames, states, scene, slot = [], [], [], []
    files = [f for folder in args.folders for f in sorted(glob.glob(folder+'/f*.npz'))]
    if args.max_files and len(files) > args.max_files:
        files = files[::len(files)//args.max_files][:args.max_files]
    for f in files:
        with np.load(f) as s:
            if 'state' in s.files:
                frames.append(s['frames']); states.append(s['state']); scene.append(s['scene'])
    frames, states, scene = (np.concatenate(a) for a in (frames, states, scene))
    target = np.array([reach(s) for s in states], np.float32)
    target[:, 1:] /= SCALE
    # start slots: the boxes stand within 6 mm of (-170 | -340, -150 | +150) mm at the start, in the object order
    slots0 = np.array([[-.17, -.15], [-.17, .15], [-.34, -.15], [-.34, .15]])
    first = np.zeros(12); first.reshape(4, 3)[:, :2] = slots0
    slot = np.array([reach_slot(s, first) for s in states], np.int64)
    test = np.isin(scene, np.unique(scene)[::10])
    print(json.dumps(dict(stage='start', frames=len(frames), reach=int(target[:, 0].sum()), episodes=len(np.unique(scene)),
                          held_out=int(test.sum()))), flush=True)
    device = 'cuda'
    torch.manual_seed(0)
    x, y, ys = torch.from_numpy(frames).to(device), torch.from_numpy(target).to(device), torch.from_numpy(slot).to(device)
    tr, te = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (~test, test))
    model = ReachNet(outputs=9).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.05)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        out = torch.cat([model(x[idx[a:a+512]]).float() for a in range(0, len(idx), 512)])
        model.train()
        t = y[idx]
        ok = t[:, 0] > .5
        err = SCALE*(out[:, 1:3]-t[:, 1:3]).norm(dim=1)[ok].cpu().numpy()
        high = ok & (t[:, 3]*SCALE > 30)
        err_high = SCALE*(out[:, 1:3]-t[:, 1:3]).norm(dim=1)[high].cpu().numpy()
        return dict(offset_median_mm=round(float(np.median(err)), 2), offset_p90_mm=round(float(np.percentile(err, 90)), 2),
                    slot_right=round(float((out[ok, 4:].argmax(1) == ys[idx][ok]).float().mean()), 4),
                    descent_median_mm=round(float(np.median(err_high)), 2) if len(err_high) else None,
                    reach_right=round(float(((out[:, 0] > 0) == ok).float().mean()), 4), reach_frames=int(ok.sum()))

    t0 = time.time()
    for step in range(1, args.steps+1):
        idx = tr[torch.randint(len(tr), (args.batch,), device=device)]
        with torch.autocast('cuda', torch.bfloat16):
            out = model(x[idx], jitter=True).float()
        ok = y[idx][:, 0] > .5
        loss = nn.functional.binary_cross_entropy_with_logits(out[:, 0], ok.float())
        if ok.any():
            loss = loss+nn.functional.smooth_l1_loss(out[ok, 1:4], y[idx][ok, 1:], beta=.1)*10 \
                + nn.functional.cross_entropy(out[ok, 4:], ys[idx][ok])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, minutes=round((time.time()-t0)/60, 1), held_out=evaluate(te))), flush=True)
    torch.save(dict(state_dict=model.state_dict(), config=model.config,
                    info=dict(folders=args.folders, frames=len(frames), held_out=evaluate(te))), args.out/'reach.pt')


if __name__ == '__main__':
    main()
