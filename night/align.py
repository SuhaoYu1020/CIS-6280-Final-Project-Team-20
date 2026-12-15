"""Alignment features: where is the carried box relative to the tower, read from the camera frame.

Why: the policy places a box 12-13 mm off the centre of the box below (the scripted controller 4-6 mm), and that
offset decides whether the next placement succeeds. The frozen world-model latent only resolves the offset to
about 7 mm, a small network on the raw 128x256 frame to about 3 mm with 8,000 training
frames. So the information is in the pixels and the frozen encoder loses half of it.

AlignNet reads the frame (both camera views side by side) and predicts, for the approach to a placement (a box
is held above the tower, within 8 cm of its axis): the horizontal offset (dx, dy) and the height (dz) of the held
box relative to the tower's top box. Its output is appended to the frozen latent as five extra numbers

    [has, valid, dx/50 mm, dy/50 mm, dz/50 mm]        has = 1: the features exist for this frame (always at test
                                                      time; 0 for demonstrations stored without simulator state)
                                                      valid = 1: this frame is an approach

and the policy is trained on latents extended in this way. Training labels come from the simulator state
(features_from_state), like the outcome labels of the value function; at test time only the two camera views are used.

  python night/align.py --out checkpoints/align/a1 dataset/rsi/<batches with f000-*.npz> ...     # train AlignNet
"""
import argparse
import glob
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

FEATURES = 5
SCALE = 50.   # mm per feature unit
NEAR = 80.    # mm: horizontal distance to the tower axis that counts as an approach


def approach(state):
    """state: (25,) simulator snapshot of fastsim.py / collect_scripted.py -> (valid, dx, dy, dz) in mm."""
    xyz, held, member = state[:12].reshape(4, 3), state[15:19] > .5, state[19:23] > .5
    h, m = np.flatnonzero(held & ~member), np.flatnonzero(member)
    if len(h) == 1 and len(m):
        top = m[np.argmax(xyz[m, 2])]
        off = 1e3*(xyz[h[0]]-xyz[top])
        if np.linalg.norm(off[:2]) < NEAR and off[2] > 0:
            return True, float(off[0]), float(off[1]), float(off[2])
    return False, 0., 0., 0.


def features_from_state(states, noise_mm=0., rng=None):
    """(N, 25) simulator snapshots -> (N, 5) features; optional Gaussian noise on the offsets (the size of
    AlignNet's error), so that a policy trained on true offsets tolerates estimated ones."""
    out = np.zeros((len(states), FEATURES), np.float32)
    out[:, 0] = 1
    for i, s in enumerate(states):
        valid, dx, dy, dz = approach(s)
        if valid:
            out[i, 1:] = 1, dx/SCALE, dy/SCALE, dz/SCALE
    if noise_mm and rng is not None:
        out[:, 2:] += out[:, 1:2]*rng.normal(0, noise_mm/SCALE, (len(states), 3)).astype(np.float32)
    return out


def block(a, b, stride):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(8, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.SiLU())


class AlignNet(nn.Module):
    """(B, 128, 256, 3) uint8 frames -> (B, 4): approach logit, dx, dy, dz (in units of SCALE mm)."""

    def __init__(self, width=32):
        super().__init__()
        w = width
        self.config = dict(width=width)
        self.net = nn.Sequential(block(5, w, 1), block(w, 2*w, 2), block(2*w, 4*w, 2), block(4*w, 6*w, 2),
                                 block(6*w, 8*w, 2), block(8*w, 8*w, 2), nn.Flatten(), nn.Linear(8*w*4*8, 512), nn.SiLU(),
                                 nn.Dropout(.1), nn.Linear(512, 4))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 128), torch.linspace(-1, 1, 256), indexing='ij')
        self.register_buffer('coords', torch.stack([yy, xx])[None], persistent=False)

    def forward(self, frames, jitter=False):
        img = frames.permute(0, 3, 1, 2).float()/255.
        if jitter:
            img = (img*(1+.1*torch.randn(len(img), 1, 1, 1, device=img.device))).clamp(0, 1)
        return self.net(torch.cat([img, self.coords.expand(len(img), -1, -1, -1)], 1))

    @torch.no_grad()
    def features(self, frames):
        """(B, 128, 256, 3) uint8 on the model's device -> (B, 5) features as features_from_state."""
        with torch.autocast('cuda', torch.bfloat16, enabled=frames.is_cuda):
            out = self(frames).float()
        valid = (out[:, :1] > 0).float()
        return torch.cat([torch.ones_like(valid), valid, valid*out[:, 1:]], 1)


def load_align(path, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = AlignNet(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+', help='Folders with f000-*.npz (fastsim.py / collect_scripted.py approach frames)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=12000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keys = ('frames', 'offset', 'dz', 'scene', 'valid')
    data = {k: [] for k in keys}
    for folder in args.folders:
        for f in sorted(glob.glob(folder+'/f*.npz')):
            s = np.load(f)
            valid = s['valid'] if 'valid' in s.files else np.ones(len(s['frames']), bool)
            for k, v in zip(keys, (s['frames'], s['offset'], s['dz'], s['scene'], valid)):
                data[k].append(v)
    frames, offset, dz, scene, valid = (np.concatenate(data[k]) for k in keys)
    test = np.isin(scene, np.unique(scene)[::10])
    print(json.dumps(dict(stage='start', frames=len(frames), approach=int(valid.sum()), episodes=len(np.unique(scene)),
                          held_out=int(test.sum()))), flush=True)
    device = 'cuda'
    torch.manual_seed(args.seed)
    x = torch.from_numpy(frames).to(device)
    y = torch.from_numpy(np.concatenate([offset, dz[:, None]], 1).astype(np.float32)/SCALE).to(device)
    v = torch.from_numpy(valid).to(device)
    tr, te = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (~test, test))
    model = AlignNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.05)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        out = torch.cat([model(x[idx[a:a+512]]).float() for a in range(0, len(idx), 512)])
        model.train()
        ok, pred_ok = v[idx], out[:, 0] > 0
        err = SCALE*(out[:, 1:3]-y[idx][:, :2]).norm(dim=1)[ok].cpu().numpy()
        errz = SCALE*(out[:, 3]-y[idx][:, 2]).abs()[ok].cpu().numpy()
        return dict(offset_median_mm=round(float(np.median(err)), 2), offset_p90_mm=round(float(np.percentile(err, 90)), 2),
                    height_median_mm=round(float(np.median(errz)), 2),
                    approach_accuracy=round(float((pred_ok == ok).float().mean()), 4))

    t0 = time.time()
    for step in range(1, args.steps+1):
        idx = tr[torch.randint(len(tr), (args.batch,), device=device)]
        with torch.autocast('cuda', torch.bfloat16):
            out = model(x[idx], jitter=True).float()
        ok = v[idx]
        loss = nn.functional.binary_cross_entropy_with_logits(out[:, 0], ok.float())
        if ok.any():
            loss = loss+nn.functional.smooth_l1_loss(out[ok, 1:], y[idx][ok], beta=.1)*10
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, minutes=round((time.time()-t0)/60, 1), held_out=evaluate(te),
                                  train=evaluate(tr[:5000]))), flush=True)
    torch.save(dict(state_dict=model.state_dict(), config=model.config,
                    info=dict(folders=args.folders, frames=len(frames), held_out=evaluate(te))), args.out/'align.pt')


if __name__ == '__main__':
    main()
