"""Scene features: what the policy needs to know about the scene and cannot read from the frozen latent.

Probes on the policy's own rollouts show that the frozen world-model
latent tells which of the four start slots still hold a box in only 63-70% of the frames in which the hand is free,
and resolves the offset of a carried box to the tower to about 7 mm. The first makes the policy reach into empty
slots until the time is up (28% of the failed episodes), the second makes it place boxes 12 mm off.

SceneNet reads the 128x256 camera frame (both views side by side) and predicts eleven numbers, appended to the latent:

    [has, valid, dx/50, dy/50, dz/50, held, count/4, slot0, slot1, slot2, slot3]

    has     1: features exist for this frame (always at test time)
    valid   a held box is above the tower, within 8 cm of its axis (the approach to a placement); dx, dy, dz: the
            offset of that box to the tower's top box in units of 50 mm (zero outside an approach)
    held    the hand grips a box that is not part of the tower
    count   boxes in the tower
    slot i  the start slot i still holds a box (slots at x = -340, -170 mm and y = -150, +150 mm, in that order)

Training labels come from the simulator state (features_from_state); at test time only the camera views are used.
  python night/scene.py --out checkpoints/scene/s1 dataset/scene/c1 ...        # train SceneNet on stored frames
"""
import argparse
import glob
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from align import NEAR, SCALE, block

FEATURES = 11
SLOTS = np.array([[-.34, -.15], [-.34, .15], [-.17, -.15], [-.17, .15]], np.float32)


def features_from_state(states, noise_mm=0., rng=None):
    """(N, 25) simulator snapshots (object xyz 12, hand 3, held 4, tower member 4, goal 2) -> (N, 11) features."""
    n = len(states)
    xyz, held, member = states[:, :12].reshape(n, 4, 3), states[:, 15:19] > .5, states[:, 19:23] > .5
    out = np.zeros((n, FEATURES), np.float32)
    out[:, 0] = 1
    free = ~held & ~member
    carried = held & ~member
    out[:, 5] = carried.any(1)
    out[:, 6] = member.sum(1)/4.
    near = np.linalg.norm(xyz[:, :, None, :2]-SLOTS[None, None], axis=3) < .04      # (n, object, slot)
    out[:, 7:] = (near & free[:, :, None] & (xyz[:, :, None, 2] < .1)).any(1)
    for i in np.flatnonzero((carried.sum(1) == 1) & member.any(1)):
        h = int(np.argmax(carried[i]))
        m = np.flatnonzero(member[i])
        top = m[np.argmax(xyz[i, m, 2])]
        off = 1e3*(xyz[i, h]-xyz[i, top])
        if np.linalg.norm(off[:2]) < NEAR and off[2] > 0:
            out[i, 1:5] = 1, off[0]/SCALE, off[1]/SCALE, off[2]/SCALE
    if noise_mm and rng is not None:
        out[:, 2:5] += out[:, 1:2]*rng.normal(0, noise_mm/SCALE, (n, 3)).astype(np.float32)
    return out


class SceneNet(nn.Module):
    """(B, 128, 256, 3) uint8 frames -> (B, 10) raw outputs: logits for valid, held, slots; regressions for the rest."""

    def __init__(self, width=32):
        super().__init__()
        w = width
        self.config = dict(width=width)
        self.net = nn.Sequential(block(5, w, 1), block(w, 2*w, 2), block(2*w, 4*w, 2), block(4*w, 6*w, 2),
                                 block(6*w, 8*w, 2), block(8*w, 8*w, 2), nn.Flatten(), nn.Linear(8*w*4*8, 512), nn.SiLU(),
                                 nn.Dropout(.1), nn.Linear(512, FEATURES-1))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 128), torch.linspace(-1, 1, 256), indexing='ij')
        self.register_buffer('coords', torch.stack([yy, xx])[None], persistent=False)

    def forward(self, frames, jitter=False):
        img = frames.permute(0, 3, 1, 2).float()/255.
        if jitter:
            img = (img*(1+.1*torch.randn(len(img), 1, 1, 1, device=img.device))).clamp(0, 1)
        return self.net(torch.cat([img, self.coords.expand(len(img), -1, -1, -1)], 1))

    @torch.no_grad()
    def features(self, frames):
        """(B, 128, 256, 3) uint8 on the model's device -> (B, 11) features as features_from_state."""
        with torch.autocast('cuda', torch.bfloat16, enabled=frames.is_cuda):
            out = self(frames).float()
        valid = (out[:, :1] > 0).float()
        return torch.cat([torch.ones_like(valid), valid, valid*out[:, 1:4], (out[:, 4:5] > 0).float(),
                          (4*out[:, 5:6]).round().clamp(0, 4)/4., (out[:, 6:] > 0).float()], 1)


def scene_loss(out, target):
    """out: (B, 10) raw outputs, target: (B, 11) features."""
    t = target[:, 1:]
    valid = t[:, 0] > .5
    loss = nn.functional.binary_cross_entropy_with_logits(out[:, [0, 4, 6, 7, 8, 9]], t[:, [0, 4, 6, 7, 8, 9]])
    loss = loss+nn.functional.smooth_l1_loss(out[:, 5], t[:, 5], beta=.05)*4
    if valid.any():
        loss = loss+nn.functional.smooth_l1_loss(out[valid, 1:4], t[valid, 1:4], beta=.1)*10
    return loss


def load_scene(path, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SceneNet(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+', help='Folders with f000-*.npz that hold `state` (fastsim.py --approach-frames)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=14000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames, states, scene = [], [], []
    for folder in args.folders:
        for f in sorted(glob.glob(folder+'/f*.npz')):
            s = np.load(f)
            if 'state' in s.files:
                frames.append(s['frames']); states.append(s['state']); scene.append(s['scene'])
    frames, states, scene = (np.concatenate(a) for a in (frames, states, scene))
    target = features_from_state(states)
    test = np.isin(scene, np.unique(scene)[::10])
    print(json.dumps(dict(stage='start', frames=len(frames), approach=int(target[:, 1].sum()), episodes=len(np.unique(scene)),
                          held_out=int(test.sum()), held=round(float(target[:, 5].mean()), 3),
                          slots_occupied=[round(float(v), 3) for v in target[:, 7:].mean(0)])), flush=True)
    device = 'cuda'
    torch.manual_seed(args.seed)
    x, y = torch.from_numpy(frames).to(device), torch.from_numpy(target).to(device)
    tr, te = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (~test, test))
    model = SceneNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.05)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        feats = torch.cat([model.features(x[idx[a:a+512]]) for a in range(0, len(idx), 512)])
        raw = torch.cat([model(x[idx[a:a+512]]).float() for a in range(0, len(idx), 512)])
        model.train()
        t = y[idx]
        valid, free = t[:, 1] > .5, t[:, 5] < .5
        err = SCALE*(raw[:, 1:3]-t[:, 2:4]).norm(dim=1)[valid].cpu().numpy()
        slots = ((feats[:, 7:] > .5) == (t[:, 7:] > .5)).all(1)
        return dict(offset_median_mm=round(float(np.median(err)), 2) if len(err) else None,
                    offset_p90_mm=round(float(np.percentile(err, 90)), 2) if len(err) else None,
                    approach_right=round(float(((feats[:, 1] > .5) == valid).float().mean()), 4),
                    held_right=round(float(((feats[:, 5] > .5) == (t[:, 5] > .5)).float().mean()), 4),
                    count_right=round(float(((4*feats[:, 6]).round() == (4*t[:, 6]).round()).float().mean()), 4),
                    slots_all_right=round(float(slots.float().mean()), 4),
                    slots_all_right_free_hand=round(float(slots[free].float().mean()), 4))

    t0 = time.time()
    for step in range(1, args.steps+1):
        idx = tr[torch.randint(len(tr), (args.batch,), device=device)]
        with torch.autocast('cuda', torch.bfloat16):
            out = model(x[idx], jitter=True).float()
        loss = scene_loss(out, y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, minutes=round((time.time()-t0)/60, 1), held_out=evaluate(te))), flush=True)
    torch.save(dict(state_dict=model.state_dict(), config=model.config,
                    info=dict(folders=args.folders, frames=len(frames), held_out=evaluate(te))), args.out/'scene.pt')


if __name__ == '__main__':
    main()
