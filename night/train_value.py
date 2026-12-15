"""A value function on the frozen world-model latents, learned offline from the demonstrations.

Target: how many boxes the episode ENDS with (0..4), predicted from one camera latent and the elapsed time.
The 20,000 demonstrations contain every outcome (38% full stacks at low action noise, almost none at high
noise), so this is Monte-Carlo policy evaluation of the demonstrator: V(z, t) = E[final boxes | z, t].
It is trained as a 5-way classifier; the value is the expected count and P(4) the chance of a full stack.

Use: night/fastsim.py --value scores the world model's predicted latents with it, in place of the course
planner's distance to a scripted subgoal (which the oracle diagnostic of the planning track found to be
misaligned with task progress).

  python night/train_value.py --out checkpoints/value/v1 [--extra dataset/self/<round> ...]
--extra adds on-policy rollouts (night/fastsim.py --record or collect_dagger.py shards) with their outcomes.
Their label is the PEAK number of stacked boxes by default (--extra-label max), which is what the benchmark counts:
a value of the final count would make a risky fourth placement look worse than hovering next to a three-box
tower. The demonstration cache only stores the final count. Half of every batch (--extra-share) is on-policy.
"""
import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.cache import STRIDE   # noqa: E402

HORIZON = 1795


class Value(nn.Module):
    def __init__(self, latent_dim=192, hidden=1024, depth=4):
        super().__init__()
        self.config = dict(latent_dim=latent_dim, hidden=hidden, depth=depth)
        layers, d = [], latent_dim+2
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, 5))

    def forward(self, z, t):
        """z: (..., latent) z-scored latent, t: (...) elapsed fraction of the episode -> (..., 5) logits."""
        return self.net(torch.cat([z, t[..., None], (t*t)[..., None]], -1))

    def value(self, z, t):
        p = self(z, t).softmax(-1)
        return (p*torch.arange(5, device=p.device)).sum(-1), p[..., 4]


def load_value(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Value(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['info']


def auc(score, label):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score)+1)
    pos = label.sum()
    neg = len(label)-pos
    return float((rank[label].sum()-pos*(pos+1)/2)/max(1, pos*neg))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', type=Path, default=os.environ.get('CACHE'))
    p.add_argument('--latents', type=Path, default=os.environ.get('LATENTS'))
    p.add_argument('--extra', type=Path, nargs='*', default=[])
    p.add_argument('--extra-label', choices=('max', 'final'), default='max')
    p.add_argument('--extra-share', type=float, default=.5)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--batch', type=int, default=8192)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--max-sigma', type=float, default=None, help='Demonstrations with action noise <= this only')
    p.add_argument('--z-noise', type=float, default=.05)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    index = json.loads((args.cache/'index.json').read_text())
    stats = json.loads((args.latents/'latents.json').read_text())
    total, dim = index['frames'], stats['dim']
    z = torch.from_numpy(np.array(np.memmap(args.latents/'latents.f16', np.float16, 'r', shape=(total, dim))))
    label, tfrac, part = np.zeros(total, np.int64), np.zeros(total, np.float32), np.zeros(total, np.int8)
    for e in index['episodes']:
        if args.max_sigma is not None and (e['sigma'] or 0.) > args.max_sigma:
            continue
        s, n = e['start'], e['length']
        label[s:s+n] = min(4, e['placed'])
        tfrac[s:s+n] = np.arange(n)*STRIDE/HORIZON
        part[s:s+n] = 1 if e['split'] == 'train' else 2 if e['split'] == 'val' else 3
    zs, ls, ts, ps = [z], [label], [tfrac], [part]
    for folder in args.extra:   # on-policy rollouts: every 10th episode is held out
        for f in sorted(glob.glob(str(folder/'r*.npz'))):
            s = np.load(f)
            zs.append(torch.from_numpy(s['z'].astype(np.float16)))
            lab, tf, pt = (np.zeros(len(s['z']), d) for d in (np.int64, np.float32, np.int8))
            for i, (st, n) in enumerate(zip(s['start'].tolist(), s['length'].tolist())):
                lab[st:st+n] = min(4, int(s[args.extra_label+'_placed'][i]))
                tf[st:st+n] = np.arange(n)*STRIDE/HORIZON
                pt[st:st+n] = 5 if i % 10 == 0 else 4   # on-policy: 4 = train, 5 = held out
            ls, ts, ps = ls+[lab], ts+[tf], ps+[pt]
    z = torch.cat(zs).to(device)
    label, tfrac, part = (torch.from_numpy(np.concatenate(a)).to(device) for a in (ls, ts, ps))
    z_mean, z_std = (torch.tensor(stats[k], dtype=torch.float32, device=device) for k in ('mean', 'std'))
    train, val = (part == 1).nonzero()[:, 0], (part == 2).nonzero()[:, 0]
    own, own_val = (part == 4).nonzero()[:, 0], (part == 5).nonzero()[:, 0]
    print(json.dumps(dict(stage='start', train=len(train), val=len(val), on_policy=len(own), on_policy_val=len(own_val),
                          label_share=[round(float((label[train] == k).float().mean()), 3) for k in range(5)])), flush=True)
    model = Value(dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.05)
    gen = torch.Generator(device).manual_seed(args.seed)

    def batch(idx, n, noise):
        i = idx[torch.randint(len(idx), (n,), device=device, generator=gen)]
        x = (z[i].float()-z_mean)/z_std
        if noise:
            x = x+noise*torch.randn(x.shape, device=device, generator=gen)
        return x, tfrac[i], label[i]

    @torch.no_grad()
    def evaluate(val=val, tag=''):
        model.eval()
        i = val[torch.randperm(len(val), device=device, generator=gen)[:400000]]
        logits = model((z[i].float()-z_mean)/z_std, tfrac[i])
        prob = logits.softmax(-1)
        out = {tag+'val_ce': round(float(nn.functional.cross_entropy(logits, label[i])), 4),
               tag+'val_acc': round(float((logits.argmax(-1) == label[i]).float().mean()), 4)}
        t, p4, y = tfrac[i].cpu().numpy(), prob[:, 4].cpu().numpy(), (label[i] == 4).cpu().numpy()
        ev, yv = (prob*torch.arange(5, device=device)).sum(-1).cpu().numpy(), label[i].cpu().numpy()
        for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
            m = (t >= lo) & (t < hi)
            if m.sum() > 10 and 0 < y[m].sum() < m.sum():
                out[f'{tag}auc_full_t{lo}'] = round(auc(p4[m], y[m]), 3)
                out[f'{tag}corr_t{lo}'] = round(float(np.corrcoef(ev[m], yv[m])[0, 1]), 3)
        model.train()
        return out

    t0 = time.time()
    for step in range(1, args.steps+1):
        x, t, y = batch(train, args.batch, args.z_noise)
        if len(own):   # part of every batch from the on-policy rollouts
            k = int(args.extra_share*args.batch)
            xo, to, yo = batch(own, k, args.z_noise)
            x, t, y = torch.cat([x[k:], xo]), torch.cat([t[k:], to]), torch.cat([y[k:], yo])
        loss = nn.functional.cross_entropy(model(x, t), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 5000 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=round(loss.item(), 4), minutes=round((time.time()-t0)/60, 1),
                                  **evaluate(), **(evaluate(own_val, 'own_') if len(own_val) else {}))), flush=True)
    info = dict(args={k: str(v) if isinstance(v, (Path, list)) else v for k, v in vars(args).items()},
                z_mean=stats['mean'], z_std=stats['std'], horizon=HORIZON)
    torch.save(dict(state_dict=model.state_dict(), config=model.config, info=info), args.out/'value.pt')


if __name__ == '__main__':
    main()
