"""Outcome-conditioned diffusion-forcing policy with guidance towards success.

Success-filtered behaviour cloning (train_policy.py --min-placed 4, cluster/self_round.sh) throws the failed
episodes away. Here they are kept as information: every training frame carries the outcome of its episode
(1 = the episode ended with a full stack, 2 = it did not; 0 = no label, used for a random share of the batch),
and the label is one more conditioning input of the policy. At test time the velocity is extrapolated from a
reference label towards the success label, as in classifier-free guidance (Ho & Salimans, arXiv 2207.12598):

    v = v(reference) + guidance * (v(success) - v(reference))

guidance = 1 is the success-conditioned policy (what filtered behaviour cloning estimates), guidance > 1 moves
the actions further away from what the average (reference 0) or the failed (reference 2) episodes do in the
same situation. Guidance used as a policy-improvement step is studied in Frans et al., "Diffusion Guidance Is a
Controllable Policy Improvement Operator" (2025).

The label embedding starts at zero, so a GuidedPolicy initialized from a DFPolicy checkpoint is that policy.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.training.jepa import modulate
from assignment.training.training.policy import DFPolicy, LatentData, timestep_embedding

NO_LABEL, SUCCESS, FAILURE = 0, 1, 2


class GuidedPolicy(DFPolicy):
    kind = 'guided'

    def __init__(self, cfg):
        super().__init__(cfg)
        self.outcome = nn.Embedding(3, cfg.dim)
        nn.init.zeros_(self.outcome.weight)
        self.guidance, self.reference = 1., NO_LABEL   # test-time settings

    def velocity(self, z, x, t, label):
        """DFPolicy.forward with the outcome label (B,) added to the conditioning of every token."""
        c, h = z.size(1), x.size(1)
        tokens = torch.cat([self.obs_in(z), self.act_in(x)], 1)+self.pos[:, :c+h]
        cond = torch.cat([self.obs_cond.expand(len(z), c, -1), self.t_embed(timestep_embedding(t, 256))], 1)
        cond = cond+self.outcome(label)[:, None]
        mask = self.mask[:c+h, :c+h]
        for block in self.blocks:
            tokens = block(tokens, cond, mask)
        shift, scale = self.out_ada(cond[:, c:]).chunk(2, -1)
        return self.out(modulate(self.norm(tokens[:, c:]), shift, scale))

    def forward(self, z, x, t, label=None):
        """With a label: the labelled velocity (training). Without: the guided velocity (sampling)."""
        if label is not None:
            return self.velocity(z, x, t, label)
        n = len(z)
        good = torch.full((n,), SUCCESS, device=z.device)
        if self.guidance == 1:
            return self.velocity(z, x, t, good)
        both = self.velocity(z.repeat(2, 1, 1), x.repeat(2, 1, 1), t.repeat(2, 1),
                             torch.cat([torch.full((n,), self.reference, device=z.device), good]))
        return both[:n]+self.guidance*(both[n:]-both[:n])

    def loss(self, z, actions, mask, generator=None, label=None):
        """The flow-matching loss of DFPolicy.loss with labelled velocities."""
        if label is None:
            raise ValueError('GuidedPolicy.loss needs the outcome labels')
        t = torch.rand(actions.shape[:2], device=actions.device, generator=generator)
        eps = torch.randn(actions.shape, device=actions.device, generator=generator)
        x = (1-t[..., None])*actions+t[..., None]*eps
        err = (self.velocity(z, x, t, label).float()-(eps-actions)).square().mean(-1)
        return (err*mask).sum()/mask.sum().clamp(min=1)


class OutcomeData(LatentData):
    """LatentData that also returns the outcome label of each sampled frame's episode."""

    def __init__(self, cache, latents, split, context, horizon, device, max_sigma=None, full=4):
        super().__init__(cache, latents, split, context, horizon, device, max_sigma)
        index = json.loads((Path(cache)/'index.json').read_text())
        label = np.zeros(index['frames'], np.uint8)
        for e in index['episodes']:
            label[e['start']:e['start']+e['length']] = SUCCESS if e['placed'] >= full else FAILURE
        self.label = torch.from_numpy(label).to(device)

    def sample(self, generator, batch):
        g = self.anchors[torch.randint(len(self.anchors), (batch,), device=self.device, generator=generator)]
        back = torch.arange(self.context-1, -1, -1, device=self.device)
        ctx = torch.maximum(g[:, None]-back, self.first[g][:, None])
        steps = g[:, None]+torch.arange(self.horizon, device=self.device)
        mask = steps < self.limit[g][:, None]
        steps = torch.minimum(steps, self.limit[g][:, None]-1)
        return self.normalize(self.z[ctx]), self.actions[steps].float(), mask, self.label[g].long()
