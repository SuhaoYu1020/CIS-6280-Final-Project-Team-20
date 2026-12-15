"""Low-temperature sampling for the frozen diffusion-forcing policy. Needs no training.

The flow starts from `temperature` x Gaussian noise instead of unit noise: 1 is the released policy,
smaller values pull every sample towards the high-density centre of the action distribution, and 0
returns one deterministic chunk per observation. Among several candidates the chunk is chosen as in
planners/imle.py (`select`: the world-model 'goal' rule by default; one sample with candidates=1).
"""
import torch

from planners.imle import Planner as ChunkPlanner


class Planner(ChunkPlanner):

    def __init__(self, policy_path, device='cuda', temperature=1., select='goal', **kwargs):
        super().__init__(policy_path, device, select=select, **kwargs)
        if getattr(self.policy, 'kind', 'df') == 'imle':
            raise ValueError('for an RS-IMLE policy use planners.imle:Planner with temperature=...')
        if self.lag:
            raise ValueError('temperature sampling is implemented for lag=0 only')
        self.noise_scale = float(temperature)

    def sample_policy(self, pz, n):
        """The Euler sampler of DFPolicy.sample (lag 0) with a scaled start noise."""
        z, h = pz.expand(n, -1, -1), self.generate
        x = self.noise_scale*torch.randn(n, h, self.policy.cfg.action_dim, device=z.device, generator=self.generator)
        for s in range(self.n_steps):
            t_now, t_next = 1-s/self.n_steps, 1-(s+1)/self.n_steps
            x = x+(t_next-t_now)*self.policy(z, x, torch.full((n, h), t_now, device=z.device)).float()
        return x
