"""RS-IMLE action-chunk policy on frozen JEPA latents (a one-step alternative to DFPolicy).

IMLE Policy (Rana et al., RSS 2025, arXiv 2502.12371) trains a generator G(z, eps) -> action chunk
with conditional rejection-sampling IMLE: for every data point (z_i, a_i) draw m noise vectors,
generate m chunks, discard the ones that already lie within `rs_eps` of a_i, and pull the nearest
remaining chunk towards a_i. Every data point therefore has some sample close to it (mode coverage)
and no sample is trained to sit between modes. One network evaluation produces a chunk, where the
diffusion-forcing policy needs `n_steps` (10) evaluations.

Two generators (cfg.arch):
  'transformer'  the DFPolicy transformer without a noise-level input: `context` clean latent tokens
                 followed by `horizon` noise tokens, one per action block (39M parameters; needs a GPU).
  'mlp'          a residual MLP from [latents, noise] to the whole chunk, the same family as the
                 privileged teacher (ChunkMLP). About 100x cheaper per sample, so it trains on CPUs.
Inputs and outputs use the same normalization as DFPolicy (z-scored latents, z-scored 125-D action
blocks), so an IMLE checkpoint is a drop-in replacement in every agent and planner: `load_policy`
dispatches on the checkpoint.
"""
from dataclasses import dataclass

import torch
from torch import nn

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import modulate
from assignment.training.training.policy import Block


@dataclass
class IMLEConfig:
    latent_dim: int = 192
    action_dim: int = STRIDE*RAW_ACTION_DIM
    noise_dim: int = STRIDE*RAW_ACTION_DIM   # per action block; the paper uses noise shaped like the chunk
    context: int = 1
    horizon: int = 16
    dim: int = 512
    depth: int = 8
    heads: int = 8
    mlp: int = 2048
    causal: bool = False                     # True: block i only sees noise of blocks <= i (like DFPolicy)
    arch: str = 'transformer'                # transformer | mlp
    width: int = 1024                        # mlp only
    mlp_depth: int = 4                       # mlp only: number of residual blocks


class ResidualMLPBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x):
        return x+self.net(x)


class IMLEPolicy(nn.Module):
    """One-step generator: (context latents, per-block noise) -> `horizon` action blocks."""

    kind = 'imle'
    # Sampling temperature: noise is scaled by this at inference. 1 = the trained distribution;
    # smaller values trade sample diversity for precision (0 = one deterministic chunk per latent).
    temperature = 1.

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, c, h = cfg.dim, cfg.context, cfg.horizon
        if cfg.arch == 'mlp':
            w = cfg.width
            self.pos = nn.Parameter(torch.zeros(1))   # only tells which device the module lives on
            self.inp = nn.Linear(c*cfg.latent_dim+h*cfg.noise_dim, w)
            self.res = nn.ModuleList(ResidualMLPBlock(w) for _ in range(cfg.mlp_depth))
            self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, h*cfg.action_dim))
            return
        if cfg.arch != 'transformer':
            raise ValueError(cfg.arch)
        self.obs_in = nn.Sequential(nn.Linear(cfg.latent_dim, d), nn.GELU(), nn.Linear(d, d))
        self.noise_in = nn.Sequential(nn.Linear(cfg.noise_dim, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, c+h, d)*.02)
        # AdaLN conditioning vectors: one for latent tokens, one for action tokens (no noise level).
        self.cond = nn.Parameter(torch.randn(1, 2, d)*.02)
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.mlp) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2*d))
        self.out = nn.Linear(d, cfg.action_dim)
        nn.init.zeros_(self.out_ada[-1].weight)
        nn.init.zeros_(self.out_ada[-1].bias)
        # Unlike DFPolicy the residual gates and the output layer are NOT zero-initialized: samples must
        # depend on the noise from the first step, otherwise the nearest-sample assignment is arbitrary.
        for block in self.blocks:
            nn.init.normal_(block.ada[-1].weight, std=1e-3)
            with torch.no_grad():
                block.ada[-1].bias.view(6, d)[2].fill_(1.)   # attention gate
                block.ada[-1].bias.view(6, d)[5].fill_(1.)   # mlp gate
        nn.init.normal_(self.out.weight, std=.02)
        nn.init.zeros_(self.out.bias)
        q, k = torch.arange(c+h)[:, None], torch.arange(c+h)[None]
        mask = (k < c) | (k <= q) if cfg.causal else torch.ones(c+h, c+h, dtype=torch.bool)
        self.register_buffer('mask', mask, persistent=False)

    def forward(self, z, eps):
        """z: (B, C, latent), eps: (B, horizon, noise) -> action blocks (B, horizon, action)."""
        c, h = z.size(1), eps.size(1)
        if self.cfg.arch == 'mlp':
            x = self.inp(torch.cat([z.flatten(1), eps.flatten(1)], -1))
            for block in self.res:
                x = block(x)
            return self.head(x).view(len(z), self.cfg.horizon, self.cfg.action_dim)
        if h != self.cfg.horizon and not self.cfg.causal:
            raise ValueError('a non-causal generator always produces the full horizon')
        tokens = torch.cat([self.obs_in(z), self.noise_in(eps)], 1)+self.pos[:, :c+h]
        cond = torch.cat([self.cond[:, :1].expand(len(z), c, -1), self.cond[:, 1:].expand(len(z), h, -1)], 1)
        mask = self.mask[:c+h, :c+h]
        for block in self.blocks:
            tokens = block(tokens, cond, mask)
        shift, scale = self.out_ada(cond[:, c:]).chunk(2, -1)
        return self.out(modulate(self.norm(tokens[:, c:]), shift, scale))

    def noise(self, n, generator=None, device=None):
        return torch.randn(n, self.cfg.horizon, self.cfg.noise_dim, device=device or self.pos.device,
                           generator=generator)

    @torch.no_grad()
    def candidates(self, z, actions, mask, m, generator=None, chunk=8192):
        """Draw m noise vectors per data point and measure how close each generated chunk is.

        Returns eps (B, m, H, noise) and dist (B, m): mean squared error per action dimension over
        the valid (unmasked) blocks, i.e. the squared RMS distance in z-scored action units.
        """
        b = len(z)
        eps = torch.randn(b, m, self.cfg.horizon, self.cfg.noise_dim, device=z.device, generator=generator)
        zs = z[:, None].expand(-1, m, -1, -1).reshape(b*m, *z.shape[1:])
        flat = eps.view(b*m, *eps.shape[2:])
        out = torch.cat([self(zs[i:i+chunk], flat[i:i+chunk]).float() for i in range(0, b*m, chunk)])
        err = (out.view(b, m, *out.shape[1:])-actions[:, None]).square().mean(-1)   # (B, m, H)
        weight = mask[:, None].float()
        dist = (err*weight).sum(-1)/weight.sum(-1).clamp(min=1)
        return eps, dist

    def loss(self, z, actions, mask, m=20, rs_eps=0., generator=None, rs_quantile=0.):
        """Conditional RS-IMLE loss. Distances are RMS errors in z-scored action units.

        rs_eps        fixed rejection radius (0: plain IMLE).
        rs_quantile   adaptive radius, recomputed for every batch: that quantile of the batch's
                      nearest-sample distances. With 0.25 the best-covered quarter of the data points
                      lose their nearest sample and train on the next one outside the radius.
        Data points whose m samples all fall inside the radius are already covered and get no
        gradient this step. Returns (loss, stats).
        """
        eps, dist = self.candidates(z, actions, mask, m, generator)
        closest = dist.min(1).values
        radius = torch.quantile(closest.float(), rs_quantile) if rs_quantile else closest.new_tensor(rs_eps**2)
        valid = dist > radius if rs_quantile else dist >= radius
        masked = dist.masked_fill(~valid, float('inf'))
        nearest, j = masked.min(1)
        keep = torch.isfinite(nearest)
        chosen = eps[torch.arange(len(z), device=z.device), j]
        err = (self(z, chosen).float()-actions).square().mean(-1)
        weight = mask.float()*keep[:, None]
        loss = (err*weight).sum()/weight.sum().clamp(min=1)
        stats = dict(nearest=float(closest.mean()), mean=float(dist.mean()), rs_eps=float(radius.sqrt()),
                     chosen=float(nearest[keep].mean()) if keep.any() else 0.,
                     rejected=float((~valid).float().mean()), skipped=float((~keep).float().mean()))
        return loss, stats

    @torch.no_grad()
    def sample(self, z, steps=None, n_steps=None, lag=None, generator=None):
        """Same signature as DFPolicy.sample; n_steps and lag are ignored (generation is one step)."""
        h = steps or self.cfg.horizon
        eps = torch.randn(len(z), self.cfg.horizon, self.cfg.noise_dim, device=z.device, generator=generator)
        eps = eps*self.temperature
        if self.cfg.causal and self.cfg.arch == 'transformer':
            return self(z, eps[:, :h]).float()
        return self(z, eps).float()[:, :h]
