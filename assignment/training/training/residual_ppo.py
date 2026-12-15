"""Residual PPO on top of a frozen action-chunk policy: networks and the PPO update.

The frozen policy (diffusion forcing or RS-IMLE) proposes the next action block from the camera
latent, exactly as in evaluation. A small Gaussian actor sees the same latent plus the proposed
block and adds one bounded 25-D correction, held for the 5 control steps of the block:

    executed[k] = clip(base[k] + scale * u, -1, 1),   u ~ N(tanh(actor(z, base)), std^2)

The actor's last layer starts at zero, so training starts from the frozen policy's behaviour.

A second actor (SelectActor) explores without leaving the frozen policy's own action distribution:
the policy proposes K blocks, the actor scores each one and PPO learns which proposal to execute.
With zero scores the choice is uniform, which is exactly one sample of the frozen policy.
The critic is only used during training and reads the simulator's privileged state features
(assignment.training.data.task.features), which makes the value much easier to learn; the actor,
and therefore the deployed policy, still sees nothing but the two camera views.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE


@dataclass
class ResidualConfig:
    latent_dim: int = 192
    block_dim: int = STRIDE*RAW_ACTION_DIM
    action_dim: int = RAW_ACTION_DIM
    hidden: int = 512
    scale: float = .2          # largest correction in raw action units (actions live in [-1, 1])
    init_std: float = .15      # exploration std of u at the start of training


def mlp(dim_in, hidden, dim_out):
    return nn.Sequential(nn.Linear(dim_in, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim_out))


class ResidualActor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = mlp(cfg.latent_dim+cfg.block_dim, cfg.hidden, cfg.action_dim)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), float(torch.tensor(cfg.init_std).log())))

    def mean(self, z, base):
        """z: (B, latent) z-scored latent, base: (B, block) z-scored proposed block -> (B, action) in [-1, 1]."""
        return torch.tanh(self.net(torch.cat([z, base], -1)))

    def dist(self, z, base):
        return torch.distributions.Normal(self.mean(z, base), self.log_std.clamp(-5., 0.).exp())

    def correct(self, raw_base, u):
        """raw_base: (B, STRIDE, action) in [-1, 1], u: (B, action) -> executed raw block."""
        return (raw_base+self.cfg.scale*u[:, None]).clamp(-1, 1)

    def evaluate(self, z, base, u):
        """Log-probability of the stored action u and the policy entropy, for the PPO update."""
        dist = self.dist(z, base)
        return dist.log_prob(u).sum(-1), dist.entropy().sum(-1)


@dataclass
class SelectConfig:
    latent_dim: int = 192
    block_dim: int = STRIDE*RAW_ACTION_DIM
    hidden: int = 512
    candidates: int = 8        # blocks proposed by the frozen policy at every decision
    temperature: float = 1.    # scale of the start noise of the proposals (1 = the released sampler)
    mode: bool = False         # proposal 0 starts from zero noise: the policy's deterministic block
    mode_logit: float = 0.     # fixed head start of proposal 0 (3 -> chosen 74% of the time at the start)
    execute: int = 1           # blocks per proposal: the chosen chunk is executed completely before the next decision
    scales: tuple = ()         # start-noise scale of every proposal (replaces temperature and mode), e.g. 0 .5 .5 1 1 1.5
    memory: int = 0            # >0: the actor also sees memory_features over this many blocks (latent_dim includes them)
    episode_blocks: int = 359  # blocks in a full episode, for the elapsed-time feature


def memory_features(z, past, elapsed):
    """What a memoryless selector cannot see. z, past: (latent,) z-scored camera latents now and a few
    decisions ago; elapsed: fraction of the episode already played. Returns (latent+2,): the change of
    the latent, its root-mean-square size (small = the hand has stopped) and the elapsed fraction."""
    dz = z-past
    return torch.cat([dz, dz.square().mean().sqrt()[None], dz.new_tensor([elapsed])])


@torch.no_grad()
def propose(policy, z, cfg, generator=None, n_steps=10):
    """cfg.candidates proposals of a frozen diffusion-forcing policy for one latent.

    z: (1, latent) z-scored -> (K, execute*block) z-scored: every proposal is a chunk of cfg.execute
    consecutive blocks (1 by default). The Euler sampler of DFPolicy.sample (lag 0) with the start noise
    scaled by cfg.temperature; with cfg.mode proposal 0 starts from zero noise. cfg.scales gives every
    proposal its own noise scale instead (0 = the deterministic chunk).
    With temperature 1, mode off and one block this is exactly policy.sample(z repeated K times, 1 block).
    """
    k, e = cfg.candidates, cfg.execute
    x = torch.randn(k, e, policy.cfg.action_dim, device=z.device, generator=generator)
    if cfg.scales:
        x = x*torch.tensor(cfg.scales, device=z.device, dtype=x.dtype)[:, None, None]
    else:
        x = cfg.temperature*x
        if cfg.mode:
            x[0] = 0
    ctx = z[:, None].expand(k, -1, -1)
    for s in range(n_steps):
        t_now, t_next = 1-s/n_steps, 1-(s+1)/n_steps
        x = x+(t_next-t_now)*policy(ctx, x, torch.full((k, e), t_now, device=z.device)).float()
    return x.flatten(1)


class SelectActor(nn.Module):
    """Categorical policy over the frozen policy's K proposed blocks (one shared scorer per proposal).

    The scorer sees the latent, the proposal and a flag that marks proposal 0 when it is the
    deterministic block (cfg.mode), so it can learn when to leave the deterministic behaviour.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = mlp(cfg.latent_dim+cfg.execute*cfg.block_dim+1, cfg.hidden, 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def logits(self, z, cands):
        """z: (B, latent), cands: (B, K, block), both z-scored -> (B, K)."""
        flag = torch.zeros(*cands.shape[:2], 1, device=cands.device, dtype=cands.dtype)
        if self.cfg.scales:   # mark the deterministic proposals
            flag[:, [i for i, v in enumerate(self.cfg.scales) if v == 0]] = 1
        elif self.cfg.mode:
            flag[:, 0] = 1
        x = torch.cat([z[:, None].expand(-1, cands.size(1), -1), cands, flag], -1)
        return self.net(x).squeeze(-1)+self.cfg.mode_logit*flag.squeeze(-1)

    def dist(self, z, cands):
        return torch.distributions.Categorical(logits=self.logits(z, cands))

    def evaluate(self, z, cands, k):
        dist = self.dist(z, cands)
        return dist.log_prob(k.long()), dist.entropy()


class Critic(nn.Module):
    """Value of the privileged state; inputs are z-scored with running statistics."""

    def __init__(self, obs_dim, hidden=512):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 1)
        self.register_buffer('mean', torch.zeros(obs_dim))
        self.register_buffer('var', torch.ones(obs_dim))
        self.register_buffer('count', torch.tensor(1e-4))

    @torch.no_grad()
    def update_stats(self, obs):
        n = obs.size(0)
        total = self.count+n
        delta = obs.mean(0)-self.mean
        self.var.copy_((self.var*self.count+obs.var(0, unbiased=False)*n+delta.square()*self.count*n/total)/total)
        self.mean.add_(delta*n/total)
        self.count.copy_(total)

    def forward(self, obs):
        return self.net(((obs-self.mean)/(self.var.sqrt()+1e-6)).clamp(-10, 10)).squeeze(-1)


class ReturnScale:
    """Running std of the bootstrapped returns; rewards are divided by it so value targets are O(1)."""

    def __init__(self):
        self.mean, self.var, self.count = 0., 1., 1e-4

    def update(self, x):
        n, mean, var = x.numel(), float(x.mean()), float(x.var(unbiased=False))
        total = self.count+n
        delta = mean-self.mean
        self.var = (self.var*self.count+var*n+delta**2*self.count*n/total)/total
        self.mean += delta*n/total
        self.count = total

    @property
    def std(self):
        return max(self.var**.5, 5e-2)


def gae(rewards, values, dones, last_value, gamma, lam):
    """rewards, values, dones: (T, N); dones[t] marks that the episode ended with transition t."""
    adv = torch.zeros_like(rewards)
    carry, next_value = torch.zeros_like(last_value), last_value
    for t in range(rewards.size(0)-1, -1, -1):
        alive = 1.-dones[t]
        delta = rewards[t]+gamma*next_value*alive-values[t]
        carry = delta+gamma*lam*alive*carry
        adv[t], next_value = carry, values[t]
    return adv, adv+values


def ppo_update(actor, critic, opt, batch, epochs=4, minibatches=4, clip=.2, value_coef=.5, entropy_coef=0.,
               max_grad=.5, target_kl=.03, generator=None):
    """batch: dict of flat tensors z, base, priv, u, logp, adv, ret. Returns averaged diagnostics."""
    n = batch['u'].size(0)
    adv = (batch['adv']-batch['adv'].mean())/(batch['adv'].std()+1e-8)
    logs, stop = [], False
    for _ in range(epochs):
        order = torch.randperm(n, device=batch['u'].device, generator=generator)
        for idx in order.chunk(minibatches):
            logp, entropy = actor.evaluate(batch['z'][idx], batch['base'][idx], batch['u'][idx])
            ratio = (logp-batch['logp'][idx]).exp()
            kl = (batch['logp'][idx]-logp).mean().item()
            if target_kl and kl > 1.5*target_kl:
                stop = True
                break
            surrogate = torch.minimum(ratio*adv[idx], ratio.clamp(1-clip, 1+clip)*adv[idx]).mean()
            value_loss = (critic(batch['priv'][idx])-batch['ret'][idx]).square().mean()
            loss = -surrogate+value_coef*value_loss-entropy_coef*entropy.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()), max_grad)
            opt.step()
            logs.append((surrogate.item(), value_loss.item(), kl, float(((ratio-1).abs() > clip).float().mean())))
        if stop:
            break
    keys = ('surrogate', 'value_loss', 'kl', 'clip_fraction')
    out = {k: sum(v)/len(v) for k, v in zip(keys, zip(*logs))} if logs else dict.fromkeys(keys, 0.)
    out['minibatches'] = len(logs)
    return out


def save_residual(path, actor, info):
    kind = 'select' if isinstance(actor, SelectActor) else 'residual'
    torch.save(dict(kind=kind, state_dict=actor.state_dict(), config=asdict(actor.cfg), info=info), path)


def load_residual(path, device='cpu'):
    """Load either actor kind (ckpt['kind'] is 'residual' or 'select')."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get('kind') == 'select':
        actor = SelectActor(SelectConfig(**ckpt['config'])).to(device)
    else:
        actor = ResidualActor(ResidualConfig(**ckpt['config'])).to(device)
    actor.load_state_dict(ckpt['state_dict'])
    return actor.eval(), ckpt['info']
