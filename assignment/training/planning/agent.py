"""Closed-loop policy agent and goal-conditioned planning agent."""
import contextlib
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import load_policy


class LatentPolicyAgent:
    """Closed-loop controller that samples action chunks from the diffusion-forcing policy.

    Call step(frame) at every block boundary (every STRIDE=5 control steps) with the tiled
    (128, 256, 3) uint8 RGB frame; returns the (STRIDE, 25) float32 raw actions in [-1, 1]
    for that block.
    """

    def __init__(self, policy_path, device='cuda', generate=None, execute=1, n_steps=10, lag=0, seed=0,
                 world_model=None):
        from assignment.training.training.jepa import load_model
        self.policy, info = load_policy(policy_path, device)
        wm_path = Path(world_model or info['encoder'])
        if not wm_path.exists():
            raise FileNotFoundError(
                f"World-model checkpoint not found at '{wm_path}'. Pass world_model='path/to/model.pt' "
                f"or set ckpt['info']['encoder'] in '{policy_path}' to your local world-model file."
            )
        self.encoder, _ = load_model(wm_path, device)
        self.device, self.info = str(device), info
        self._device_type = torch.device(device).type
        self._amp_dtype = amp_dtype()
        self.generate = generate or self.policy.cfg.horizon
        self.execute, self.n_steps, self.lag = execute, n_steps, lag
        if not 1 <= execute <= self.generate <= self.policy.cfg.horizon:
            raise ValueError('need 1 <= execute <= generate <= horizon')
        self.z_mean = torch.tensor(info['z_mean'], device=device)
        self.z_std = torch.tensor(info['z_std'], device=device)
        self.a_mean = np.asarray(info['action_mean'], np.float32)
        self.a_std = np.asarray(info['action_std'], np.float32)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.reset()

    def _autocast(self):
        if self._device_type == 'cuda':
            return torch.autocast('cuda', self._amp_dtype)
        return contextlib.nullcontext()

    def reset(self, seed=None):
        """Start an episode. Passing a seed (e.g. the scene seed) makes the episode's samples
        independent of which episodes this agent ran before."""
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.history, self.queue = [], []

    @torch.no_grad()
    def step(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator)[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner that scores candidate policy chunks with the latent world model.

    At each replanning step:
      1. Encode the current tiled RGB frame I_k into a latent z_k in R^192 and advance the
         subgoal index m whenever ||z_k - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2.
      2. Draw `candidates` chunks of `generate` action blocks from the policy.
      3. Roll each candidate chunk forward in the world model from the last C<=3 real frame
         latents (and the action blocks executed between them) to predict latents z_hat.
      4. Execute the first `execute` blocks of the candidate whose final predicted latent
         z_hat_{k+generate} is closest in squared L2 distance to the active subgoal g_m.

    Goals are an ordered subgoal sequence; the index advances monotonically
    while ||z - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2, with g_{-1} the latent of init_frame.
    Call reset(goal_frames, init_frame, seed) per episode and step(frame) every STRIDE steps.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)

    def goal_index(self, z):
        while self.index < len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.index += 1
        return self.index

    def score(self, pred, goal):
        """Cost per candidate (lower is better). pred: (n, generate, D) predicted latents, goal: (D,)."""
        return (pred[:, -1]-goal).square().sum(-1)

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator)
            best = 0
            if n > 1:
                # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
                # and the current frame with the n candidate chunks of length `generate`.
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = self.score(pred.float(), goal)
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block


class TrajectoryPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent that scores the whole predicted trajectory instead of only its final latent.

    cost_n = sum_k w_k ||z_hat^(n)_k - g_m||_2^2 / sum_k w_k, with w_k = (k/generate)^power.
    power=0 weights every block equally; larger powers approach the baseline's final-latent cost.
    """

    def __init__(self, policy_path, device='cuda', power=1., **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.power = power

    def score(self, pred, goal):
        h = pred.size(1)
        w = (torch.arange(1, h+1, device=pred.device, dtype=pred.dtype)/h)**self.power
        return ((pred-goal).square().sum(-1)*w).sum(-1)/w.sum()


class SwitchingPlanningAgent(TrajectoryPlanningAgent):
    """Planner with extra subgoal-switching rules on top of the baseline tau rule.

    The baseline index often stalls on an early subgoal for the whole episode (the policy's
    scene never matches the scripted frame closely enough), so the planner keeps chasing a
    stale target. Optional rules, applied after the tau rule, all monotone:
      lookahead=W   jump to the closest of g_m..g_{m+W} (by latent distance).
      time_scale=s  never lag behind the scripted schedule slowed down by s: subgoal m is
                    reached in the scripted run at block 16(m+1), so index >= t // (16 s).
      stall=K       advance by one if the index has not moved for K replanning steps.
    power=None keeps the baseline final-latent score; a number uses the trajectory score.
    """

    def __init__(self, policy_path, device='cuda', lookahead=0, time_scale=0., stall=0, power=None, **kwargs):
        super().__init__(policy_path, device, power=power, **kwargs)
        self.lookahead, self.time_scale, self.stall = lookahead, time_scale, stall

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.t = self.last_move = 0

    def goal_index(self, z):
        before, last = self.index, len(self.goals)-1
        super().goal_index(z)
        if self.lookahead:
            hi = min(self.index+self.lookahead, last)
            self.index += int((self.goals[self.index:hi+1]-z).square().sum(-1).argmin())
        if self.time_scale:
            self.index = max(self.index, min(last, int(self.t//(16*self.time_scale))))
        if self.stall and self.t-self.last_move >= self.stall and self.index == before:
            self.index = min(self.index+1, last)
        if self.index != before:
            self.last_move = self.t
        self.t += 1
        return self.index

    def score(self, pred, goal):
        if self.power is None:
            return GoalPlanningAgent.score(self, pred, goal)
        return super().score(pred, goal)


class CEMPlanningAgent(GoalPlanningAgent):
    """Cross-entropy-method refinement on top of the baseline candidate selection.

    Iteration 0 is the baseline: `candidates` policy chunks (plus, with warm=True, the previous
    best chunk shifted by one block) scored by the world model. Each of `iters` further rounds
    keeps the `elites` lowest-cost chunks and draws `candidates` new ones around them:
      mode='prior'     re-noise an elite to flow time t0=`renoise` (x = (1-t0) a + t0 eps) and
                       integrate the policy's velocity field back to t=0, so new chunks stay on
                       the policy's action distribution (SDEdit-style local resampling).
      mode='gaussian'  classic CEM: sample N(mean, std) of the elites in normalized action
                       space, clipped to the valid raw action range.
    Elites are carried over, so the best predicted cost never gets worse across rounds.
    """

    def __init__(self, policy_path, device='cuda', iters=2, elites=4, renoise=.5, mode='prior', warm=True, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.iters, self.elites, self.renoise, self.mode, self.warm = iters, elites, renoise, mode, warm
        self.lo = torch.tensor((-1-self.a_mean)/self.a_std, device=device)
        self.hi = torch.tensor((1-self.a_mean)/self.a_std, device=device)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.plan = None

    def _cost(self, blocks, goal):
        n = len(blocks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        return self.score(pred.float(), goal)

    def _propose(self, pz, elite, n):
        if self.mode == 'gaussian':
            noise = torch.randn((n,)+elite.shape[1:], device=elite.device, generator=self.generator)
            x = elite.mean(0)+(elite.std(0)+1e-3)*noise
            return torch.maximum(torch.minimum(x, self.hi), self.lo)
        a = elite[torch.arange(n, device=elite.device) % len(elite)]
        k = max(1, round(self.renoise*self.n_steps))
        ts = torch.linspace(self.renoise, 0, k+1).tolist()
        x = (1-ts[0])*a+ts[0]*torch.randn(a.shape, device=a.device, generator=self.generator)
        z = pz.expand(n, -1, -1)
        for t_now, t_next in zip(ts[:-1], ts[1:]):
            v = self.policy(z, x, torch.full(a.shape[:2], t_now, device=a.device)).float()
            x = x+(t_next-t_now)*v
        return x

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            pz, n = torch.stack(pctx)[None], self.candidates
            blocks = self.policy.sample(pz.expand(n, -1, -1), self.generate, self.n_steps, self.lag, self.generator)
            if self.warm and self.plan is not None:
                blocks = torch.cat([blocks, torch.cat([self.plan[1:], self.plan[-1:]])[None]])
            cost = self._cost(blocks, goal)
            for _ in range(self.iters):
                keep = cost.argsort()[:self.elites]
                new = self._propose(pz, blocks[keep], n)
                blocks, cost = torch.cat([blocks[keep], new]), torch.cat([cost[keep], self._cost(new, goal)])
            best = int(cost.argmin())
            self.plan, self.last_distance = blocks[best], cost
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
