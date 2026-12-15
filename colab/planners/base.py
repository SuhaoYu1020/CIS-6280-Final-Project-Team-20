"""Shared planner base class: the course baseline GoalPlanningAgent, split into overridable hooks.

With default settings, PlannerBase takes exactly the same actions as GoalPlanningAgent.
Override any of:
  goal_index(z)              which subgoal is active (baseline: monotone tau rule)
  score(pred, goal)          cost of each candidate's predicted latents, lower is better
  plan(pz, goal)             pick the next action chunk (baseline: best of `candidates` policy samples)
"""
import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class PlannerBase(GoalPlanningAgent):

    def score(self, pred, goal):
        """pred: (n, generate, 192) predicted latents, goal: (192,). Returns (n,) costs."""
        return (pred[:, -1]-goal).square().sum(-1)

    def rollout_cost(self, blocks, goal):
        """Imagine each of the n candidate chunks (n, generate, 125) with the world model and score it."""
        n = len(blocks)
        # Pair the C-1 earlier context frames with the blocks executed after them.
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        return self.score(pred.float(), goal)

    def sample_policy(self, pz, n):
        """n policy chunks (n, generate, 125) in normalized action space from policy context pz (1, C, 192)."""
        return self.policy.sample(pz.expand(n, -1, -1), self.generate, self.n_steps, self.lag, self.generator)

    def plan(self, pz, goal):
        """Return the chosen chunk (generate, 125), normalized. Baseline: argmin cost over policy samples."""
        blocks = self.sample_policy(pz, self.candidates)
        if self.candidates == 1:
            return blocks[0]
        self.last_distance = self.rollout_cost(blocks, goal)
        return blocks[int(self.last_distance.argmin())]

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
            chunk = self.plan(torch.stack(pctx)[None], goal)
            raw = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
