"""Chunk selection for a one-step (RS-IMLE) policy. Works with any policy checkpoint.

select='consistency'  IMLE Policy inference (Rana et al. 2025, Sec. IV-D): draw `candidates` chunks and
                      execute the one whose first blocks best continue the chunk chosen at the previous
                      replanning step; every `reset` replanning steps take a random chunk instead, so the
                      policy cannot lock onto a bad mode. Needs no world model and no subgoal.
select='goal'         the course baseline: world-model rollout, final latent closest to the subgoal.
select='both'         world-model cost + `weight` x consistency cost, each standardized over the candidates.
With candidates=1 every mode reduces to executing a single policy sample.
"""
import torch

from planners.base import PlannerBase


def standardize(x):
    return (x-x.mean())/(x.std()+1e-6)


class Planner(PlannerBase):

    def __init__(self, policy_path, device='cuda', select='consistency', reset=10, weight=1., temperature=None,
                 **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if temperature is not None:   # RS-IMLE policies only: scale of the sampling noise
            self.policy.temperature = float(temperature)
        if select not in ('consistency', 'goal', 'both'):
            raise ValueError(select)
        self.select, self.reset_every, self.weight = select, reset, weight

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.prev, self.replans = None, 0

    def consistency_cost(self, blocks):
        """Mean squared distance between each candidate's first blocks and the unexecuted rest of prev."""
        rest = self.prev[self.execute:]
        return (blocks[:, :len(rest)]-rest).square().mean((1, 2))

    def plan(self, pz, goal):
        blocks = self.sample_policy(pz, self.candidates)
        self.replans += 1
        fresh = self.prev is None or (self.reset_every and self.replans % self.reset_every == 0)
        if self.candidates == 1:
            best = 0
        elif self.select == 'goal':
            self.last_distance = self.rollout_cost(blocks, goal)
            best = int(self.last_distance.argmin())
        elif self.select == 'consistency':
            best = 0 if fresh else int(self.consistency_cost(blocks).argmin())
        else:
            cost = standardize(self.rollout_cost(blocks, goal))
            if self.prev is not None:
                cost = cost+self.weight*standardize(self.consistency_cost(blocks))
            best = int(cost.argmin())
        self.prev = blocks[best]
        return blocks[best]
