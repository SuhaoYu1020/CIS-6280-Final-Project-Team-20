"""A policy that sees scene features read from the camera frame, with a correction of the placement.

The frozen world-model latent does not tell the policy what it needs to stack reliably: which start slots still
hold a box (right in 63-70% of the frames with a free hand) and where a carried box is relative to the tower
(to about 7 mm). SceneNet (night/scene.py) reads both from the raw 128x256 frame (slots right in 98%, offset to
2 mm). Here its eleven features are appended to the latent of every frame, for a policy trained on such extended
latents (night/align_merge.py --features scene), and during the approach to a placement the wrist x/y actions get
the proportional correction  -servo_gain * offset / 75  (an action unit held for a block moves the wrist 75 mm).

Nothing but the two camera views is used. One sample per plan (candidates=1); start noise as planners/temp.py.
  --planner planners.scene:Planner --kwargs '{"scene": "checkpoints/scene/s1/scene.pt", "temperature": 0,
                                              "execute": 2, "candidates": 1, "servo_gain": 0.5}'
"""
from pathlib import Path
import sys

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.temp import Planner as TempPlanner

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'night'))
from scene import load_scene   # noqa: E402


class Planner(TempPlanner):

    def __init__(self, policy_path, device='cuda', scene=None, servo_gain=.5, **kwargs):
        if scene is None:
            raise ValueError('pass scene="checkpoints/scene/<name>/scene.pt"')
        super().__init__(policy_path, device, **kwargs)
        self.scene = load_scene(Path(scene) if Path(scene).is_absolute() else ROOT/scene, device)
        self.servo_gain = float(servo_gain)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        feats = self.scene.features(torch.from_numpy(np.ascontiguousarray(frame[None])).to(self.device))[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        zp = torch.cat([z, feats]) if self.policy.cfg.latent_dim == len(z)+len(feats) else z
        self.history = (self.history+[(zp-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            chunk = self.plan(torch.stack(pctx)[None], goal)
            raw = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        if self.servo_gain and feats[1] > .5:   # approach to a placement: correct the alignment
            block = block.copy()
            block[:, :2] = np.clip(block[:, :2]-self.servo_gain*feats[2:4].cpu().numpy()*50./75., -1, 1)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
