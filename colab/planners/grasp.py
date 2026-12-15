"""The scene-feature policy with grasps by box width, from the camera alone.

The demonstration controller takes the hand position and the open and closed finger shapes of a grasp from a
calibration by box width (50, 55, 60 mm) and material; the policy cannot see the width and uses about one grasp for
every box. Here, on top of planners/scene.py:

  PropsNet (night/props.py)   reads width group and height of the four boxes from the first frame of the episode
  ReachNet (night/reach.py)   reads, while the hand comes down on a box, its offset to the box and the start slot
                              of the box, which gives the group of the box in the hand
  position                    during the descent the wrist x/y actions steer the hand to the demonstrations'
                              position for that width (proportional, reach_gain)
  fingers                     while the box is known, the finger targets follow the demonstrations' path for it,
                              open shape -> closed shape; how far along the path they are is integrated from the
                              policy's own finger actions, so the policy still decides when to close and to open
                              (not on the way to a tower). The finger targets are known exactly from the executed
                              actions (increments of 0.15 rad per unit, clipped to the actuator range).
  grip_map                    "2:1,5:4": 60 mm boxes are grasped the way the demonstrations grasp 55 mm ones (their
                              own calibration puts the grasp point 20 mm further along the hand, which these
                              corrections do not reproduce; in the policy's own rollouts 60 mm boxes grasped the
                              55 mm way joined the tower in 94%, the 50 mm way in 80%).
                              grip_groups "0,1,3,4" instead leaves 60 mm boxes to the policy.

  release_hold                N > 0: after a box is let go at the tower the wrist stays at rest for N blocks while
                              the fingers finish opening (the demonstrations keep the wrist still during the release).
  release_reference           true: when a box is let go at the tower the fingers open to the fully open reference
                              pose, not to the (narrower) pre-grasp shape of the box's group, which drags tall
                              55 and 60 mm boxes along when the hand leaves.
  order                       true: keep the demonstrations' order, short boxes first. When the free hand comes down
                              on a tall box while a short one still stands in its start slot (heights from PropsNet,
                              occupied slots from SceneNet), the wrist is taken to that short box at constant height
                              (the start slots are 170 and 300 mm apart; the travelled distance is counted from the
                              commanded wrist motion) and the policy goes on from there. Without it 13.5% of the
                              episodes take a tall box early and 72% of those end with four boxes, against 98%.

With a policy that was trained with box-group inputs (night/rsi3_round.sh: five more numbers per frame, the width
and material of the box that the hand reaches for or holds; optionally four more, what ReachNet reads) the planner
feeds them, and the corrections can be switched off: retarget=false leaves the fingers to the policy, reach_gain=0
the hand position.

Nothing but the two camera views is used.
  --planner planners.grasp:Planner --kwargs '{"candidates": 1, "temperature": 0, "execute": 2, "servo_gain": 0.5,
      "scene": "checkpoints/scene/s1/scene.pt", "props": "checkpoints/props/p2/props.pt",
      "reach": "checkpoints/reach/r3/reach.pt", "grip_table": "checkpoints/scene/grip_table.npz", "grip_map": "2:1,5:4"}'
"""
from pathlib import Path
import sys

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.scene import Planner as ScenePlanner

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'night'))
from grip import FINGER_SCALE, GROUP_FEATURES, REACH_FEATURES, FingerTracker, group_onehot   # noqa: E402
from props import load_props                    # noqa: E402
from reach import load_reach                    # noqa: E402


SLOT_XY = np.array([[-170., -150.], [-170., 150.], [-340., -150.], [-340., 150.]])   # start slots, object order, mm


def _path(p):
    return Path(p) if Path(p).is_absolute() else ROOT/p


class Planner(ScenePlanner):

    def __init__(self, policy_path, device='cuda', props=None, reach=None, grip_table=None, reach_gain=.5,
                 grip_map='', grip_groups=None, retarget=True, order=False, servo_max=0., servo_freeze=-1.,
                 release_reference=False, release_hold=0, **kwargs):
        if props is None or reach is None or grip_table is None:
            raise ValueError('pass props=, reach= and grip_table= (see the module docstring)')
        super().__init__(policy_path, device, **kwargs)
        self.props = load_props(_path(props), device)
        self.reach = load_reach(_path(reach), device)
        self.table = dict(np.load(_path(grip_table), allow_pickle=True))
        self.pattern = np.load(ROOT/'checkpoints/scene/release_pattern.npy')
        self.reach_gain, self.retarget, self.order = float(reach_gain), bool(retarget), bool(order)
        self.servo_max, self.servo_freeze = float(servo_max), float(servo_freeze)
        self.release_reference, self.release_hold = bool(release_reference), int(release_hold)
        self.remap = {5: 2, **{int(a): int(b) for a, b in (pair.split(':') for pair in grip_map.split(',') if pair)}}
        self.allowed = None if grip_groups is None else {int(v) for v in str(grip_groups).split(',')}
        # action units of closing along the release pattern from the open to the closed shape: the shortest of all
        # groups, so that the policy's closing always completes the path
        self.path_units = float(min(-(self.table['table'][k]-self.table['open'][k]) @ self.pattern
                                    for k in range(len(self.table['table'])))/FINGER_SCALE)
        self._new_episode()

    def _new_episode(self):
        self.fingers = FingerTracker(self.table)
        self.slot_group = self.slot_tall = self.cur_group = self.cur_tall = self.steer = None
        self.held_tall = self.top_tall = None
        self.placing = self.was_held = False
        self.hold_left = 0
        self.steers = self.count_seen = 0
        self.cur_block, self.blocks, self.lam, self.approached, self.unknown_run = -99, 0, 0., False, 99

    def reset(self, *args, **kwargs):
        out = super().reset(*args, **kwargs)
        if hasattr(self, 'table'):     # the base class resets once before the tables are loaded
            self._new_episode()
        return out

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        x = torch.from_numpy(np.ascontiguousarray(frame[None])).to(self.device)
        z = self._encode(frame[None])[0]
        feats = self.scene.features(x)[0]
        reach = self.reach.offsets(x)[0].cpu().numpy()        # valid, dx, dy, dz (mm), start slot
        if self.slot_group is None:                           # first frame of the episode
            groups, talls = self.props.props(x)
            self.slot_group, self.slot_tall = groups[0], talls[0]
        held = bool(feats[5] > .5)
        # the group of the box that the hand comes down on or holds
        if held:
            if self.cur_group is not None:
                self.cur_block = self.blocks
        elif reach[0] > .5 and reach[4] >= 0:
            self.cur_group, self.cur_block = int(self.slot_group[int(reach[4])]), self.blocks
            self.cur_tall = bool(self.slot_tall[int(reach[4])])
        if self.blocks-self.cur_block > 6:
            self.cur_group = None
        grp = None if self.cur_group is None else self.remap.get(self.cur_group, self.cur_group)
        known = grp is not None and (self.allowed is None or grp in self.allowed)

        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        zp = torch.cat([z, feats])
        extra = self.policy.cfg.latent_dim-len(zp)
        if self.policy.cfg.latent_dim == len(z):              # a policy without scene-feature inputs (the released
            zp, extra = z, 0                                  # one): the corrections still read SceneNet
        elif extra not in (0, GROUP_FEATURES, GROUP_FEATURES+REACH_FEATURES):
            raise ValueError('planners.grasp expects a policy trained with the scene features (and box-group inputs)')
        if extra:                                             # the box in the hand, as the policy was told in training
            zp = torch.cat([zp, torch.from_numpy(group_onehot(grp)).to(self.device)])
        if extra > GROUP_FEATURES:                            # and what ReachNet reads
            r = torch.from_numpy(reach[:4].astype(np.float32)).to(self.device)
            zp = torch.cat([zp, r[:1], r[1:]/50.])
        self.history = (self.history+[(zp-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            chunk = self.plan(torch.stack(pctx)[None], goal)
            raw = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0).copy()
        count = int(round(float(feats[6])*4))                 # which box is on top of the tower: the one placed last
        if held and self.cur_group is not None and self.cur_tall is not None:
            self.held_tall = self.cur_tall
        if count > self.count_seen:
            self.top_tall, self.count_seen = self.held_tall, count
        servo_mm = reach_mm = 0.
        if self.servo_gain and feats[1] > .5:                 # approach to a placement: correct the alignment
            corr = self.servo_gain*feats[2:4].cpu().numpy()*50.              # mm in this block
            if self.servo_max and float(np.linalg.norm(corr)) > self.servo_max:
                corr = corr*self.servo_max/float(np.linalg.norm(corr))
            if self.servo_freeze >= 0 and self.top_tall is not None and self.held_tall is not None:
                contact = (85. if self.held_tall else 55.)/2+(85. if self.top_tall else 55.)/2
                if float(feats[4])*50. < contact+self.servo_freeze:          # resting on the tower: hands off
                    corr = corr*0.
            block[:, :2] = np.clip(block[:, :2]-corr/75., -1, 1)
            servo_mm = float(np.linalg.norm(corr))
        steering = False
        if self.order:                                        # short boxes first
            occupied = (feats[7:11] > .5).cpu().numpy()[[2, 3, 0, 1]]        # SceneNet's slot order -> objects
            a = int(reach[4]) if reach[0] > .5 else -1
            if self.steer is None and not held and a >= 0 and self.slot_tall[a] and reach[3] > 70 and self.steers < 3:
                shorts = [k for k in range(4) if occupied[k] and not self.slot_tall[k] and k != a]
                if shorts:                                    # over a tall box, and a short one is left
                    b = min(shorts, key=lambda k: float(np.linalg.norm(SLOT_XY[k]-SLOT_XY[a])))
                    gb = self.remap.get(int(self.slot_group[b]), int(self.slot_group[b]))
                    rem = SLOT_XY[b]-SLOT_XY[a]-(reach[1:3]-self.table['reach'][gb])
                    self.steer, self.steers = dict(slot=b, rem=rem.astype(np.float64), k=0), self.steers+1
            if self.steer is not None:
                st = self.steer
                if a == st['slot'] or float(np.linalg.norm(st['rem'])) < 8 or st['k'] >= 14 or held:
                    self.steer = None
                else:
                    act = st['rem']/75.
                    act = act*min(1., .6/max(1e-6, float(np.abs(act).max())))     # at most 45 mm per block
                    block[:, :2], block[:, 2] = act[None], 0.
                    st['rem'], st['k'], steering = st['rem']-75.*act, st['k']+1, True
        if self.reach_gain and not steering and known and reach[0] > .5 and reach[3] > 30:   # coming down on a box: its grasp position
            block[:, :2] = np.clip(block[:, :2]-self.reach_gain*(reach[1:3]-self.table['reach'][grp])/75., -1, 1)
            reach_mm = float(np.linalg.norm(self.reach_gain*(reach[1:3]-self.table['reach'][grp])))
        # fingers
        self.approached = held and (self.approached or bool(feats[1] > .5))
        self.placing = (self.placing or self.approached) and not (reach[0] > .5 and not held)
        if self.release_hold and not held and self.was_held and self.placing:
            self.hold_left = self.release_hold                # the box has just been let go at the tower
        if held:
            self.hold_left = 0
        self.was_held = held
        if not self.retarget:
            pass                                              # the policy's own finger actions
        elif not known:
            # the policy's own finger actions; right after a retargeted grasp back to the reference pose first
            self.lam, self.unknown_run = 0., self.unknown_run+1
            if self.unknown_run <= 4 and not held:
                block[:, 3:] = np.clip((self.table['reference']-self.fingers.targets)/FINGER_SCALE/len(block), -1, 1)[None]
        else:
            self.unknown_run = 0
            lam = self.lam-float((np.clip(block[:, 3:], -1, 1) @ self.pattern).sum())/self.path_units
            if held and not self.approached and feats[6] > .1:
                lam = max(lam, self.lam)                      # no opening on the way to a tower
            holding = self.hold_left > 0
            if holding:                                       # wrist at rest, fingers open the rest of the way
                self.hold_left -= 1
                lam = min(lam, self.lam-1./max(1, self.release_hold-1))
            self.lam = float(np.clip(lam, 0., 1.))
            # letting go at the tower: all the way open, not back to the pre-grasp shape of the group
            base = self.table['reference'] if self.release_reference and self.placing else self.table['open'][grp]
            target = base+self.lam*(self.table['table'][grp]-base)
            block[:, 3:] = np.clip((target-self.fingers.targets)/FINGER_SCALE/len(block), -1, 1)[None]
            if holding:
                block[:, :3] = 0
        self.fingers.update(block)
        # what the planner read and did in this block (for replays; not used by the planner itself)
        self.trace = dict(count=count, held=held, approach=bool(feats[1] > .5), slots=(feats[7:11] > .5).cpu().numpy()[[2, 3, 0, 1]].astype(np.int8),
                          group=-1 if grp is None else int(grp), box=-1 if self.cur_group is None else int(self.cur_group),
                          reach=bool(reach[0] > .5), lam=float(self.lam), fingers=bool(known and self.retarget),
                          steer=bool(steering), servo_mm=servo_mm, reach_mm=reach_mm)
        self.blocks += 1
        block = block.astype(np.float32)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
