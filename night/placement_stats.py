"""What a placement looks like in the simulator state, beyond the horizontal offset.

PlacementLogger.step(row, count, step) is called after every control step with the simulator row
(env.env.history[-1]) and the stacked-box count. It records
  placements  when a box joins the tower: level, horizontal offset to the box below (mm), tilt of the new box
              (degrees between its nearest face normal and the vertical), yaw to the box below (degrees, modulo 90),
              vertical speed of the box in the last control step before it joined (mm/s), whether the hand was
              still gripping it, and how many control steps later the hand let go of it
  drops       when the tower loses boxes: how many control steps after the last placement, how tall it was, whether
              the hand was touching the box placed last / another tower box / nothing, the tilt of the top box then
Used by night/fastsim.py (policy rollouts).
"""
import numpy as np

from assignment.training.data.signals import tower


def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def tilt_deg(q):
    """Angle between the vertical and the box face normal closest to it (0 = lying flat on a face)."""
    return float(np.degrees(np.arccos(np.clip(np.abs(rot(q)[2]).max(), 0, 1))))


def yaw_deg(qa, qb):
    """Rotation about the vertical between two boxes, modulo 90 degrees, in [0, 45]."""
    def heading(q):
        r = rot(q)
        axis = r[:, np.argmin(np.abs(r[2]))]   # the most horizontal body axis
        return np.degrees(np.arctan2(axis[1], axis[0]))
    d = abs(heading(qa)-heading(qb)) % 90
    return float(min(d, 90-d))


class PlacementLogger:
    def __init__(self, goal, half):
        self.goal, self.half = goal, half
        self.peak, self.members, self.last = 0, np.zeros(4, bool), None
        self.placements, self.drops, self.prev_z = [], [], None
        self.release = None   # (index into placements, object) while waiting for the hand to let go

    def step(self, row, count, step):
        pose, touched = row['object_pose'], row['object_hand_contacts'] > 0
        if self.release is not None and not touched[self.release[1]]:
            self.placements[self.release[0]]['release_after'] = step-self.placements[self.release[0]]['step']
            self.release = None
        if count > self.peak:
            members = tower(row, self.goal, self.half)[0]
            new, below = np.flatnonzero(members & ~self.members), np.flatnonzero(members & self.members)
            if len(new) == 1:
                n = new[0]
                rec = dict(level=count, step=step, tilt=round(tilt_deg(pose[n, 3:]), 2), gripped=bool(touched[n]),
                           speed=round(1e4*float(pose[n, 2]-self.prev_z[n]), 1) if self.prev_z is not None else 0.)
                if len(below):
                    top = below[np.argmax(row['object_bounds'][below, 1, 2])]
                    rec.update(offset=round(1e3*float(np.linalg.norm(pose[n, :2]-pose[top, :2])), 2),
                               yaw=round(yaw_deg(pose[n, 3:], pose[top, 3:]), 2))
                self.placements.append(rec)
                self.last = n
                if touched[n]:
                    self.release = (len(self.placements)-1, n)
            self.peak, self.members = count, members
        elif count < self.peak and (not self.drops or self.drops[-1]['had'] != self.peak):
            on_last = bool(self.last is not None and touched[self.last])
            others = self.members.copy()
            if self.last is not None:
                others[self.last] = False
            self.drops.append(dict(step=step, had=self.peak, left=count,
                                   after=step-self.placements[-1]['step'] if self.placements else None,
                                   hand_on_last=on_last, hand_on_other=bool((touched & others).any()),
                                   hand_free=bool(not touched.any()),
                                   top_tilt=round(tilt_deg(pose[self.last, 3:]), 1) if self.last is not None else None))
        self.prev_z = pose[:, 2].copy()
