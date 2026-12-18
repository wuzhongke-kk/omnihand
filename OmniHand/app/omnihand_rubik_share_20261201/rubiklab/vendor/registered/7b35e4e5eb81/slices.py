"""Measure relative layer angles from physical cubelet positions in recorded outer turns."""
import mujoco
import numpy as np

from .cube import CubeState, FACES, NORMALS, SCRAMBLE, logical_cubies


class SliceMotion:
    def __init__(self, model, poses, events):
        self.model = model
        self.poses = poses
        self.data = mujoco.MjData(self.model)
        self.cube = CubeState(self.model)
        self.dt = self.model.opt.timestep
        self.bodies = np.array([body for body, _ in self.cube.items])
        self.coords = np.array([xyz for _, xyz in self.cube.items])
        self.edges = np.count_nonzero(self.coords, axis=1) == 2
        self.centers = np.count_nonzero(self.coords, axis=1) == 1
        self.turns = []
        history = SCRAMBLE
        last = 0.
        for event in events:
            if "expected" not in event:
                continue
            if event["kind"].startswith("layer "):
                token = event["kind"].split()[1]
                self.turns.append((round(last / self.dt), round(event["t"] / self.dt), token, history))
                history += " " + token
            last = event["t"]

    def trace(self, turn):
        first, last, token, history = self.turns[turn]
        axis = NORMALS[FACES.index(token[0])]
        rotations = {tuple(piece["c"]): piece["R"] for piece in logical_cubies(history)}
        grid = np.array([rotations[tuple(c)] @ c for c in self.coords])
        depth = grid @ axis
        # Centers lie on their own axles. The four movable edges reveal middle-slice drift.
        middle = (depth == 0) & self.edges
        moving = (depth == 1) & ~self.centers
        far = (depth == -1) & ~self.centers
        if (middle.sum(), moving.sum(), far.sum()) != (4, 8, 8):
            raise ValueError("could not identify the three slices")
        bodies = self.bodies[middle | moving | far]
        positions = np.empty((last - first + 1, len(bodies), 3))
        if not 0 <= first < last < len(self.poses):
            raise ValueError("outer-turn timestamps lie outside the recorded poses")
        for j, pose in enumerate(self.poses[first:last + 1]):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            core = self.cube.root
            positions[j] = (self.data.xpos[bodies] - self.data.xpos[core]) @ self.data.xmat[core].reshape(3, 3)
        positions -= (positions @ axis)[..., None] * axis
        start = positions[0]
        angles = np.degrees(np.unwrap(np.arctan2(np.cross(start, positions) @ axis,
                                                 (start * positions).sum(axis=2)), axis=0))
        selected = middle | moving | far
        far_angle = np.median(angles[:, far[selected]], axis=1)
        middle_angles = angles[:, middle[selected]] - far_angle[:, None]
        return dict(token=token, first=first, last=last, axis=axis, far=far_angle,
                    middle=np.median(middle_angles, axis=1), edges=middle_angles,
                    moving=np.median(angles[:, moving[selected]], axis=1) - far_angle)

    def summary(self):
        rows = []
        for index in range(len(self.turns)):
            tr = self.trace(index)
            mid = abs(tr["middle"])
            rows.append(dict(quarter=index + 1, face=tr["token"], start_s=round(tr["first"] * self.dt, 3),
                             end_s=round(tr["last"] * self.dt, 3),
                             peak_middle_relative_to_far_deg=float(mid.max()),
                             worst_individual_middle_edge_relative_to_far_deg=float(np.max(abs(tr["edges"]))),
                             peak_time_s=round((tr["first"] + int(mid.argmax())) * self.dt, 3),
                             seconds_middle_above_3_deg=float(np.count_nonzero(mid[:-1] > 3.) * self.dt),
                             moving_layer_end_deg=float(tr["moving"][-1])))
        return dict(sample_period_s=self.dt, turns=rows,
                    peak_middle_relative_to_far_deg=max((r["peak_middle_relative_to_far_deg"] for r in rows), default=None),
                    worst_individual_middle_edge_relative_to_far_deg=max(
                        (r["worst_individual_middle_edge_relative_to_far_deg"] for r in rows), default=None))
