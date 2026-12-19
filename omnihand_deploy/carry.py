"""Continuous, contact-only 01 carries for the packaged four-port rule replay."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .assets.sim2real.policies.retime import install
from .task_fsm import GateConfig, entry_contact


# Replay parameters for a tilted station. A nominal quarter carry travels
# about 84 degrees in signed_ports.original.json. These are planning choices,
# independent of the trained signed_goal for a specific source/target pair.
QUARTER_TRAVEL = .935
SUPPORT_OFFSET = np.array([.025, .015, 0.])
ELBOW_BEND = np.array([.030, .025, 0.])


def check_release(run, start, wrist):
    center, rotation = start
    axis = wrist - center
    axis /= max(np.linalg.norm(axis), 1.e-9)
    pos, rot = run.mission.cube_pose()
    retreat = float((run.mission.wrist("r")[0] - wrist) @ axis * 1000.)
    pads, contact = run.contacts()
    cfg = GateConfig()
    result = entry_contact(flip=True, pads=pads, contact_valid=True, right_contact=contact,
                           retreat_mm=retreat, wrist_error_rad=np.nan, cfg=cfg)
    mm = float(np.linalg.norm(pos - center) * 1000.)
    deg = float(np.degrees(Rotation.from_matrix(rot @ rotation.T).magnitude()))
    if not result.passed or not (mm <= cfg.max_cube_position_error_mm
                                and deg <= cfg.max_cube_rotation_error_deg):
        raise RuntimeError(f"flip release failed: {result.reason}, {mm:.3f} mm, {deg:.3f} deg")
    run.events.append(dict(step=run.steps, kind="verified release", retreat_mm=retreat,
                           position_mm=mm, rotation_deg=deg))


@contextmanager
def fast_01(mission):
    """Scope the solver_v2 01 time law to this maneuver, as in fast_tail.py."""
    original = mission.execute, mission.finger_move, mission.hold
    parameters = Path(__file__).parent / "assets/fast01_parameters.json"
    install(mission, json.loads(parameters.read_text(encoding="utf-8")))
    try:
        yield
    finally:
        mission.execute, mission.finger_move, mission.hold = original


def carry_path(mission, goal, desired, bend, samples=81):
    """Keep the support wrist fixed in the cube frame throughout the planned arc."""
    center, start = mission.cube_pose()
    wrist, wrist_rot = mission.wrist("l")
    arc = Rotation.from_matrix(desired @ start.T).as_rotvec()

    def pose(t):
        pos = center + (goal - center) * t + 4 * t * (1 - t) * bend
        return pos, Rotation.from_rotvec(arc * t).as_matrix()

    def goals(t):
        pos, rot = pose(t)
        return {"l": (pos + rot @ (wrist - center), rot @ wrist_rot)}

    def object_goal(t):
        pos, rot = pose(t)
        return pos, rot @ start

    return mission.plan(goals, ["l"], object_goal=object_goal, samples=samples)


def check_target(mission, goal, desired):
    pos, actual = mission.cube_pose()
    mm = float(np.linalg.norm(pos - goal) * 1000)
    deg = float(np.degrees(Rotation.from_matrix(desired @ actual.T).magnitude()))
    if not (mm <= 3 and deg <= 3):
        raise RuntimeError(f"relative flip target missed after regrasp: {mm:.3f} mm, {deg:.3f} deg")
    return mm, deg


def flip(run, dest, planning_failure):
    from a3_rubik.mission import face_frames

    m = run.mission
    if m.closed["r"] or not m.closed["l"]:
        raise planning_failure("flip requires left support with right hand released")
    expected = m.expected()
    center, start = m.cube_pose()
    m.stage(f"plan supported carry to {dest}")
    # The native workspace shortcut assumes a level station. Here the operator
    # frame is tilted, so construct the actual target and check the entire arc.
    # Use the registered station for the first transfer. After each regrasp
    # refresh it from the measured working face to accommodate small slips.
    prior_flip = any(port["interface"] == "01_exit" for port in run.ports)
    station = m.frame(m.top) if prior_flip else m.station
    frames = sorted(face_frames(dest), key=lambda c:
                    Rotation.from_matrix(station @ c.T @ start.T).magnitude())
    for frame in frames:
        desired = station @ frame.T
        arc = Rotation.from_matrix(desired @ start.T).as_rotvec()
        if np.linalg.norm(arc) < np.deg2rad(100):
            desired = Rotation.from_rotvec(arc * QUARTER_TRAVEL).as_matrix() @ start
        try:
            goal, path = plan_carry(run, center, desired, planning_failure)
            break
        except planning_failure:
            continue
    else:
        raise planning_failure(f"no collision-free supported carry to {dest}")
    with fast_01(m):
        m.strength["l"] = 4.0
        m.weight.update(l=.92, r=0.)
        m.execute(path, ["l"], seconds=5.)
        run.stable(expected, "left")
        m.station = m.frame(dest)
        m.top = m.right_face = dest
        m.right_spin = m.approach("r", dest, (180., 90., 0., 270.))
        m.regrip_left(dest)
        run.stable(expected)
        mm, deg = check_target(m, goal, desired)
        run.events.append(dict(step=run.steps, kind="verified flip", face=dest,
                               position_mm=mm, rotation_deg=deg))
        run.port("01_exit", dest, expected)


def prepare_turn(run, token):
    # A temporary opposed grasp may be outside the operator's stroke sector.
    with fast_01(run.mission):
        run.mission.right_ready(token[0], not token.endswith("'"))


def plan_carry(run, center, desired, planning_failure):
    m = run.mission
    options = [(np.zeros(3), np.zeros(3))]
    # Reserve room for the bulge of the path inside Baseline's 120 mm lateral limit.
    peak_y = center[1] - run.shoulder[1] + ELBOW_BEND[1] + SUPPORT_OFFSET[1] / 2
    if peak_y < .110:
        options.insert(0, (SUPPORT_OFFSET, ELBOW_BEND))
    # Alternative elbow clearance when the preceding policy changes the
    # grasp. Stay inside the native shoulder-relative workspace throughout.
    if getattr(run, "live_transfer", False):
        options.extend([
            (np.array([.020, .015, -.020]), np.zeros(3)),
            (np.zeros(3), np.array([.030, .022, 0.])),
            (np.array([.010, .010, -.015]), np.array([.015, .012, 0.])),
        ])
    for offset, bend in options:
        t = np.linspace(0., 1., 81)[:, None]
        xyz = center - run.shoulder + t * offset + 4 * t * (1 - t) * bend
        if np.any(xyz < [.183, -.117, -.202]) or np.any(xyz > [.457, .117, -.048]):
            continue
        goal = center + offset
        try:
            path = carry_path(m, goal, desired, np.array(bend))
            return goal, path
        except planning_failure as exc:
            run.events.append(dict(step=run.steps, kind="carry rejected", reason=str(exc)))
    raise planning_failure("no collision-free supported carry")
