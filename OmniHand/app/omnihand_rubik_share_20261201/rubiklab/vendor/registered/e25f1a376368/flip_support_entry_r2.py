"""Borrow the successful R support grasp using a fixed cubical symmetry."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def prepare_left(run, settings, retime, parameters, abort):
    mission = run.mission
    ref = mujoco.MjData(run.m)
    with np.load(settings['trace'],allow_pickle=False) as trace:
        idx = np.argmin(abs(trace['steps'] - settings['step']))
        ref.qpos[:] = trace['qpos'][idx]
    mujoco.mj_kinematics(run.m,ref)
    root = run.cube.root
    l_wrist = run.m.body('l_wrist').id
    rotation = ref.xmat[root].reshape(3,3)
    relative_xyz = rotation.T @ (ref.xpos[l_wrist] - ref.xpos[root])
    relative_rot = rotation.T @ ref.xmat[l_wrist].reshape(3,3)
    # Move toward the middle layer from the left-side (-x) contact sector.
    relative_xyz += np.array([settings['inward_offset_mm']*.001,0.,0.])
    _, live_rot = mission.cube_pose()
    symmetry = min(
        (Rotation.from_euler('x', k*90, degrees=True).as_matrix() for k in range(4)),
        key=lambda candidate: Rotation.from_matrix(rotation.T @ live_rot @ candidate).magnitude(),
    )
    original_goal, old_hand = mission.grasp_goal, mission.closed_hand['l']
    expected = mission.expected()

    def goal(side, face, spin):
        if side != 'l':
            return original_goal(side, face, spin)
        pos, rot = mission.cube_pose()
        return pos + rot @ symmetry @ relative_xyz, rot @ symmetry @ relative_rot

    start = round(run.d.time*1000)
    try:
        with retime(mission, parameters):
            mission.release('l')
            right_stable = 0
            for _ in range(600):
                mission.advance(1)
                pads, _ = run.contacts()
                left_contact = any(
                    run.cube_geom[b] and run.m.body(int(run.m.geom_bodyid[a])).name.startswith(('L_', 'left_'))
                    for contact in run.d.contact
                    for a,b in (contact.geom, contact.geom[::-1])
                )
                if run.cube.decode(run.d)[0] != expected:
                    raise abort('grid changed during left-hand handoff')
                right_stable = right_stable+1 if not left_contact and min(pads[2:]) >= .5 and run.speed_ratio <= .05 else 0
                if right_stable == 100:
                    break
            else:
                raise abort('right-only 100 ms support did not hold')
            mission.grasp_goal = goal
            mission.closed_hand['l'] = ref.qpos[run.c.handq['l']].copy()
            mission.approach('l',mission.right_face,(0.,))
        run.stable(expected,'dual')
        pos, rot = goal('l', mission.right_face, 0.)
        live_pos, live_rot = mission.wrist('l')
        error_mm = float(np.linalg.norm(live_pos-pos)*1000)
        error_deg = float(np.degrees(Rotation.from_matrix(rot.T@live_rot).magnitude()))
        evidence = dict(time_ms=round(run.d.time*1000)-start,position_error_mm=error_mm,
                        orientation_error_deg=error_deg,symmetry=symmetry.tolist())
        run.events.append(dict(kind='left support alignment', **evidence))
        if error_mm > 5 or error_deg > 5:
            raise abort(f'left support reference missed: {error_mm:.2f} mm / {error_deg:.2f} deg')
        return evidence
    finally:
        mission.grasp_goal = original_goal
        mission.closed_hand['l'] = old_hand
