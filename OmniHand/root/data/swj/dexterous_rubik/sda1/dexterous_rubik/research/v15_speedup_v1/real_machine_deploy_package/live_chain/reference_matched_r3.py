"""Replay verified grasp transfer on live integration before residual control."""
import numpy as np
from scipy.spatial.transform import Rotation

def setup(env, config, stop, fast01):
    mission,run=env.mission,env.run
    ns={'ns':env.native_namespace,'stopped':stop,'write':lambda *args:None}
    def unit(v):
        return v / max(np.linalg.norm(v), 1e-9)
    def release_right():
        mission.weight.update(l=.92, r=0.)
        mission.strength.update(l=4., r=0.)
        mission.hold(.30)
        pads = [env.m.site('r_' + finger + '_grip').id for finger in ('thumb', 'index')]
        points = env.d.site_xpos[pads].copy()
        axis = unit(points[0] - points[1])
        for gap in (.020, .014, .010, .007):
            goals = points + np.array([1., -1.])[:, None] * axis * (gap / 2.)
            q, e = env.c.fit_points('r', goals, env.d.qpos.copy(), arm=False, max_nfev=150)
            if e < .002:
                break
        else:
            raise ns['ns']['PlanningFailure']('right finger opening lacks a native fit')
        mission.closed['r'] = False
        mission.finger_move('r', q[env.c.handq['r']], 1.2)
        mission.expect('state preserved during right opening')
    def right_support_stable():
        consecutive = 0
        for _ in range(600):
            mission.advance(1)
            forces, _ = run.contacts()
            left_in_contact = False
            for con in env.d.contact:
                a, b = con.geom
                if run.cube_geom[a] != run.cube_geom[b]:
                    hand_geom = b if run.cube_geom[a] else a
                    if run.robot_geom[hand_geom] and not run.is_right[hand_geom]:
                        left_in_contact = True
                        break
            good = min(forces[2:]) >= .5 and not left_in_contact and run.speed_ratio <= .05
            if run.cube.decode(env.d)[0] != env.expected:
                raise ns['ns']['ExperimentStop']('grid changed during right-only support')
            consecutive = consecutive + 1 if good else 0
            if consecutive == 100:
                return
        raise ns['ns']['ExperimentStop']('right-only stability not achieved before left regrasp')
    def retreat(direction, distance_mm, roll_deg=0.):
        p, r = mission.wrist('r')
        c, _ = mission.cube_pose()
        away = unit(p - c)
        basis = dict(radial=away, up=unit(away + [0., 0., .65]),
                     side_out=unit(away + [0., -.65, 0.]),
                     side_in=unit(away + [0., .65, 0.]))
        disp = distance_mm / 1000. * basis[direction]
        rotation = Rotation.from_rotvec(r[:,2] * np.deg2rad(roll_deg))
        path = mission.plan(lambda t: {'r': (p + t * disp, (rotation**t).as_matrix()@r)}, ['r'],
                            free=True, escape=True, samples=41)
        mission.execute(path, ['r'], seconds=2., free=True)
        run.stable(env.expected, 'left')
        return path
    def carry_plan(search, local_bend_mm, offset_axis, late=False, via=()):
        p0, r0 = mission.cube_pose()
        initial = Rotation.from_matrix(r0)
        wrist, wrist_rot = mission.wrist('l')
        held = initial.inv().apply(wrist - p0)
        held_rot = initial.inv() * Rotation.from_matrix(wrist_rot)
        arc = (env.carry_rot * initial.inv()).as_rotvec()
        axis = np.eye(3)[offset_axis] if offset_axis < 3 else unit(np.array([1.,0.,1.]))
        bend = initial.apply(axis) * (local_bend_mm / 1000.)

        def cube(t):
            envelope = (t**3 * (1.-t) / (.75**3 * .25)) if late else 4.*t*(1.-t)
            correction = np.zeros(3)
            for axis, mm, at, width in via:
                envelope_at = t*(1.-t)/(at*(1.-at)) * np.exp(-((t-at)/width)**2)
                correction += envelope_at * initial.apply(np.eye(3)[axis]) * mm / 1000.
            return p0 + (env.carry_center - p0)*t + envelope*bend + correction, Rotation.from_rotvec(arc*t)*initial

        def object_goal(t):
            p, rot = cube(t)
            return p, rot.as_matrix()

        def wrists(t):
            p, rot = cube(t)
            return {'l': (p + rot.apply(held), (rot * held_rot).as_matrix())}

        original_ik = env.c.arm_ik
        ik_trace = []

        def seeded(side, p, rot, seed, attempts=1):
            q, e, ea = original_ik(side, p, rot, seed, attempts=attempts)
            if search and (e > .0025 or ea > .025 or np.max(np.abs(q - seed)) > .25):
                options = [(q, e, ea)]
                for direction in (-1., 1.):
                    for j in (0, 2, 4, 5, 6):
                        if ns['stopped']():
                            raise ns['ns']['ExperimentStop']('stop_requested')
                        local = seed.copy()
                        local[j] += direction * .12
                        options.append(original_ik(side, p, rot, local))
                continuous = [x for x in options if np.max(np.abs(x[0] - seed)) <= .25]
                if continuous:
                    q, e, ea = min(continuous, key=lambda x: (x[1] > .0025 or x[2] > .025,
                                                                max(x[1] / .0025, x[2] / .025)))
            low, high = env.c.qbounds(env.c.armq[side])
            ik_trace.append(dict(position_mm=e * 1000., angle_rad=ea,
                                 max_delta_rad=float(np.max(np.abs(q - seed))),
                                 joint_margin_rad=float(np.min(np.minimum(q - low, high - q)))))
            return q, e, ea

        env.c.arm_ik = seeded
        try:
            return mission.plan(wrists, ['l'], object_goal=object_goal, samples=81 if search else 41)
        finally:
            env.c.arm_ik = original_ik
            ns['write']('latest_ik.json', dict(samples=81 if search else 41, rows=ik_trace))
    def prefix():
        with fast01(mission,config['fast01_parameters']):
            mission.release('l')
            right_support_stable()
            spins = tuple(config.get('flip_prefix_left_spins', {}).get(
                env.case['face'], (-90.,)))
            mission.approach('l', env.case['face'], spins)
            run.stable(env.expected,'dual')
            release_right()
            parking=config.get('flip_prefix_parking',{}).get(env.case['face'],('radial',55.))
            retreat(*parking)
        pos,rot=mission.cube_pose()
        wrist,_=mission.wrist('r')
        drift=np.linalg.norm(pos-env.center)
        angle=Rotation.from_matrix(rot@env.rotation.T).magnitude()
        if drift>.003 or angle>np.deg2rad(3.) or (wrist-env.right_start)@env.outward<.020:
            raise env.native_namespace['ExperimentStop']('reference terminal bridge pose outside bound')

    def choose_carry():
        if not getattr(env, 'robust_carry', False):
            return carry_plan(True,0.,0)
        p0, r0 = mission.cube_pose()
        wrist, wrist_rot = mission.wrist('l')
        target_rot = env.carry_rot.as_matrix()
        p = env.carry_center + target_rot @ (r0.T @ (wrist - p0))
        r = target_rot @ r0.T @ wrist_rot
        initial = env.d.qpos[env.c.armq['l']].copy()
        candidates = []
        for j, delta in ((0,0.),(0,.35),(0,-.35),(2,.45),(2,-.45),(4,.35),(4,-.35),(6,.4),(6,-.4)):
            if stop(): raise env.native_namespace['ExperimentStop']('stop_requested')
            seed = initial.copy()
            seed[j] += delta
            q, e, ea = env.c.arm_ik('l',p,r,seed,attempts=4)
            if e <= .001 and ea <= .01 and not any(np.max(np.abs(q-x))<.03 for x in candidates):
                candidates.append(q)
        errors = []
        for q in sorted(candidates,key=lambda q: np.linalg.norm(q-initial)):
            if stop(): raise env.native_namespace['ExperimentStop']('stop_requested')
            try:
                path, _ = mission.joint_path('l', q, carried=True, max_nodes=600)
                env.run.events.append(dict(kind='joint space carry selected',nodes=len(path)))
                return path
            except env.native_namespace['PlanningFailure'] as exc:
                errors.append(str(exc))
        raise env.native_namespace['PlanningFailure'](
            f'joint-space carry: {len(candidates)} acceptable endpoint IK candidates; '+ ' | '.join(dict.fromkeys(errors)))
    return prefix, choose_carry
