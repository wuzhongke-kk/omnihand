def run_turn():
    mission.station = mission.frame(face)
    token = face
    center, _ = mission.cube_pose()
    axis = mission.frame(face)[:, 2]
    p0, r0 = mission.wrist('r')
    angle = -np.pi/2

    def goals(t):
        rotation = Rotation.from_rotvec(axis*angle*t).as_matrix()
        return {'r': (center+rotation@(p0-center), rotation@r0)}

    original_ik = run.c.arm_ik
    lo, hi = run.c.qbounds(run.c.armq['r'])
    names = [run.m.joint(int(joint)).name for joint in run.c.armj['r']]

    def screen(label, samples, tolerance, retries):
        nodes = []

        def observe_ik(side, position, rotation, seed):
            result = original_ik(side, position, rotation, seed)
            alternatives = [result]
            if retries and (result[1]>.0005 or result[2]>tolerance):
                alternatives.append(original_ik(side, position, rotation, seed, attempts=8))
            def usable(r):
                return r[1]<=.0005 and r[2]<=tolerance and (not nodes or np.max(np.abs(r[0]-seed))<=.25)
            result = min(alternatives, key=lambda r:(not usable(r), 50*r[1]+2*r[2]))
            q, ep, er = result
            margins = np.minimum(q-lo, hi-q)
            low = int(np.argmin(margins))
            nodes.append(dict(position_m=ep, orientation_rad=er, minimum_joint_margin_rad=float(margins[low]),
                              limiting_joint=names[low], retry_used=len(alternatives)>1))
            return result

        run.c.arm_ik = observe_ik
        path = None
        reason = None
        try:
            path = mission.plan(goals, ['r'], layer=(face, angle), samples=samples, tolerance=(.0005,tolerance))
        except ns['PlanningFailure'] as exc:
            reason = str(exc)
        finally:
            run.c.arm_ik = original_ik
        if not nodes:
            raise RuntimeError('No arc nodes were evaluated')
        out = dict(label=label,samples=samples,orientation_tolerance_rad=tolerance,
                   position_tolerance_m=.0005,passed=path is not None,reason=reason,
                   last_tested_fraction=(len(nodes)-1)/(samples-1),nodes=nodes)
        run.stages.append({k:v for k,v in out.items() if k!='nodes'})
        (run.out/f'{label}.json').write_text(json.dumps(out,indent=2)+'\n')
        run.publish('running')
        return path

    # Reproduce the original first failure, then change sampling and IK seeding
    # under the same tolerances before testing the looser orientation-only gate.
    native = screen('original',49,.005,False)
    if native is not None:
        selected = native
        label = 'original'
    else:
        selected = screen('dense_strict',97,.005,True)
        label = 'dense_strict'
        if selected is None:
            selected = screen('dense_relaxed',97,.010,True)
            label = 'dense_relaxed'
    if selected is None:
        raise ns['ExperimentStop']('No complete verified arc at either orientation tolerance')
    np.savez_compressed(run.out/'selected_path.npz',q=selected)
    mission.stroke_path = lambda *_args, **_kw: selected
    run.stages.append(dict(selected_plan=label,joint_samples=len(selected)))
    run.turn(token,ns['stickers'](mission.history+' '+token))
