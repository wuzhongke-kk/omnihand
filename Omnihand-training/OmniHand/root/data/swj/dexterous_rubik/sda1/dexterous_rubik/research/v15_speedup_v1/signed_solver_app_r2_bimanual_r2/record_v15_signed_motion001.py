"""Run the signed skill chain in a single continuously integrated MuJoCo state."""
import json
from pathlib import Path
import sys
import types
from contextlib import nullcontext

import mujoco
import numpy as np
from stable_baselines3 import PPO


registration = Path(sys.argv[1])
cfg = json.loads(registration.read_text())
root = Path(cfg['output'])
trainer = Path(cfg['train_source'])
sys.path[:0]=[cfg['live_library'],str(trainer.parent)]
from turn_regrasp import prepare_turn_entry
from flip_support_entry_r2 import prepare_left

def save(name,payload):
    path=root/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2)+'\n')
    tmp.replace(path)

def stopped():
    return (root/'stop_requested.json').exists()

def load(case_key):
    bimanual=case_key in cfg.get('bimanual_edges',{})
    bridge_dir=Path(cfg['bimanual_source']) if bimanual else trainer.parent
    bridge_path=bridge_dir/'bridge_core.py' if bimanual else trainer
    source=bridge_path.read_text().split('\nif audit_only:\n')[0]
    if bimanual:
        sys.path.insert(0,cfg['core_parent'])
        source=source[:source.index('\ndef evaluate(')]
        source+='\nregistration=cfg\nExperimentStop=ns["ExperimentStop"]\n'
        class_code=(bridge_dir/'train.py').read_text().split('class BimanualBridge',1)[1].split('\ntest=BimanualBridge',1)[0]
        start=class_code.index('        delegate=self.mission.ctx.advance')
        end=class_code.index('    def reset',start)
        class_code=class_code[:start]+class_code[end:]
        source+='\nclass BimanualBridge'+class_code+'\ntest=BimanualBridge(out/"eval_native")\n'
    if cfg.get('native_speed_only'):
        source+='\nfrom contextlib import nullcontext\nfixed_fast_01=lambda *args, **kwargs: nullcontext()\n'
    def change(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b)
    change("""        ns['refresh'](self.m,self.d,raw['integration'])
        self.c.command[:]=raw['command']
        self.run.target[:]=self.d.qpos
        self.run.target[self.c.actq]=self.c.command
        self.base_target=self.run.target.copy()
        mujoco.mj_forward(self.m,self.d)""",
"""        assert (options or {}).get('live')
        self.base_target=self.run.target.copy()""")
    change("        self.mission.history=self.meta['chest_history']","        self.start_history=self.mission.history")
    change("""        self.mission.closed={'r':True,'l':True}
        self.mission.strength={'r':2.,'l':2.}
        self.mission.weight={'r':.46,'l':.46}""","        # Keep live support and control from the upstream skill.")
    change("        self.mission.right_spin=float('nan')","        # Keep live approach orientation.")
    change("""        if self.run.cube.decode(self.d)[0]!=self.expected: raise RuntimeError('Source grid mismatch')""",
           """        if self.run.cube.decode(self.d,tolerance_deg=5.)[0]!=self.expected:
            raise RuntimeError('Live exit has wrong cubie arrangement or exceeds the 5-degree exit decoding limit')""")
    change("allowed.add(ns['stickers'](self.meta['chest_history']+' '+token))",
           "allowed.add(ns['stickers'](self.start_history+' '+token))")
    change("self.mission.approach('r',face,(180.,90.,0.,270.))",
           "self.mission.approach('r',face,getattr(self,'next_spin_candidates',(180.,90.,0.,270.)))")
    name='registered_live_'+case_key.replace('-','_')
    module=types.ModuleType(name)
    module.__file__=str(trainer)
    sys.modules[name]=module
    sys.argv[2:]=[case_key]
    exec(compile(source,str(bridge_path),'exec'),module.__dict__)
    return module

# Initialize cubie joints only, in scratch data before any live physics.
backend=json.loads(Path(cfg['baseline']).with_name('registration.json').read_text())
sys.path[:0]=[backend['backend']+'/src',cfg['live_library']]
from a3_rubik.cube import CubeState,FACES,NORMALS,facelets as logical_facelets,logical_cubies
from scipy.spatial.transform import Rotation
from autonomous_signed_solver_r3 import plan_registered_route,signed_edge
import warnings
scratch_model=mujoco.MjModel.from_binary_path(backend['model'])
scratch=mujoco.MjData(scratch_model)
scratch_cube=CubeState(scratch_model)
expected=logical_facelets(logical_cubies(cfg['scramble']))[0]
available=frozenset(cfg['cases'])
if expected==cfg['solved_facelets']:
    save('status.json',dict(state='already_solved',initial=expected,completed=0,solved=True,total_physics=0))
    raise SystemExit(0)

def registered_comparison_plan(initial, face, previous, edges, blocked_first=(), blocked_edges=()):
    from autonomous_signed_solver_r3 import order, skill, step
    state=(initial,order.index(face))
    commands=[]; turns=[]; faces=[]
    for token in cfg['comparison_turns']:
        target=order.index(token[0])
        distance=(target-state[1])%4
        if distance==2:
            raise ValueError('Comparison path requires an unregistered double flip')
        if distance: commands.append('01+' if distance==1 else '01-')
        commands.append('05-' if token.endswith("'") else '05+')
        state=(state[0],target)
    state=(initial,order.index(face))
    for command in commands:
        if not faces and command in blocked_first:
            raise ValueError('Comparison starting entrance mismatch')
        if previous and signed_edge(previous,command) not in edges:
            raise ValueError('Comparison edge is missing')
        if command.startswith('05'):
            turns.append(order[state[1]]+("'" if command.endswith('-') else ''))
        state=step(state,skill.index(command)); faces.append(order[state[1]])
        previous=command
    if state[0]!=cfg['solved_facelets'] or turns!=cfg['comparison_turns'] or len(commands)!=21:
        raise ValueError('Comparison path fails symbolic acceptance')
    return dict(skills=commands,planned_turns=turns,work_faces=faces,
                registered_shortest=len(commands),minimum_proven=None,planned_from=initial,
                starting_face=face,entry_mode='given_21_skill_route_verified_symbolically')

candidates=[]
archived=cfg['reference_runs'].get(cfg.get('reference'))
for reference in (cfg['first_entrances'] if archived is None else []):
    path=reference['path']
    with np.load(path,allow_pickle=False) as entry:
        entry_data={k:entry[k] for k in entry.files}
    entry_meta=json.loads(entry_data['metadata'].item())
    assert entry_meta['face']==reference['face'] and entry_meta['clockwise']==reference['clockwise']
    first_skill='05+' if reference['clockwise'] else '05-'
    blocked=tuple(cmd for cmd in ('01+','01-','05+','05-') if cmd!=first_skill)
    try:
        planner=registered_comparison_plan if cfg.get('comparison_turns') else plan_registered_route
        plan=planner(expected,reference['face'],None,available,blocked_first=blocked)
    except ValueError:
        continue
    score=(plan['registered_shortest'],sum(f not in ('F','U') for f in plan['work_faces']),
           reference['face']!='F',reference['clockwise'])
    candidates.append((score,plan,entry_data,entry_meta,path))
if archived is not None:
    from plan_four_turns import permutation
    with np.load(archived['entrance'],allow_pickle=False) as file:
        item={k:file[k] for k in file.files}
    meta=dict(face='R',right_face='R',right_spin=90.,top='R',clockwise=False,
              closed={'l':True,'r':True},strength={'l':2.,'r':2.},weight={'l':.46,'r':.46})
    mujoco.mj_setState(scratch_model,scratch,item['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_kinematics(scratch_model,scratch)
    from a3_rubik.mission import face_frames
    arm_frame=min((scratch.xmat[scratch_cube.root].reshape(3,3)@part for part in face_frames('R')),
                  key=lambda rotation: Rotation.from_matrix(rotation).magnitude())
    joints=[scratch_model.jnt_qposadr[j] for a in scratch_model.actuator_trnid[:,0] if (j:=int(a))>=0]
    assert len(joints)==len(item['command'])
    item['target']=scratch.qpos.copy()
    item['target'][joints]=item['command']
    from a3_rubik.control import Controller
    controller=Controller(scratch_model,scratch)
    for side in 'lr':
        item['close_'+side]=item['target'][controller.handq[side]].copy()
    item['station']=arm_frame
    for turn,clockwise in (("R'",False),("R",True)):
        if ''.join(expected[i] for i in permutation(turn))!=cfg['solved_facelets']:
            continue
        meta['clockwise']=clockwise
        plan=dict(skills=['05+' if clockwise else '05-'],planned_turns=[turn],work_faces=['R'],
            registered_shortest=1,planned_from=expected,starting_face='R',
            entry_mode='exact_archived_start',reference_run=archived['name'])
        candidates.append(((1,0,False,clockwise),plan,item,meta,archived['entrance']))
        break
    if not candidates:
        raise RuntimeError('No direct layer solution at the archived R port')
entry_rotation=None
if not candidates:
    # With a fresh start the symmetric cube can be placed in a different
    # orientation. Preserve the validated F port's hand and world contact
    # geometry, with the requested logical face in that operating position.
    moves=cfg['scramble'].split()
    if len(moves)==1 and moves[0][0] in 'RL' and not moves[0].endswith('2'):
        turn=moves[0]
        face=turn[0]
        clockwise=turn.endswith("'")
        reference=next(r for r in cfg['first_entrances'] if r['face']=='F' and r['clockwise']==clockwise)
        entry_path=reference['path']
        with np.load(entry_path,allow_pickle=False) as entry:
            snapshot={k:entry[k] for k in entry.files}
        metadata=json.loads(snapshot['metadata'].item())
        from_normal=NORMALS[FACES.index(face)]
        to_normal=NORMALS[FACES.index('F')]
        entry_rotation=Rotation.from_rotvec(np.cross(from_normal,to_normal)*np.pi/2)
        metadata['face']=metadata['right_face']=face
        top=NORMALS[FACES.index(metadata['top'])]
        metadata['top']=FACES[int(np.argmax(NORMALS@entry_rotation.inv().apply(top)))]
        plan=dict(skills=['05+' if clockwise else '05-'],
            planned_turns=[face if clockwise else face+"'"],work_faces=[face],
            registered_shortest=1,planned_from=expected,starting_face=face,
            entry_mode='cube_symmetry_at_initial_grasp')
    else:
        reason=('当前尚无包含 R/L 混合或半转的实测翻方路线。'
            if any(move[0] in 'RL' for move in moves) else '从当前支持的入口出发，15 个技能内未找到路线。')
        save('status.json',dict(state='no_plan',initial=expected,completed=0,solved=False,total_physics=0,
            failure=reason))
        raise SystemExit(0)
else:
    _,plan,snapshot,metadata,entry_path=min(candidates,key=lambda x:x[0])
mujoco.mj_setState(scratch_model,scratch,snapshot['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
scratch.time=0.
if entry_rotation is not None:
    i=scratch_model.joint('cube:cube:rot').qposadr[0]
    rotation=Rotation.from_quat(np.roll(scratch.qpos[i:i+4],-1))
    scratch.qpos[i:i+4]=np.roll((rotation*entry_rotation).as_quat(),1)
    dof=scratch_model.joint('cube:cube:rot').dofadr[0]
    scratch.qvel[dof:dof+3]=entry_rotation.inv().apply(scratch.qvel[dof:dof+3])
    scratch.qacc_warmstart[dof:dof+3]=0.
pose_before=scratch.qpos.copy()
cubie_joints=set()
for body,_ in scratch_cube.items:
    p=scratch_model.body_parentid[body]
    cubie_joints.update(range(scratch_model.body_jntadr[p],scratch_model.body_jntadr[p]+scratch_model.body_jntnum[p]))
with warnings.catch_warnings():
    warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
    scratch_cube.initialize(scratch,cfg['scramble'])
for j in cubie_joints:
    a=scratch_model.jnt_dofadr[j]
    length=3 if scratch_model.jnt_type[j]==mujoco.mjtJoint.mjJNT_BALL else 1
    scratch.qvel[a:a+length]=0.
    scratch.qacc_warmstart[a:a+length]=0.
mujoco.mj_kinematics(scratch_model,scratch)
initial_read,angle=scratch_cube.decode(scratch)
assert initial_read==expected,(initial_read,expected,angle)
for j in range(scratch_model.njnt):
    if j not in cubie_joints:
        a=scratch_model.jnt_qposadr[j]
        stop=scratch_model.jnt_qposadr[j+1] if j+1<scratch_model.njnt else scratch_model.nq
        assert np.array_equal(scratch.qpos[a:stop],pose_before[a:stop])
mujoco.mj_getState(scratch_model,scratch,snapshot['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
if archived is not None:
    with np.load(archived['trace'],allow_pickle=False) as original:
        exact=np.array_equal(scratch.qpos,original['qpos'][0])
    assert exact and initial_read==archived['facelets']
    plan['initial_qpos_matches_reference']=True
metadata['history']=cfg['scramble']
cfg['first_entrance']=entry_path
cfg['initial_work_face']=metadata['face']
cfg.update(plan)
cfg['edges']=[signed_edge(a,b) for a,b in zip(cfg['skills'],cfg['skills'][1:])]
save('solver_plan.json',dict(plan,edges=cfg['edges'],input_pose_angle_deg=angle,
     caller_supplied_sequence=bool(cfg.get('comparison_turns')),scramble=cfg['scramble'],first_entry=entry_path))
keys=list(dict.fromkeys(cfg['edges']))
if not keys:
    keys=[('05-05-pp' if metadata['clockwise'] else '05-05-mm')]
modules={key:load(key) for key in keys}
first=modules[keys[0]]
base=first.test
run,mission=base.run,base.mission
native=first.ns
from a3_rubik.cube import facelets,move_rotation
planned_turns=iter(cfg['planned_turns'])

# Ensure a single stop sentinel and global step cap apply even inside native plans.
previous_advance=mission.ctx.advance
def guarded_advance(ticks):
    if stopped():raise native['ExperimentStop']('stop_requested')
    if round(base.d.time/.001)+ticks>cfg['budget']['physics_cap']:
        raise native['ExperimentStop']('global_physics_budget')
    previous_advance(ticks)
mission.ctx.advance=guarded_advance

native['refresh'](base.m,base.d,snapshot['integration'])
base.c.command[:]=snapshot['command']
run.target[:]=snapshot['target']
base.d.time=0.
mujoco.mj_forward(base.m,base.d)
for name in ('history','closed','strength','weight','right_face','right_spin','top'):
    setattr(mission,name,metadata[name])
mission.closed_hand={'l':snapshot['close_l'].copy(),'r':snapshot['close_r'].copy()}
mission.station=snapshot['station'].copy()
run.steps=0
run.qtrace=[base.d.qpos.copy()]
run.trace_steps=[0]
run.peak_speed=run.peak_penetration=0.
run.active_stage='first_skill'
run.first_command_start=0
run.active_native=None
run.frozen_root=np.r_[base.d.xpos[run.cube.root],base.d.xquat[run.cube.root]]
if not np.array_equal(base.d.qpos,scratch.qpos):
    raise RuntimeError('loaded execution configuration differs from skill entry')
initial=run.cube.decode(base.d)[0]
assert initial==cfg['planned_from']==native['stickers'](mission.history)

def relative_expected(action):
    if run.cube.decode(base.d,tolerance_deg=cfg['exit_alignment_deg'])[0] is None:
        raise native['ExperimentStop']('upstream exit cubie orientation unresolved')
    rot=base.d.xmat[run.cube.root].reshape(3,3)
    items=[dict(c=c,R=np.rint(rot.T@base.d.xmat[b].reshape(3,3))) for b,c in run.cube.items]
    if action:
        axis,change=move_rotation(action)
        for i in items:
            if axis@(i['R']@i['c'])>.5:i['R']=np.rint(change@i['R'])
    return facelets(items)[0]

def relaxed_turn_exit(label,history=None,seconds=1.5):
    if not label.startswith('layer '):
        return original_expect(label,history=history,seconds=seconds)
    # Reuse the original bounded contact-only settle fallback, while allowing
    # a recognizable cubie arrangement with residual angle to pass ownership.
    if isinstance(history,str) and history.startswith(mission.history+' '):
        expected=relative_expected_reference
    else:
        expected=native['stickers'](history or mission.history)
    deadline=base.d.time+seconds
    while True:
        state,error=run.cube.decode(base.d,tolerance_deg=cfg['exit_alignment_deg'])
        if state==expected:
            run.events.append(dict(t=float(base.d.time),kind='live layer exit',actual=state,
                                   expected=expected,angle_error_deg=error))
            return
        if base.d.time>=deadline:
            raise RuntimeError(f'{label}: relative exit check failed at {error:.3f} deg')
        mission.hold(.1)

def exit_record(expected):
    state,align=run.cube.decode(base.d,tolerance_deg=cfg['exit_alignment_deg'])
    strict=run.cube.decode(base.d)[0]
    return dict(expected=expected,actual=state,relative_pass=state==expected,angle_deg=align,
                strict_aligned=strict==expected,speed_ratio=run.speed_ratio,
                pads_n=run.contacts()[0].tolist(),peak_speed=run.peak_speed,
                peak_penetration_mm=run.peak_penetration*1000.,global_steps=round(base.d.time/.001))

original_expect=mission.expect
native_stable=run.stable
results=[]
replans=[]
rejected_edges=set()
recovered_edges=set()
global_trace=[]
failure=None

def capture_trace(start):
    end=round(base.d.time/.001)
    for tick,q in zip(run.trace_steps,run.qtrace):
        if start+tick<=end and (not global_trace or start+tick>global_trace[-1][0]):
            global_trace.append((start+tick,q.copy()))
    if not global_trace or end>global_trace[-1][0]:global_trace.append((end,base.d.qpos.copy()))

def publish(state):
    save('status.json',dict(state=state,initial=initial,entry_snapshot=cfg['first_entrance'],
        planned_skills=cfg['skills'],replans=replans,completed=sum(bool(x.get('passed')) for x in results),
        total_physics=round(base.d.time/.001),failure=failure,rows=results,
        final_facelets=run.cube.decode(base.d)[0],solved=run.cube.decode(base.d)[0]==cfg['solved_facelets']))

def apply_turn_entry(row, face, clockwise, expected, trigger):
    entry = prepare_turn_entry(
        run, face, clockwise, expected,
        retime=first.fixed_fast_01, parameters=cfg['entry_retime'], trigger=trigger,
    )
    row.update(native_entry_adapter_ms=entry.elapsed_ms,
               adapter_peak_speed=entry.peak_speed, adapter_peak_penetration_mm=entry.peak_penetration_mm,
               adapter_right_spin_deg=entry.wrist_spin_deg, regrasp_trigger=entry.trigger)


def native_recover(row, target, face, expected, reason):
    before=native['stickers'](mission.history)
    if stopped() or run.cube.decode(base.d)[0]!=before or row.get('unsafe'):
        raise native['ExperimentStop'](reason)
    if any(flag in reason for flag in ('native_joint_limit','robot_penetration','workspace','unintended_grid_change','budget')):
        raise native['ExperimentStop'](reason)
    row.update(original_speed_recovery=dict(trigger=reason,start=round(base.d.time/.001)))
    run.steps=0
    run.qtrace=[base.d.qpos.copy()]
    run.trace_steps=[0]
    mission.execute=native_execute
    mission.expect=original_expect
    run.active_stage='native_speed_recovery'
    try:
        if target.startswith('01'):
            from autonomous_signed_solver_r3 import order
            new_face=order[(order.index(face)+(1 if target.endswith('+') else -1))%4]
            pads,_=run.contacts()
            if min(pads[:2])<.5:
                if min(pads[2:])<.5:
                    raise native['ExperimentStop']('original recovery has no stable support hand')
                if mission.closed['l']: mission.release('l')
                mission.approach('l',face,(-90.,90.,0.,180.))
            run.stable(before,'left')
            if mission.closed['r']: mission.release('r')
            mission.orient(new_face)
            mission.right_spin=mission.approach('r',new_face,(180.,90.,0.,270.,275.,265.,185.,175.,95.,85.))
            mission.right_face=new_face
            mission.regrip_left(new_face)
        else:
            run.stable(before,'dual')
            for _ in range(3 if target.endswith('-') else 1):
                mission.right_ready(face,True)
                native_quarter(face,True)
        run.stable(expected,'dual')
        row.update(exit_record(expected))
        row['passed']=row['strict_aligned']
        if not row['passed']:
            raise native['ExperimentStop']('original-speed recovery did not preserve expected grid')
    except Exception as exc:
        row['original_speed_recovery']['failure']=str(exc)
        raise
    finally:
        record=row['original_speed_recovery']
        capture_trace(record['start'])
        record['steps']=round(base.d.time/.001)-record['start']
        mission.execute=execute_quarter_time

native_quarter=mission.quarter
native_execute=mission.execute
def execute_quarter_time(path, moving, seconds=3., **kwargs):
    if moving==['r'] and seconds==6. and not cfg.get('native_speed_only'):
        seconds=cfg['quarter_seconds']
    return native_execute(path,moving,seconds,**kwargs)
mission.execute=execute_quarter_time
def capture_quarter_entry(face, clockwise):
    first_signed=cfg.get('raw_signed_recording') and not mission.ctx.completed and face=='U' and not clockwise
    planned_path=snapshot['planned_path'] if first_signed else mission.stroke_path(face,clockwise)
    entry=dict(index=progress_index,face=face,clockwise=bool(clockwise),history=mission.history,
               closed=mission.closed.copy(),strength=mission.strength.copy(),weight=mission.weight.copy(),
               right_face=mission.right_face,right_spin=mission.right_spin,top=mission.top,
               relaxed_exit=(progress_index<len(cfg['skills'])),
               original_timestep=float(base.m.opt.timestep), t=float(base.d.time))
    snapshot=root/f"quarter_{progress_index:02d}_entry.npz"
    np.savez_compressed(snapshot,integration=native['integration_state'](base.m,base.d),
                        command=base.c.command.copy(),target=run.target.copy(),station=mission.station.copy(),
                        close_l=mission.closed_hand['l'].copy(),close_r=mission.closed_hand['r'].copy(),
                        planned_path=planned_path,metadata=json.dumps(entry, default=lambda value: value.item()))
    if not first_signed:
        return native_quarter(face,clockwise)
    original_path=mission.stroke_path
    mission.stroke_path=lambda *_args,**_kwargs:planned_path
    try:
        return native_quarter(face,clockwise)
    finally:
        mission.stroke_path=original_path
mission.quarter=capture_quarter_entry


first_clockwise=cfg['skills'][0].endswith('+')
first_face=cfg['initial_work_face']
first_token=first_face+('' if first_clockwise else "'")
row=dict(index=1,skill=cfg['skills'][0],operation=first_token,passed=False)
progress_index=1
try:
    if cfg.get('original_rule_only'):
        import a3_rubik.mission as mission_module
        # Use the original generic Mission.solve controller without its fixed-input wrapper.
        mission_module.SCRAMBLE=cfg['scramble']
        mission.top=metadata['face']
        original_orient=mission.orient
        support_retry_used=False
        def orient_with_original_speed_repair(face, **kwargs):
            global support_retry_used
            try:
                return original_orient(face, **kwargs)
            except native['PlanningFailure'] as exc:
                expected=native['stickers'](mission.history)
                if (support_retry_used or mission.top!='U' or face!='F' or
                    str(exc)!='no native joint-space carry for F' or stopped() or
                    run.cube.decode(base.d)[0]!=expected):
                    raise
                support_retry_used=True
                start=float(base.d.time)
                event=dict(kind='original speed support repair',t=start,trigger=str(exc),face=face)
                run.events.append(event)
                try:
                    run.stable(expected,'left')
                    mission.right_spin=mission.approach('r','U',(180.,90.,0.,270.))
                    run.stable(expected,'dual')
                    event['support']=prepare_left(run,cfg['u_support_reference'],
                        lambda *a, **k:nullcontext(),None,native['ExperimentStop'])
                    mission.release('r')
                    run.stable(expected,'left')
                    original_joint_path=mission.joint_path
                    def workspace_checked_path(side, goal, carried=False, **path_options):
                        path,center_goal=original_joint_path(side,goal,carried=carried,**path_options)
                        if carried:
                            points=[center_goal(u) for u in np.linspace(0.,1.,max(129,2*len(path)))]
                            if any(p is None for p in points):
                                raise native['PlanningFailure']('repair path has undefined held center')
                            xyz=np.asarray(points)-run.shoulder
                            margin=.004
                            lower=np.array([.18,-.12,-.205])+margin
                            upper=np.array([.46,.12,-.045])-margin
                            if np.any(xyz<lower) or np.any(xyz>upper):
                                run.events.append(dict(kind='repair path rejected by workspace preview',
                                    t=float(base.d.time),min_center=xyz.min(axis=0).tolist(),
                                    max_center=xyz.max(axis=0).tolist(),margin_mm=margin*1000))
                                raise native['PlanningFailure']('predicted held center leaves workspace margin')
                        return path,center_goal
                    mission.joint_path=workspace_checked_path
                    try:
                        try:
                            return original_orient(face, **kwargs)
                        except native['PlanningFailure'] as planning_error:
                            if str(planning_error)!='no native joint-space carry for F':
                                raise
                        from a3_rubik.mission import face_frames
                        center,rotation=mission.cube_pose()
                        wrist,wrist_rotation=mission.wrist('l')
                        rel_pos=rotation.T@(wrist-center)
                        rel_rot=rotation.T@wrist_rotation
                        lower=np.array([.184,-.116,-.201])
                        upper=np.array([.456,.116,-.049])
                        frames=sorted((mission.station@c.T for c in face_frames(face)),
                            key=lambda target:Rotation.from_matrix(target@rotation.T).magnitude())
                        rejected=[]
                        for target in frames:
                            arc=Rotation.from_matrix(target@rotation.T).as_rotvec()
                            for dx,dz,bend in ((0,0,20),(-15,-15,25),(12,-25,30),(-25,-25,35),(0,-35,30)):
                                if stopped():
                                    raise native['ExperimentStop']('stop_requested')
                                delta=np.array([dx,0,dz])*.001
                                sag=np.array([0,0,-bend])*.001
                                def object_goal(u):
                                    return (center+u*delta+4*u*(1-u)*sag,
                                            Rotation.from_rotvec(u*arc).as_matrix()@rotation)
                                def wrists(u):
                                    p,r=object_goal(u)
                                    return {'l':(p+r@rel_pos,r@rel_rot)}
                                pts=np.asarray([object_goal(u)[0] for u in np.linspace(0,1,129)])-run.shoulder
                                if np.any(pts<lower) or np.any(pts>upper):
                                    continue
                                try:
                                    path=mission.plan(wrists,['l'],object_goal=object_goal,samples=81)
                                except native['PlanningFailure'] as exc:
                                    rejected.append(dict(mm=[dx,dz,bend],reason=str(exc)))
                                    continue
                                event['curved_carry']=dict(mm=[dx,dz,bend],rejected=rejected)
                                mission.stage('original-speed workspace-safe curved carry U to F')
                                mission.execute(path,['l'],6.,center_goal=lambda u:object_goal(u)[0])
                                mission.expect('whole-cube carry',seconds=2.)
                                _,actual=mission.cube_pose()
                                mission.check_carry_orientation(face,target,
                                    Rotation.from_matrix(target@actual.T).magnitude())
                                run.stable(expected,'left')
                                mission.top=face
                                return
                        event['curved_carry_rejected']=rejected
                        raise native['PlanningFailure']('no native or curved original-speed carry for F')
                    finally:
                        mission.joint_path=original_joint_path
                finally:
                    event['elapsed_s']=float(base.d.time)-start
        def original_rate_final_carry(face, **kwargs):
            segment=len(mission.ctx.completed)+1
            if segment not in (10,11):
                return orient_with_original_speed_repair(face,**kwargs)
            from a3_rubik.mission import face_frames
            upper=np.array([.452,.112,-.053])
            lower=np.array([.188,-.112,-.197])
            raw_plan=mission.plan
            raw_joint_path=mission.joint_path
            rejects=[]
            def check_points(points, method):
                if any(p is None for p in points):
                    raise native['PlanningFailure']('undefined held center')
                xyz=np.asarray(points)-run.shoulder
                if np.any(xyz<lower) or np.any(xyz>upper):
                    rejects.append(dict(method=method,min_center=xyz.min(axis=0).tolist(),
                                        max_center=xyz.max(axis=0).tolist()))
                    raise native['PlanningFailure']('original-speed carry predicted outside live workspace buffer')
            def screened_plan(goals,moving,**options):
                object_goal=options.get('object_goal')
                if object_goal is not None:
                    check_points([object_goal(u)[0] for u in np.linspace(0.,1.,129)],'Cartesian')
                return raw_plan(goals,moving,**options)
            def screened_joint_path(side,goal,carried=False,**options):
                path,center_goal=raw_joint_path(side,goal,carried=carried,**options)
                if carried:
                    check_points([center_goal(u) for u in np.linspace(0.,1.,max(129,2*len(path)))],'joint-space')
                return path,center_goal
            event=dict(kind='late original-speed workspace screening',t=float(base.d.time),face=face,
                       segment=segment,rejected=rejects)
            run.events.append(event)
            mission.plan=screened_plan
            mission.joint_path=screened_joint_path
            try:
                try:
                    answer=orient_with_original_speed_repair(face,**kwargs)
                    event['used']='original native candidate'
                    return answer
                except native['PlanningFailure'] as exc:
                    event['initial_error']=str(exc)
                expected=native['stickers'](mission.history)
                if stopped() or mission.closed['r'] or not mission.closed['l'] or run.cube.decode(base.d)[0]!=expected:
                    raise native['ExperimentStop']('late original-speed carry lacks verified unchanged support')
                run.stable(expected,'left')
                center,rotation=mission.cube_pose()
                wrist,wrist_rot=mission.wrist('l')
                rel_pos=rotation.T@(wrist-center)
                rel_rot=rotation.T@wrist_rot
                frames=sorted((mission.station@c.T for c in face_frames(face)),
                              key=lambda target:Rotation.from_matrix(target@rotation.T).magnitude())
                candidates=((0,0,0,12),(0,0,-15,18),(15,0,-15,18),(-15,0,-15,18),
                            (0,10,-15,18),(0,-10,-15,18),(25,0,-25,25),(-25,0,-25,25),
                            (12,0,-35,30),(0,0,-35,30))
                for target in frames:
                    arc=Rotation.from_matrix(target@rotation.T).as_rotvec()
                    for dx,dy,dz,bend in candidates:
                        if stopped():
                            raise native['ExperimentStop']('stop_requested')
                        delta=np.array([dx,dy,dz])*.001
                        sag=np.array([0,0,-bend])*.001
                        def object_goal(u):
                            return center+u*delta+4*u*(1-u)*sag, Rotation.from_rotvec(u*arc).as_matrix()@rotation
                        def wrists(u):
                            point,attitude=object_goal(u)
                            return {'l':(point+attitude@rel_pos,attitude@rel_rot)}
                        try:
                            path=screened_plan(wrists,['l'],object_goal=object_goal,samples=81)
                        except native['PlanningFailure']:
                            continue
                        event.update(used='original-speed curved candidate',candidate_mm=[dx,dy,dz,bend])
                        mission.stage(f'original-speed workspace-safe curved carry {mission.top} to {face}')
                        mission.execute(path,['l'],6.,center_goal=lambda u:object_goal(u)[0])
                        mission.expect('whole-cube carry',seconds=2.)
                        _,actual=mission.cube_pose()
                        mission.check_carry_orientation(face,target,Rotation.from_matrix(target@actual.T).magnitude())
                        run.stable(expected,'left')
                        mission.top=face
                        return
                raise native['PlanningFailure'](f'no safe original-speed late carry for {face}')
            finally:
                mission.plan=raw_plan
                mission.joint_path=raw_joint_path

        class CompletedMoves(list):
            def append(self, token):
                super().append(token)
                expected=native['stickers'](mission.history)
                exact,angle=run.cube.decode(base.d)
                if exact!=expected:
                    raise native['ExperimentStop']('logical move checkpoint is not strictly aligned')
                step=round(base.d.time/.001)
                port=dict(move_index=len(self),token=token,step=step,angle_deg=angle,
                          facelets=exact,history=mission.history,top=mission.top,
                          closed=mission.closed,strength=mission.strength,weight=mission.weight,
                          right_face=mission.right_face,right_spin=mission.right_spin)
                np.savez_compressed(root/f'logical_{len(self):02d}_exit.npz',
                                    integration=native['integration_state'](base.m,base.d),
                                    command=base.c.command.copy(),target=run.target.copy(),
                                    station=mission.station.copy(),close_l=mission.closed_hand['l'].copy(),
                                    close_r=mission.closed_hand['r'].copy(),
                                    metadata=json.dumps(port,default=lambda value:value.item()))
                save('logical_progress.json',dict(completed=list(self),step=step,last_angle_deg=angle))
        mission.orient=original_rate_final_carry
        native["cfg"]["budget"]["physics_cap"]=cfg["budget"]["physics_cap"]
        mission.ctx.completed=CompletedMoves()
        import inspect,textwrap
        # Original support and move rules, with the native signed-quarter API.
        method=textwrap.dedent(inspect.getsource(mission_module.SolveMission.solve))
        legacy="""    # Reuse the verified 180 -> 90 degree wrist sector. Three forward
    # quarter turns implement an inverse move without requiring the
    # wrist to rotate through the unavailable opposite sector.
    quarters=2 if token.endswith('2') else 3 if token.endswith("'") else 1
    clockwise=True"""
        legacy='\n'.join('    '+line for line in legacy.splitlines())
        assert method.count(legacy)==1
        method=method.replace(legacy,"        quarters=2 if token.endswith('2') else 1\n        clockwise=not token.endswith(chr(39))")
        namespace=dict(vars(mission_module))
        exec(compile(method,'signed_original_solve','exec'),namespace)

        recording=root/'physical_recording'
        recording.mkdir()
        chunk_size=4096
        qpos=np.empty((chunk_size+1,base.m.nq),dtype=np.float64)
        qvel=np.empty((chunk_size+1,base.m.nv),dtype=np.float64)
        ctrl=np.empty((chunk_size,base.m.nu),dtype=np.float64)
        qpos[0]=base.d.qpos
        qvel[0]=base.d.qvel
        recorded_steps=0
        chunk_first=0
        chunk_count=0
        controller_step=base.c.step
        def flush():
            nonlocal_placeholder=0
            n=recorded_steps-chunk_first
            if n:
                f=recording/f'{chunk_count:05d}.npz'
                np.savez_compressed(f,first_step=chunk_first,qpos=qpos[:n+1],qvel=qvel[:n+1],ctrl=ctrl[:n])
        def record_step(target):
            global recorded_steps,chunk_first,chunk_count
            controller_step(target)
            offset=recorded_steps-chunk_first
            ctrl[offset]=base.d.ctrl
            qpos[offset+1]=base.d.qpos
            qvel[offset+1]=base.d.qvel
            recorded_steps+=1
            if recorded_steps-chunk_first==chunk_size:
                flush()
                qpos[0]=qpos[chunk_size]
                qvel[0]=qvel[chunk_size]
                chunk_first=recorded_steps
                chunk_count+=1
        # Start from identical live integration and retain each applied actuator value.
        np.savez_compressed(recording/'shared_initial.npz',
            integration=native['integration_state'](base.m,base.d),
            qpos=base.d.qpos.copy(),qvel=base.d.qvel.copy(),command=base.c.command.copy(),
            target=run.target.copy())
        mujoco.mj_saveModel(base.m,str(recording/'model.mjb'))
        base.c.step=record_step
        try:
            namespace['solve'](mission,moves=len(cfg['comparison_turns']))
        finally:
            base.c.step=controller_step
            flush()
            save('physical_recording.json',dict(steps=recorded_steps,timestep=.001,
                 initial_facelets=initial,complete=len(mission.ctx.completed)==len(cfg['comparison_turns']),
                 logical_moves=list(mission.ctx.completed),chunk_size=chunk_size,
                 actuator_joints=[base.m.joint(int(j)).name for j in base.c.actj]))

        strict_final=run.cube.decode(base.d)[0]
        if strict_final!=cfg['solved_facelets']:
            raise native['ExperimentStop']('original rule final grid check failed')
        results.extend(dict(index=i,operation=token,passed=True) for i,token in enumerate(cfg['comparison_turns'],1))
        capture_trace(0)
        raise SystemExit(0)
    assert first_token==next(planned_turns)
    relative_expected_reference=relative_expected(first_token)
    mission.expect=relaxed_turn_exit if len(cfg['skills'])>1 else original_expect
    original_stroke_path=mission.stroke_path
    if archived is not None:
        if first_clockwise:
            apply_turn_entry(row,first_face,True,initial,'initial_turn')
        run.stable(initial,'dual')
    else:
        mission.stroke_path=lambda *args,**kwargs:snapshot['planned_path']
    try:
        mission.quarter(first_face,first_clockwise)
    finally:
        mission.stroke_path=original_stroke_path
    mission.expect=original_expect
    if len(cfg['skills'])==1:
        run.stable(relative_expected_reference,'dual')
    row.update(exit_record(relative_expected_reference))
    row['passed']=row['relative_pass']
    results.append(row)
    capture_trace(0)
    publish('running')
    if not row['passed']:raise native['ExperimentStop']('first signed turn relative mismatch')
    i=2
    original_plan=list(cfg['skills'])
    blocked_first=set()
    while i<=len(cfg['skills']):
        target=cfg['skills'][i-1]
        edge=signed_edge(cfg['skills'][i-2],target)
        progress_index=i
        if stopped():raise native['ExperimentStop']('stop_requested')
        if edge not in modules:
            modules[edge]=load(edge)
        mod=modules[edge]
        test=mod.test
        # The policy wraps the same live controller and integration state.
        test.run,test.mission,test.m,test.d,test.c=run,mission,base.m,base.d,base.c
        test.arm=base.c.armq['r']
        next_skill=cfg['skills'][i] if i<len(cfg['skills']) else None
        test.next_spin_candidates=(90.,180.,0.,270.) if target.startswith('01') and next_skill=='05-' else (180.,90.,0.,270.)
        mod.case['face']=mission.right_face
        face=mission.right_face
        token=(face+("'" if target.endswith('-') else '')) if target.startswith('05') else None
        start=round(base.d.time/.001)
        row=dict(index=i,skill=target,edge=edge,operation=token,working_face=face,passed=False,
                 start_global_steps=start,checkpoint=cfg['cases'][edge]['verification_checkpoint'])
        if token and token!=next(planned_turns):
            raise native['ExperimentStop']('actual logical turn differs from the generated plan')
        relative_expected_reference=relative_expected(token)
        prepared_same_turn = mod.case['edge']=='05_to_05'
        if prepared_same_turn and cfg['same_grip']:
            try:
                mission.stroke_path(face,target.endswith('+'))
            except native['PlanningFailure'] as exc:
                row['same_grip']=dict(accepted=False,reason=str(exc))
            else:
                run.steps=0
                run.qtrace=[base.d.qpos.copy()]
                run.trace_steps=[0]
                run.peak_speed=run.peak_penetration=0.
                run.active_stage='direct_same_grip'
                try:
                    run.stable(native['stickers'](mission.history),'dual')
                    mission.stroke_path(face,target.endswith('+'))
                except native['PlanningFailure'] as exc:
                    row['same_grip']=dict(accepted=False,reason=str(exc))
                    capture_trace(start)
                else:
                    row.update(same_grip=dict(accepted=True),checkpoint=None,entry_pass=True)
                    mission.expect=relaxed_turn_exit if i<len(cfg['skills']) else original_expect
                    try:
                        mission.quarter(face,target.endswith('+'))
                        run.stable(relative_expected_reference,'dual')
                    finally:
                        mission.expect=original_expect
                    row.update(exit_record(relative_expected_reference))
                    row['passed']=row['strict_aligned']
                    results.append(row)
                    capture_trace(start)
                    publish('running')
                    if not row['passed']:
                        raise native['ExperimentStop']('direct same-grip turn grid mismatch')
                    blocked_first.clear()
                    i+=1
                    continue
        if mod.case['edge']=='01_to_05' or prepared_same_turn:
            indices=[int(np.flatnonzero(base.c.actq==joint)[0]) for joint in base.c.armq['r']]
            frozen_goal=test.goal_snapshot['command'][indices]
            before_error=float(np.linalg.norm(base.d.qpos[base.c.armq['r']]-frozen_goal))
            row['frozen_wrist_error_rad']=before_error
            if before_error>.12 or prepared_same_turn:
                run.steps=0
                run.qtrace=[base.d.qpos.copy()]
                run.trace_steps=[0]
                run.peak_speed=run.peak_penetration=0.
                run.active_stage='native_turn_entry_regrasp'
                trigger = 'same_face_repeat' if prepared_same_turn else 'live_wrist_mismatch'
                try:
                    apply_turn_entry(row, face, target.endswith('+'), native['stickers'](mission.history), trigger)
                except (native['PlanningFailure'],native['ExperimentStop']) as exc:
                    capture_trace(start)
                    native_recover(row,target,face,relative_expected_reference,str(exc))
                    results.append(row)
                    publish('running')
                    blocked_first.clear()
                    i+=1
                    continue
                # Preserve physical state, capture native entry reference for the residual only.
                capture_trace(start)
                row['adapter_end_step']=round(base.d.time/.001)
        recovery_key=(native['stickers'](mission.history),face,cfg['skills'][i-2],target)
        if i in cfg['support_steps'] or (face=='U' and target=='01-') or recovery_key in recovered_edges:
            run.steps=0
            run.qtrace=[base.d.qpos.copy()]
            run.trace_steps=[0]
            run.peak_speed=run.peak_penetration=0.
            run.active_stage='left_support_alignment'
            try:
                settings=cfg['u_support_reference'] if face=='U' else cfg.get('support_step_references',{}).get(str(i),cfg['support_reference'])
                try:
                    row['support_adapter']=prepare_left(run,settings,(lambda *a, **k: nullcontext()) if recovery_key in recovered_edges else first.fixed_fast_01,
                                                        cfg['support_retime'],native['ExperimentStop'])
                except native['PlanningFailure'] as exc:
                    # The native approach rejects all candidates before motion on this error.
                    grid=native['stickers'](mission.history)
                    pads,_=run.contacts()
                    if (recovery_key not in recovered_edges or str(exc)!=f'no native l approach pose for {face}'
                            or mission.closed['l'] or min(pads[2:])<.5 or run.cube.decode(base.d)[0]!=grid):
                        row['reference_support_rejected']=str(exc)
                        if run.cube.decode(base.d)[0]!=grid:
                            raise
                        capture_trace(start)
                        native_recover(row,target,face,relative_expected_reference,str(exc))
                        results.append(row)
                        publish('running')
                        blocked_first.clear()
                        i+=1
                        continue
                    row['reference_support_rejected']=str(exc)
                    with nullcontext():
                        spin=mission.approach('l',face,(0.,-90.,90.,180.))
                    run.stable(grid,'dual')
                    row['support_adapter']=dict(time_ms=round(base.d.time/.001)-start,native_spin_deg=spin)
            finally:
                capture_trace(start)
                row['adapter_end_step']=round(base.d.time/.001)
        if token in ('F','U') and cfg['skills'][i-2].startswith('01'):
            prior_goal=mission.grasp_goal
            def lower_contact_sector(side, work_face, spin):
                position, rotation=prior_goal(side,work_face,spin)
                if side=='l':
                    position=position+mission.frame(work_face)[:,2]*.012
                return position,rotation
            time0=round(base.d.time/.001)
            run.steps=0
            run.qtrace=[base.d.qpos.copy()]
            run.trace_steps=[0]
            run.peak_speed=run.peak_penetration=0.
            mission.grasp_goal=lower_contact_sector
            try:
                with first.fixed_fast_01(mission,cfg['entry_retime']):
                    mission.release('l')
                    mission.approach('l',face,(-90.,0.,90.,180.))
                run.stable(native['stickers'](mission.history),'dual')
            finally:
                mission.grasp_goal=prior_goal
                capture_trace(time0)
                row['adapter_end_step']=round(base.d.time/.001)
                row['left_support_ms']=row['adapter_end_step']-time0
        saved_track = test.track
        saved_lead = mod.case.get('controlled_lead_ms')
        if prepared_same_turn:
            test.track = None
            mod.case.pop('controlled_lead_ms',None)
        try:
            obs,_=test.reset(options={'nominal':True,'live':True})
        finally:
            if prepared_same_turn and saved_lead is not None:
                mod.case['controlled_lead_ms'] = saved_lead
        if row.get('native_entry_adapter_ms'):
            test.goal_arm=run.target[base.c.armq['r']].copy()
            test.nominal_xyz,test.nominal_rot=mission.cube_pose()
            obs=test.obs()
        saved_flip_parameters=mod.cfg['fast01_parameters']
        native_retry=recovery_key in recovered_edges
        stored_retime=mod.fixed_fast_01
        if native_retry:
            mod.fixed_fast_01=lambda *args, **kwargs: nullcontext()
            mission.execute=native_execute
            row['recovery_speed']='native'
        if target.startswith('01'):
            mod.cfg['fast01_parameters']=cfg.get('faster_flip_parameters',saved_flip_parameters)
        model=PPO.load(cfg['cases'][edge]['verification_checkpoint'],device='cpu')
        info={}
        done=False
        if target.startswith('05') and i<len(cfg['skills']):
            mission.expect=relaxed_turn_exit
            run.stable=lambda *args,**kwargs:None
        try:
            while not done and not stopped():
                action=np.zeros(model.action_space.shape,dtype=np.float32) if native_retry else model.predict(obs,deterministic=True)[0]
                obs,_,done,_,info=test.step(action)
        finally:
            mission.expect=original_expect
            run.stable=native_stable
            test.track=saved_track
            mod.cfg['fast01_parameters']=saved_flip_parameters
            mod.fixed_fast_01=stored_retime
            mission.execute=execute_quarter_time
        row.update(exit_record(relative_expected_reference))
        if target.startswith('01'):
            row.update(requested_right_spins=list(test.next_spin_candidates),actual_right_spin_deg=mission.right_spin)
        row.update(entry_pass=info.get('bridge_pass'),entry_stable_ms=info.get('stable_ms'),
                   bridge_ms=info.get('time_ms'),tail_ms=info.get('tail_physics'),
                   native_full=info.get('full_skill_pass'),unsafe=info.get('unsafe'),
                   reason=info.get('reason'),plan_error=info.get('plan_error'),tail_error=info.get('tail_error'),retreat_mm=info.get('retreat_mm'), gate_resets=info.get('gate_resets'),longest_stable_ms=info.get('longest_stable_ms'),bridge_position_mm=info.get('position_mm'), bridge_rotation_deg=info.get('rotation_deg'))
        row['passed']=bool(done and row['relative_pass'] and row['native_full'] and not row['unsafe'])
        results.append(row)
        capture_trace(row.get('adapter_end_step',start))
        publish('running')
        if not row['passed']:
            why=row['tail_error'] or row['plan_error'] or row['reason'] or 'relative skill verification failed'
            grid=run.cube.decode(base.d)[0]
            if (row['entry_pass'] or row['tail_ms'] or row['unsafe'] or stopped()
                    or grid!=native['stickers'](mission.history)):
                raise native['ExperimentStop'](why)
            if len(replans)>=cfg['budget']['recovery_attempts']:
                raise native['ExperimentStop']('recovery attempts exhausted: '+why)
            blocked_first.add(target)
            failed_key=(grid,mission.right_face,cfg['skills'][i-2],target)
            if target.startswith('01') and failed_key not in recovered_edges:
                # Retry the same symbolic edge only after a physical support change.
                # One recovery per grid, working face and signed edge.
                retry_regrasp=True
            else:
                retry_regrasp=False
                rejected_edges.add(failed_key)
            # Only unstarted bridges with a verified, stable cube can change route.
            # Any reacquisition is physical and must pass the original dual-support gate.
            results.pop()
            replan=dict(index=i,rejected=target,why=why,face=mission.right_face,facelets=grid,
                        failed_attempt=row,blocked_first=sorted(blocked_first))
            replans.append(replan)
            metadata={k:getattr(mission,k) for k in ('history','closed','strength','weight','right_face','right_spin','top')}
            metadata.update(rejected=target,edge=edge,index=i)
            snapshot_path=root/f'recovery_{i:02d}_{len(replans):02d}.npz'
            np.savez_compressed(snapshot_path,integration=native['integration_state'](base.m,base.d),
                                command=base.c.command.copy(),target=run.target.copy(),
                                station=mission.station.copy(),close_l=mission.closed_hand['l'].copy(),
                                close_r=mission.closed_hand['r'].copy(),
                                metadata=json.dumps(metadata,default=lambda value:value.item()))
            replan['snapshot']=snapshot_path.name
            recovery_start=round(base.d.time/.001)
            run.steps=0
            run.qtrace=[base.d.qpos.copy()]
            run.trace_steps=[0]
            try:
                if min(run.contacts()[0][2:])<.5:
                    run.stable(grid,'left')
                    mission.closed['r']=False
                    spins=(90.,180.,0.,270.) if retry_regrasp else (180.,90.,0.,270.)
                    mission.right_spin=mission.approach('r',mission.right_face,spins)
                    replan['right_reacquired_spin_deg']=float(mission.right_spin)
                run.stable(grid,'dual')
            finally:
                capture_trace(recovery_start)
            if retry_regrasp:
                recovered_edges.add(failed_key)
                replan['recovery_steps']=round(base.d.time/.001)-recovery_start
                replan['retry_after_support_change']=True
                replan['blocked_first']=[]
                blocked_first.clear()
                publish('running')
                continue
            if cfg.get('comparison_turns'):
                native_recover(row,target,face,relative_expected_reference,why)
                results.append(row)
                publish('running')
                blocked_first.clear()
                i+=1
                continue
            update=plan_registered_route(grid,mission.right_face,cfg['skills'][i-2],frozenset(cfg['cases']),
                                          blocked_first=tuple(sorted(blocked_first)),
                                          blocked_edges=rejected_edges)
            cfg['skills']=cfg['skills'][:i-1]+update['skills']
            planned_turns=iter(update['planned_turns'])
            replan['new_plan']=update
            replan['recovery_steps']=round(base.d.time/.001)-recovery_start
            publish('running')
            continue
        blocked_first.clear()
        i+=1
    strict_final=run.cube.decode(base.d)[0]
    if strict_final!=cfg['solved_facelets'] or strict_final!=native['stickers'](mission.history):
        raise native['ExperimentStop']('final 3 degree grid check failed')
except Exception as exc:
    failure=dict(index=progress_index,type=type(exc).__name__,error=str(exc))
    if cfg.get('original_rule_only'):
        events=[e for e in run.events if e.get('kind')=='completed move']
        results.extend(dict(index=i,operation=e['move'],passed=True,
                            global_steps=round(e['t']/.001)) for i,e in enumerate(events,1))
        progress_index=len(results)+1
        failure['index']=progress_index
        row=dict(index=progress_index,operation=cfg['comparison_turns'][progress_index-1] if progress_index<=len(cfg['comparison_turns']) else None)
    if not results or results[-1]['index']!=progress_index:
        row['reason']=str(exc)
        results.append(row)
        capture_trace(row.get('adapter_end_step',row.get('start_global_steps',0)))
finally:
    publish('stopped' if stopped() else 'failed' if failure else 'complete')
    save('events.json',run.events)
    if global_trace:
        np.savez_compressed(root/'trace.npz',steps=[t for t,_ in global_trace],qpos=np.asarray([q for _,q in global_trace]))
