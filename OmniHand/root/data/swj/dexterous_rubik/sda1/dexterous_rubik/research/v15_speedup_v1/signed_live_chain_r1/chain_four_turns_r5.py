"""Run the signed skill chain in a single continuously integrated MuJoCo state."""
import json
from pathlib import Path
import sys
import types

import mujoco
import numpy as np
from stable_baselines3 import PPO

from turn_regrasp import prepare_turn_entry

registration = Path(sys.argv[1])
cfg = json.loads(registration.read_text())
root = Path(cfg['output'])
trainer = Path(cfg['train_source'])
sys.path.insert(0,str(trainer.parent))

def save(name,payload):
    path=root/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2)+'\n')
    tmp.replace(path)

def stopped():
    return (root/'stop_requested.json').exists()

def load(case_key):
    source=trainer.read_text().split('\nif audit_only:\n')[0]
    def change(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b)
    change('from reference import setup', 'from reference_four_turns_r2 import setup')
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
    name='registered_live_'+case_key.replace('-','_')
    module=types.ModuleType(name)
    module.__file__=str(trainer)
    sys.modules[name]=module
    sys.argv[2:]=[case_key]
    exec(compile(source,str(trainer),'exec'),module.__dict__)
    return module

modules={key:load(key) for key in dict.fromkeys(cfg['edges'])}
first=modules[cfg['edges'][0]]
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

snapshot,_=native['load_snapshot'](Path(cfg['first_entrance']))
native['refresh'](base.m,base.d,snapshot['integration'])
base.c.command[:]=snapshot['command']
run.target[:]=base.d.qpos
run.target[base.c.actq]=base.c.command
base.d.time=0.
run.cube.initialize(base.d,cfg['scramble'])
mujoco.mj_forward(base.m,base.d)
mission.history=cfg['scramble']
mission.closed_hand={side:run.target[base.c.handq[side]].copy() for side in ('l','r')}
mission.station=mission.frame(cfg['initial_work_face'])
mission.right_face,mission.right_spin=cfg['initial_work_face'],float('nan')
run.steps=0
run.qtrace=[base.d.qpos.copy()]
run.trace_steps=[0]
run.peak_speed=run.peak_penetration=0.
run.active_stage='first_skill'
run.first_command_start=0
run.active_native=None
run.frozen_root=np.r_[base.d.xpos[run.cube.root],base.d.xquat[run.cube.root]]
initial=run.cube.decode(base.d)[0]
assert initial==native['stickers'](cfg['scramble'])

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
global_trace=[]
failure=None

def capture_trace(start):
    for tick,q in zip(run.trace_steps,run.qtrace):
        if not global_trace or start+tick>global_trace[-1][0]:
            global_trace.append((start+tick,q.copy()))
    end=round(base.d.time/.001)
    if not global_trace or end>global_trace[-1][0]:global_trace.append((end,base.d.qpos.copy()))

def publish(state):
    save('status.json',dict(state=state,initial=initial,scramble=cfg['scramble'],
        planned_skills=cfg['skills'],completed=sum(bool(x.get('passed')) for x in results),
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


def layer_rotations():
    rot=base.d.xmat[run.cube.root].reshape(3,3)
    return np.asarray([rot.T@base.d.xmat[b].reshape(3,3) for b,_ in run.cube.items])


def left_middle_layer_support(face, offset_mm):
    # Hand off to the right, then raise the left-hand pinch toward the
    # equator along the commanded layer axis. The screw axis follows the cube.
    original_goal=mission.grasp_goal
    def shifted_goal(side, work_face, spin):
        position,rotation=original_goal(side,work_face,spin)
        if side=='l':
            position=position+mission.frame(work_face)[:,2]*offset_mm*.001
        return position,rotation
    expected=native['stickers'](mission.history)
    mission.station=mission.frame(face)
    with first.fixed_fast_01(mission,cfg['entry_retime']):
        mission.release('l')
        mission.grasp_goal=shifted_goal
        try:
            spin=mission.approach('l',face,(-90.,0.,90.,180.))
        finally:
            mission.grasp_goal=original_goal
    run.stable(expected,'dual')
    axis=mission.frame(face)[:,2]
    center,_=mission.cube_pose()
    touches=set()
    for contact in base.d.contact:
        for g,h in (contact.geom,contact.geom[::-1]):
            if not run.cube_geom[h]: continue
            name=base.m.body(int(base.m.geom_bodyid[g])).name
            if not name.startswith(('L_','left_')):continue
            layer=round(float(axis@(base.d.xpos[int(base.m.geom_bodyid[h])]-center))/.01905)
            touches.add((name,layer))
    return dict(offset_mm=offset_mm,spin_deg=spin,touches=sorted(touches))


first_clockwise=cfg['skills'][0].endswith('+')
first_face=cfg["initial_work_face"]
first_token=first_face + ("" if first_clockwise else "'")
row=dict(index=1,skill=cfg['skills'][0],operation=first_token,passed=False)
progress_index=1
try:
    assert first_token==next(planned_turns)
    relative_expected_reference=relative_expected(first_token)
    mission.expect=relaxed_turn_exit
    run.stable(initial,'dual')
    path = mission.stroke_path(first_face,first_clockwise)
    mission.right_spin = 180. if first_clockwise else 90.
    mission.quarter(first_face,first_clockwise)
    mission.expect=original_expect
    row.update(exit_record(relative_expected_reference))
    row['passed']=row['relative_pass']
    results.append(row)
    capture_trace(0)
    publish('running')
    if not row['passed']:raise native['ExperimentStop']('first signed turn relative mismatch')
    for i,(edge,target) in enumerate(zip(cfg['edges'],cfg['skills'][1:],strict=True),2):
        progress_index=i
        if stopped():raise native['ExperimentStop']('stop_requested')
        mod=modules[edge]
        test=mod.test
        # The policy wraps the same live controller and integration state.
        test.run,test.mission,test.m,test.d,test.c=run,mission,base.m,base.d,base.c
        test.arm=base.c.armq['r']
        mod.case['face']=mission.right_face
        face=mission.right_face
        test.rule_reference = mod.case.get('rule_reference',False) or (
            mod.case['edge']=='05_to_01' and face=='U'
        )
        token=(face+("'" if target.endswith('-') else '')) if target.startswith('05') else None
        start=round(base.d.time/.001)
        row=dict(index=i,skill=target,edge=edge,operation=token,working_face=face,passed=False,
                 start_global_steps=start,checkpoint=cfg['cases'][edge]['verification_checkpoint'])
        if token and token!=next(planned_turns):
            raise native['ExperimentStop']('actual logical turn differs from frozen inverse-scramble plan')
        relative_expected_reference=relative_expected(token)
        prepared_same_turn = mod.case['edge']=='05_to_05'
        if mod.case['edge']=='01_to_05' or prepared_same_turn:
            indices=[int(np.flatnonzero(base.c.actq==joint)[0]) for joint in base.c.armq['r']]
            frozen_goal=test.goal_snapshot['command'][indices]
            before_error=float(np.linalg.norm(base.d.qpos[base.c.armq['r']]-frozen_goal))
            row['frozen_wrist_error_rad']=before_error
            force_regrasp = face=='U' and target=='05+'
            if before_error>.12 or prepared_same_turn or force_regrasp:
                run.steps=0
                run.qtrace=[base.d.qpos.copy()]
                run.trace_steps=[0]
                run.peak_speed=run.peak_penetration=0.
                run.active_stage='native_turn_entry_regrasp'
                trigger = 'same_face_repeat' if prepared_same_turn else 'live_wrist_mismatch'
                if force_regrasp:
                    mission.right_spin=float('nan')
                apply_turn_entry(row, face, target.endswith('+'), native['stickers'](mission.history), trigger)
                # Preserve physical state, capture native entry reference for the residual only.
                capture_trace(start)
                row['adapter_end_step']=round(base.d.time/.001)
        audit_rotations=None
        if token=='U' and 'left_support_offset_mm' in cfg:
            start_adapter=round(base.d.time/.001)
            run.steps=0
            run.qtrace=[base.d.qpos.copy()]
            run.trace_steps=[0]
            run.peak_speed=run.peak_penetration=0.
            run.active_stage='native_middle_layer_support'
            try:
                row['left_support']=left_middle_layer_support(face,cfg['left_support_offset_mm'])
            finally:
                capture_trace(start_adapter)
                row['adapter_end_step']=round(base.d.time/.001)
                row['left_support_steps']=row['adapter_end_step']-start_adapter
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
        if token=='U':
            audit_rotations=layer_rotations()
        model=PPO.load(cfg['cases'][edge]['verification_checkpoint'],device='cpu')
        info={}
        done=False
        if target.startswith('05') and i<len(cfg['skills']):
            mission.expect=relaxed_turn_exit
            run.stable=lambda *args,**kwargs:None
        try:
            while not done and not stopped():
                obs,_,done,_,info=test.step(model.predict(obs,deterministic=True)[0])
        finally:
            mission.expect=original_expect
            run.stable=native_stable
            test.track=saved_track
        row.update(exit_record(relative_expected_reference))
        if audit_rotations is not None:
            relative=layer_rotations() @ audit_rotations.transpose(0,2,1)
            from scipy.spatial.transform import Rotation
            angular_change=Rotation.from_matrix(relative).as_rotvec()
            coords=np.array([c for _,c in run.cube.items])
            layers=np.rint((audit_rotations@coords[:,:,None]).squeeze(-1))[:,2]
            row['U_axis_turn_deg']=np.degrees(angular_change[layers==1,2]).tolist()
            row['non_U_max_rotation_deg']=float(np.degrees(np.linalg.norm(angular_change[layers!=1],axis=1).max()))
        row.update(entry_pass=info.get('bridge_pass'),entry_stable_ms=info.get('stable_ms'),
                   bridge_ms=info.get('time_ms'),tail_ms=info.get('tail_physics'),
                   native_full=info.get('full_skill_pass'),unsafe=info.get('unsafe'),
                   reason=info.get('reason'),plan_error=info.get('plan_error'),tail_error=info.get('tail_error'),
                   longest_stable_ms=info.get('longest_stable_ms'),gate_resets=info.get('gate_resets'))
        row['passed']=bool(done and row['relative_pass'] and row['native_full'] and not row['unsafe'])
        results.append(row)
        capture_trace(row.get('adapter_end_step',start))
        publish('running')
        if not row['passed']:
            raise native['ExperimentStop'](row['tail_error'] or row['plan_error'] or row['reason'] or 'relative skill verification failed')
    strict_final=run.cube.decode(base.d)[0]
    if next(planned_turns,None) is not None or strict_final!=cfg['solved_facelets'] or strict_final!=native['stickers'](mission.history):
        raise native['ExperimentStop']('final 3 degree grid check failed')
except Exception as exc:
    failure=dict(index=progress_index,type=type(exc).__name__,error=str(exc))
    if not results or results[-1]['index']!=progress_index:
        row['reason']=str(exc)
        results.append(row)
        capture_trace(row.get('adapter_end_step',row.get('start_global_steps',0)))
finally:
    publish('stopped' if stopped() else 'failed' if failure else 'complete')
    if global_trace:
        np.savez_compressed(root/'trace.npz',steps=[t for t,_ in global_trace],qpos=np.asarray([q for _,q in global_trace]))
