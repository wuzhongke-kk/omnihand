"""Independent timing replays from saved, real 05 entry states."""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

configuration = json.loads(Path(sys.argv[1]).read_text())
import hashlib
for file,digest in configuration['identity'].items():
    with open(file,'rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,file
entry = configuration['entries'][sys.argv[2]]
root = Path(configuration['output'])
baseline = Path(configuration['baseline'])
ns = {'__file__':str(baseline)}
exec(compile(baseline.read_text().split('\nrun=Baseline()')[0], str(baseline), 'exec'), ns)
from a3_rubik.cube import move_rotation
with np.load(entry['snapshot'], allow_pickle=False) as archive:
    snapshot={k:archive[k] for k in archive.files}
metadata=json.loads(snapshot['metadata'].item())
face=metadata['face']
clockwise=metadata['clockwise']
token=face if clockwise else face+"'"
expected=ns['stickers'](metadata['history']+' '+token)
result=[]
for offset in configuration['support_offsets_mm']:
    seconds=6.
    if (root/'stop_requested.json').exists(): break
    output=root/f"{sys.argv[2]}_{offset:.2f}"
    ns['cfg']={**ns['cfg'],'output':str(output),'budget':{'physics_cap':45000}}
    native=ns['Baseline']()
    mission=native.mission
    ns['refresh'](native.m,native.d,snapshot['integration'])
    native.c.command[:]=snapshot['command']
    native.target[:]=snapshot['target']
    for name in ('history','closed','strength','weight','right_face','right_spin','top'):
        setattr(mission,name,metadata[name])
    mission.station=snapshot['station'].copy()
    mission.closed_hand={'l':snapshot['close_l'].copy(),'r':snapshot['close_r'].copy()}
    native.active_stage='05_timing'
    native.first_command_start=0
    mujoco.mj_forward(native.m,native.d)
    start=native.cube.decode(native.d,tolerance_deg=5.)[0]
    if start!=ns['stickers'](metadata['history']):
        raise RuntimeError('Snapshot facelets differ from recorded entry history')
    native_execute=mission.execute
    native_expect=mission.expect
    native_advance=native.advance
    def advance(n):
        if (root/'stop_requested.json').exists():raise ns['ExperimentStop']('stop_requested')
        native_advance(n)
    mission.ctx.advance=advance
    def execute(path,moving,seconds_requested=3.,**kw):
        return native_execute(path,moving,seconds if moving==['r'] and seconds_requested==6. else seconds_requested,**kw)
    def expect(label,history=None,seconds=1.5):
        if configuration.get('strict_original', True):
            return native_expect(label,history=history,seconds=seconds)
        deadline=native.d.time+seconds
        while True:
            grid,angle=native.cube.decode(native.d,tolerance_deg=5.)
            if grid==expected:return
            if native.d.time>=deadline:raise RuntimeError(f'{label}: relative exit check failed at {angle:.3f} deg')
            mission.hold(.1)
    mission.execute=execute
    mission.expect=expect
    
    def relative_cubies():
        root_rot=native.d.xmat[native.cube.root].reshape(3,3)
        return np.asarray([root_rot.T@native.d.xmat[b].reshape(3,3) for b,_ in native.cube.items])
    start_rot=relative_cubies()
    axis, req=move_rotation(token)
    coords=np.asarray([c for _,c in native.cube.items])
    active=((start_rot@coords[:,:,None])[:,:,0]@axis) > .5
    entry_root=native.d.xpos[native.cube.root].copy()
    error=None
    turn_start=None
    left_contacts=[]
    try:
        entry_grid=ns['stickers'](metadata['history'])
        original_strength=mission.strength['r']
        for level in np.linspace(original_strength,max(original_strength,3.),11)[1:]:
            mission.strength['r']=float(level)
            mission.advance(20)
            if native.cube.decode(native.d)[0]!=entry_grid:
                raise ns['ExperimentStop']('right pre-load changed entry grid')
        native.stable(entry_grid,'dual')
        mission.release('l')
        consecutive=0
        for _ in range(1000):
            mission.advance(1)
            pads,_=native.contacts()
            left_contact=any(
                native.cube_geom[b] and native.m.body(int(native.m.geom_bodyid[a])).name.startswith(('L_','left_'))
                for contact in native.d.contact for a,b in (contact.geom,contact.geom[::-1]))
            correct=native.cube.decode(native.d,tolerance_deg=3.)[0]==entry_grid
            good=correct and min(pads[2:])>=.5 and not left_contact and native.speed_ratio<=.05
            consecutive=consecutive+1 if good else 0
            if consecutive==100:
                break
        else:
            raise ns['ExperimentStop']('right-only symmetric 100 ms support gate failed')
        grasp_goal=mission.grasp_goal
        def shifted(side,work_face,spin):
            p,rotation=grasp_goal(side,work_face,spin)
            if side=='l':
                p=p+offset*.001*mission.frame(work_face)[:,2]
            return p,rotation
        mission.grasp_goal=shifted
        try:
            mission.approach('l',face,(-90.,))
        finally:
            mission.grasp_goal=grasp_goal
        native.stable(entry_grid,'dual')
        center,_=mission.cube_pose()
        axis=mission.frame(face)[:,2]
        for c in native.d.contact:
            bodies=[int(native.m.geom_bodyid[g]) for g in c.geom]
            names=[native.m.body(b).name for b in bodies]
            hand=next((n for n in names if n.startswith('L_')),None)
            cubelet=next((b for b,n in zip(bodies,names) if n.startswith('cube:cubelet:')),None)
            if hand is not None and cubelet is not None:
                layer=float((native.d.xpos[cubelet]-center)@axis)*1000
                left_contacts.append(dict(hand=hand,axial_mm=layer))
        if not any(abs(c['axial_mm'])<8 for c in left_contacts):
            raise ns['ExperimentStop']('left support lacks measured middle-slice contact')
        if any(c['axial_mm']>10 for c in left_contacts):
            raise ns['ExperimentStop']('left support contacts moving B layer')
        for level in np.linspace(mission.strength['r'],original_strength,11)[1:]:
            mission.strength['r']=float(level)
            mission.advance(20)
            if native.cube.decode(native.d)[0]!=entry_grid:
                raise ns['ExperimentStop']('right pre-load release changed entry grid')
        native.stable(entry_grid,'dual')
        turn_start=native.steps
        mission.quarter(face,clockwise)
        native.stable(expected,'dual')
    except (ns['ExperimentStop'],ns['PlanningFailure'],RuntimeError,ValueError) as exc:
        error=str(exc)
    relative=relative_cubies()@start_rot.transpose(0,2,1)
    target_relative=relative.copy()
    target_relative[active]=relative[active]@req.T
    err_by_cube=np.degrees(Rotation.from_matrix(target_relative).magnitude())
    grid,angle=native.cube.decode(native.d,tolerance_deg=5. if metadata['relaxed_exit'] else 3.)
    strict=native.cube.decode(native.d)[0]==expected
    actual_arc=[x['duration'] for x in native.events if x.get('kind')=='motor trajectory']
    row=dict(left_shift_mm=offset,left_contacts=left_contacts,turn_start_steps=turn_start,actual_facelets=grid,expected_facelets=expected,requested_seconds=seconds,last_motor_trajectory_s=actual_arc[-1] if actual_arc else None,
             pass_original=error is None and grid==expected,strict_grid=strict,
             alignment_deg=angle,target_layer_max_error_deg=float(err_by_cube[active].max()),
             stationary_layers_max_rotation_deg=float(err_by_cube[~active].max()),
             physics=native.steps,peak_speed_ratio=native.peak_speed,
             peak_robot_penetration_mm=native.peak_penetration*1000,
             final_pads_n=native.contacts()[0].tolist(),
             cube_center_mm=(1000*native.d.xpos[native.cube.root]).tolist(),
             cube_drift_mm=float(np.linalg.norm(native.d.xpos[native.cube.root]-entry_root)*1000),
             error=error)
    result.append(row)
    tmp=root/f'{sys.argv[2]}.partial.json'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(root/f'{sys.argv[2]}.json')
    print(sys.argv[2],row,flush=True)
    if row['strict_grid'] and row['pass_original']:
        break
