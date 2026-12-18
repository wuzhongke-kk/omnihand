"""Render a fully qualified continuous simulation at normal speed."""
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from OpenGL.GL import GL_RENDERER, glGetString
from PIL import Image, ImageDraw, ImageFont

registration = json.loads(Path(sys.argv[1]).read_text())
run = Path(registration['output'])

status = json.loads((run/'status.json').read_text())
solved = registration['solved_facelets']
rows = status['rows']
plan = json.loads((run/'solver_plan.json').read_text())
events=json.loads((run/'events.json').read_text())
original=registration.get('original_rule_only',False)
assert plan['planned_from']==status['initial']
assert status['state']=='complete' and status['solved'] and status['final_facelets']==solved
assert all(row['passed'] for row in rows)
if original:
    events=[event for event in events if event.get('kind')=='completed move']
    assert [event['move'] for event in events]==plan['planned_turns']
    assert status['completed']==len(events)==len(rows)
    ends=[round(event['t']*1000) for event in events]
    rows=[dict(row,skill='Original rule') for row in rows]
else:
    assert status['completed']==len(status['planned_skills'])==len(rows)
    assert rows[-1]['strict_aligned'] and rows[-1]['angle_deg']<=3
    ends=[row['global_steps'] for row in rows]
assert np.all(np.diff(ends)>0) and ends[-1]<=status['total_physics']
with np.load(run/'trace.npz',allow_pickle=False) as trace:
    ticks, poses = trace['steps'], trace['qpos']
assert len(ticks)==len(poses) and ticks[0]==0 and np.all(np.diff(ticks)>0) and ticks[-1]==status['total_physics']
model_path = json.loads(Path(registration['baseline']).with_name('registration.json').read_text())['model']
model = mujoco.MjModel.from_binary_path(model_path)
last=mujoco.MjData(model)
last.qpos[:]=poses[-1]
mujoco.mj_kinematics(model,last)
from a3_rubik.cube import CubeState
state,error_deg=CubeState(model).decode(last)
assert state==solved and error_deg<=3
width,height=640,360
model.vis.global_.offwidth=width
model.vis.global_.offheight=height
model.vis.quality.offsamples=0
model.vis.quality.shadowsize=128
data=mujoco.MjData(model)
cube=model.body('cube:middle').id
camera=mujoco.MjvCamera()
camera.distance,camera.azimuth,camera.elevation=.77,166,-13
option=mujoco.MjvOption()
option.geomgroup[3]=0
option.sitegroup[:]=0
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
fps=25
samples=np.r_[np.arange(0,ticks[-1],40),ticks[-1]]
temp=run/'comparison_1x.partial.mp4'
final=run/'comparison_1x.mp4'
with mujoco.Renderer(model,height=height,width=width) as renderer:
    assert b'llvmpipe' in glGetString(GL_RENDERER).lower()
    command=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
             '-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264',
             '-threads','1','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for tick,i in zip(samples,np.searchsorted(ticks,samples),strict=True):
            j=max(0,i-1)
            alpha=(tick-ticks[j])/max(1,ticks[i]-ticks[j])
            data.qpos[:]=poses[j]+alpha*(poses[i]-poses[j])
            mujoco.mj_normalizeQuat(model,data.qpos)
            mujoco.mj_kinematics(model,data)
            mujoco.mj_camlight(model,data)
            camera.lookat[:]=data.xpos[cube]
            renderer.update_scene(data,camera=camera,scene_option=option)
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW,mujoco.mjtRndFlag.mjRND_REFLECTION,mujoco.mjtRndFlag.mjRND_SKYBOX):
                renderer.scene.flags[flag]=0
            img=Image.fromarray(renderer.render())
            draw=ImageDraw.Draw(img)
            draw.rectangle((0,0,width,49),fill=(17,23,31))
            name='Original v15 rules' if original else 'V2 planned route + PPO'
            draw.text((9,5),f'{name}  |  recorded simulation 1x  |  {tick/1000:07.3f}s',font=font,fill='white')
            row=rows[min(np.searchsorted(ends,tick,side='right'),len(rows)-1)]
            part=row.get('operation') or 'whole-cube flip'
            detail=f"Step {row['index']}/{len(rows)}  |  {row['skill']}  |  {part}"
            if tick>=ticks[-1]:
                detail=f'{len(rows)}/{len(rows)} complete  |  all 54 facelets restored'
            draw.text((9,28),detail,font=small,fill=(255,208,161))
            encoder.stdin.write(img.tobytes())
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError('encoding failed')
subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(temp),'-f','null','-'],check=True)
temp.replace(final)
meta=dict(final_angle_deg=float(error_deg),final_facelets=state,original=original,seconds=float(ticks[-1])/1000,frame_count=len(samples),fps=fps,encoded_seconds=len(samples)/fps,video=str(final))
(run/'video_verification.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta),flush=True)
