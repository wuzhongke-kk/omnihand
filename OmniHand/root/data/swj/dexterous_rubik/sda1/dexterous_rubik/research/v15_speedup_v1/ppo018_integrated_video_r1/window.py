"""Render verified continuous PPO paths and their 018-aligned windows."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import mujoco
import numpy as np
from OpenGL.GL import glGetString, GL_RENDERER
from PIL import Image, ImageDraw, ImageFont

root=Path(sys.argv[1])
run=root/sys.argv[2]
result=json.loads((run/'result.json').read_text())
assert result['native_speed_compliant'] and not result['failure']
assert not result['original_event_failures']
assert result.get('snapshot_restore'), 'replay must use its independently captured exit'
assert result['completed_moves'][-1] == ('F' if run.name=='turn_window' else "U'")
assert json.loads(subprocess.check_output(['python3','manifests/check_storage.py']))['ok']
base=Path('experiments/v15_speedup_v1')
reg=json.loads((base/f'ppo018_integrated_video001_{run.name}_registration.json').read_text())
m=mujoco.MjModel.from_binary_path(reg['model'])
m.vis.quality.shadowsize=256
m.vis.quality.offsamples=0
w,h,fps=640,440,25
m.vis.global_.offwidth=max(w,m.vis.global_.offwidth)
m.vis.global_.offheight=max(h,m.vis.global_.offheight)
data=mujoco.MjData(m)
cube=m.body('cube:middle').id
opt=mujoco.MjvOption()
opt.geomgroup[3]=0
opt.sitegroup[:]=0
cam=mujoco.MjvCamera()
cam.azimuth=166.
cam.elevation=-15.
cam.distance=.67
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
with np.load(run/'trace.npz',allow_pickle=False) as z:
    poses=z['qpos']
    sample=z['qpos_step']
    final=z['final_qpos64']
end=int(result['new_physics_steps'])
bounds={b['interval']:b['physics_step'] for b in result['boundaries']}
output=run/'media'
output.mkdir(exist_ok=False)
if run.name=='turn_window':
    parts=[('A_turn_entry_PPO',bounds[55],bounds[57])]
else:
    parts=[('B_flip_entry_PPO',0,bounds[59])]
writers={}
for key,start,stop in parts:
    args=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h+48}',
          '-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p',
          '-movflags','+faststart',str(output/f'{key}.part.mp4')]
    writers[key]=subprocess.Popen(args,stdin=subprocess.PIPE)
started=time.monotonic()
try:
    with mujoco.Renderer(m,height=h,width=w) as renderer:
        assert b'llvmpipe' in glGetString(GL_RENDERER).lower()
        ticks=sorted({t for _,a,b in parts for t in list(range(a,b+1,40))+[b]})
        for i,tick in enumerate(ticks):
            if i%25==0:
                if shutil.disk_usage(output).free<5368709120 or (root/'stop_requested.json').exists():
                    raise InterruptedError('render stop')
                (output/'progress.json').write_text(json.dumps({'frames':i,'total':len(ticks)}))
            j=min(np.searchsorted(sample,tick),len(sample)-1)
            k=max(0,j-1)
            if abs(sample[k]-tick)<abs(sample[j]-tick): j=k
            data.qpos[:]=final if tick==end else poses[j]
            mujoco.mj_normalizeQuat(m,data.qpos)
            mujoco.mj_kinematics(m,data)
            cam.lookat[:]=data.xpos[cube]+np.array([0.,0.,.045])
            renderer.update_scene(data,camera=cam,scene_option=opt)
            for flag in [mujoco.mjtRndFlag.mjRND_SHADOW,mujoco.mjtRndFlag.mjRND_REFLECTION]:
                renderer.scene.flags[flag]=False
            raw=renderer.render()
            for name,a,b in parts:
                if not a<=tick<=b or (tick-a)%40 and tick!=b: continue
                panel=Image.new('RGB',(w,h+48),'#152130')
                panel.paste(Image.fromarray(raw),(0,48))
                draw=ImageDraw.Draw(panel)
                draw.text((12,13),f'Frozen PPO | local physical replay | time {tick/1000:.3f} s | 1x',
                          font=font,fill='white')
                writers[name].stdin.write(panel.tobytes())
finally:
    for writer in writers.values():
        writer.stdin.close()
    codes=[writer.wait() for writer in writers.values()]
assert not any(codes)
for name,_,_ in parts:
    (output/f'{name}.part.mp4').rename(output/f'{name}.mp4')
(output/'manifest.json').write_text(json.dumps(dict(run=run.name,elapsed_s=end/1000,boundaries=bounds,
    parts=parts,wall_s=time.monotonic()-started),indent=2))
