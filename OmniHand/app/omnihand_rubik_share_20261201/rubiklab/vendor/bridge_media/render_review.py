"""Render the two independently stepped trajectories at the same physical scale."""
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from OpenGL.GL import glGetString, GL_RENDERER
from PIL import Image, ImageDraw, ImageFont

spec=json.loads(Path(sys.argv[1]).read_text())
root=Path(spec['output'])/sys.argv[2]
report=json.loads((root/'pair.json').read_text())
if any(x['unsafe'] for x in report):
    raise RuntimeError('unsafe episode')
cfg=json.loads(Path(spec['evaluation_config']).read_text())
m=mujoco.MjModel.from_binary_path(spec['model'])
m.vis.quality.shadowsize=256
m.vis.quality.offsamples=0
data=mujoco.MjData(m)
cube=m.body('cube:middle').id
camera=mujoco.MjvCamera()
camera.distance=.66
camera.azimuth,camera.elevation=166.,-15.
opt=mujoco.MjvOption()
opt.geomgroup[3]=0
opt.sitegroup[:]=0
width,height,fps=480,360,25
m.vis.global_.offwidth=max(width,m.vis.global_.offwidth)
m.vis.global_.offheight=max(height,m.vis.global_.offheight)
saves=[np.load(root/f'{mode}.npz') for mode in ('zero','actor')]
traces=[(x['steps'],x['qpos']) for x in saves]
ends=[int(s[-1]) for s,_ in traces]
label=['Rule reference | zero PPO residual','Deterministic PPO | checkpoint']
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
args=['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x432',
      '-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf','21','-pix_fmt','yuv420p',
      '-movflags','+faststart',str(root/'comparison_review_1x.mp4')]
with mujoco.Renderer(m,height=height,width=width) as renderer:
    assert b'llvmpipe' in glGetString(GL_RENDERER).lower()
    with subprocess.Popen(args,stdin=subprocess.PIPE) as writer:
        ticks=list(range(0,max(ends)+1,40))+[max(ends)]
        for tick in ticks:
            frame=Image.new('RGB',(960,432),'#152130')
            draw=ImageDraw.Draw(frame)
            for i,(steps,poses) in enumerate(traces):
                t=min(tick,ends[i])
                k=np.searchsorted(steps,t,side='right')-1
                data.qpos[:]=poses[k]
                mujoco.mj_normalizeQuat(m,data.qpos)
                mujoco.mj_kinematics(m,data)
                camera.lookat[:]=data.xpos[cube]+np.array([0.,0.,.045])
                renderer.update_scene(data,camera=camera,scene_option=opt)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=False
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
                x=i*width
                frame.paste(Image.fromarray(renderer.render()),(x,36))
                draw.text((x+12,8),label[i],font=font,fill='white')
                crossing=report[i]['time_ms']
                phase='Bridge' if t<crossing else 'Next skill'
                if t==ends[i]:
                    phase='Completed' if report[i]['full_skill_pass'] else 'Failed'
                draw.text((x+12,404),f'{t/1000:.3f} s | {phase} | entry {crossing/1000:.3f} s',
                          font=font,fill='#aee3ff')
            writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait(): raise RuntimeError('ffmpeg failed')
