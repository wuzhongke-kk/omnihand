"""Render synchronized overview and cube close-up from stored positions."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from OpenGL.GL import GL_RENDERER, glGetString
from PIL import Image, ImageDraw, ImageFont

spec=json.loads(Path(sys.argv[1]).read_text())
trace=Path(spec["trace"])
destination=Path(spec["output"])
part=destination.with_suffix(".partial.mp4")
with np.load(trace, allow_pickle=False) as raw:
    poses=raw["qpos"]
    ticks=next((raw[key] for key in ("steps","qpos_step") if key in raw), None)
    if ticks is None:
        ticks=np.arange(len(poses))
    final=raw["final_qpos64"] if "final_qpos64" in raw else poses[-1]
assert len(ticks)==len(poses) and np.all(np.diff(ticks)>0)
start,end=spec.get("start",int(ticks[0])),spec.get("end",int(ticks[-1]))
if not ticks[0]<=start<end<=ticks[-1]:
    raise ValueError("Invalid trace cut; use physical milliseconds")
m=mujoco.MjModel.from_binary_path(spec["model"])
m.vis.global_.offwidth=max(480,m.vis.global_.offwidth)
m.vis.global_.offheight=max(320,m.vis.global_.offheight)
m.vis.quality.offsamples=0
m.vis.quality.shadowsize=128
data=mujoco.MjData(m)
option=mujoco.MjvOption()
option.geomgroup[3]=0
option.sitegroup[:]=0
cube=m.body("cube:middle").id
cameras=[]
for distance,elevation,offset in ((.78,-15,.055),(.36,-28,0.)):
    camera=mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=166,elevation,distance
    cameras.append((camera,np.array([0.,0.,offset])))
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",17)
repeat=spec.get("slow",1)
with mujoco.Renderer(m,height=320,width=480) as renderer:
    assert b"llvmpipe" in glGetString(GL_RENDERER).lower()
    with subprocess.Popen(["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24",
                           "-s","960x366","-r","25","-i","-","-an","-c:v","libx264","-threads","2",
                           "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(part)],
                          stdin=subprocess.PIPE) as encoder:
        for n,tick in enumerate(list(range(start,end,40))+[end]):
            if n%25==0 and (shutil.disk_usage(part.parent).free<5*2**30 or Path(spec["stop"]).exists()):
                raise InterruptedError("Render stopped at a frame boundary")
            j=min(np.searchsorted(ticks,tick),len(ticks)-1)
            i=max(0,j-1)
            if abs(ticks[i]-tick)<abs(ticks[j]-tick):
                j=i
            data.qpos[:]=final if tick==ticks[-1] else poses[j]
            mujoco.mj_normalizeQuat(m,data.qpos)
            mujoco.mj_kinematics(m,data)
            panel=Image.new("RGB",(960,366),"#132030")
            for view,(camera,offset) in enumerate(cameras):
                camera.lookat[:]=data.xpos[cube]+offset
                renderer.update_scene(data, camera=camera, scene_option=option)
                for flag in (mujoco.mjtRndFlag.mjRND_SHADOW,mujoco.mjtRndFlag.mjRND_REFLECTION):
                    renderer.scene.flags[flag]=False
                panel.paste(Image.fromarray(renderer.render()),(480*view,46))
            draw=ImageDraw.Draw(panel)
            draw.text((12,11),f"Overview | physical t={tick/1000:.3f} s | {1/repeat:g}x",font=font,fill="white")
            draw.text((492,11),"Cube close-up | synchronized",font=font,fill="white")
            frame=panel.tobytes()
            for _ in range(repeat):
                encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait()!=0:
            raise RuntimeError("Encoding failed")
subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(part),"-f","null","-"],check=True)
part.replace(destination)
