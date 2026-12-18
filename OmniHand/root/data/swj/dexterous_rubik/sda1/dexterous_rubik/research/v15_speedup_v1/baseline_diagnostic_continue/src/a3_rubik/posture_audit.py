"""Read-only kinematic measurements from recorded simulation states."""
import json
from pathlib import Path
import mujoco
import numpy as np


def audit(out,stride=1):
    out=Path(out)
    with np.load(out/'raw.npz') as z:states=z['qpos']
    mujoco.set_mjcb_passive(None)
    m=mujoco.MjModel.from_binary_path(str(out/'model.mjb'));d=mujoco.MjData(m)
    result=dict(sample_interval_seconds=stride*m.opt.timestep,sides={})
    for side,word in [('l','left'),('r','right')]:
        names=[word+'_wrist_'+a+'_joint' for a in ['roll','pitch','yaw']]
        idx=np.array([m.joint(n).qposadr[0] for n in names]);jids=np.array([m.joint(n).id for n in names]);wrists=states[:,idx]
        margin=np.minimum(wrists-m.jnt_range[jids,0],m.jnt_range[jids,1]-wrists)
        heights=[];lateral=[];elbow=m.body(word+'_elbow_Link').id;shoulder=m.body(word+'_shoulder_roll_Link').id
        for q in states[::stride]:
            d.qpos[:]=q;mujoco.mj_kinematics(m,d);heights.append(d.xpos[elbow,2]-d.xpos[shoulder,2]);lateral.append((1 if side=='l' else -1)*d.xpos[elbow,1])
        heights=np.array(heights)
        result['sides'][side]=dict(wrist_peak_absolute_deg=dict(zip(names,np.max(np.abs(np.degrees(wrists)),axis=0).tolist())),
            wrist_min_native_limit_margin_deg=float(np.degrees(np.min(margin))),
            max_elbow_height_above_shoulder_m=float(np.max(heights)),fraction_elbow_above_shoulder=float(np.mean(heights>0)),
            min_elbow_own_side_m=float(np.min(lateral)))
    (out/'posture.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
