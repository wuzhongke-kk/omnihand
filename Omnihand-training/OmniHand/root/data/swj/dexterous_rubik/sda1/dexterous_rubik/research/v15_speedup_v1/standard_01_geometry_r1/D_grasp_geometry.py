import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import mujoco,numpy as np
p=Path.cwd()
reg=json.loads((p/"D_bridge_registration.json").read_text())
sys.path[:0]=[reg["backend"]+"/src",reg["snapshot_module"]]
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState
from a3_rubik.mission import SolveMission,PlanningFailure
from snapshot_io import load_snapshot
ref=Path(reg["closed_hand_reference"])
source=Path(reg["source"])
result=Path(reg["output"])/"result.json"
assert json.loads(result.read_text())["reason"]=="no collision-free native wrist sector for D"
out=Path(reg["output"]).with_name("standard_01_to_05_D_grasp_geo001")
out.mkdir(exist_ok=False)
files=(p/"D_grasp_geometry.py",source,ref,result,Path(reg["model"]),Path(reg["initial"]))
ident={}
for f in files:
 with f.open("rb") as stream:ident[str(f)]=hashlib.file_digest(stream,"sha256").hexdigest()
(out/"registration.json").write_text(json.dumps(dict(run=out.name,attempt=1,physics=0,training_decisions=0,
 scope="Endpoint and complete turn-arc candidate geometry from actual D Port01 exit; access path and physical closure are unvalidated.",identity=ident),indent=2))
m=mujoco.MjModel.from_binary_path(reg["model"])
d=mujoco.MjData(m)
base,_=load_snapshot(source)
target,_=load_snapshot(ref)
with np.load(reg["initial"]) as calibration:
 for side in ("l","r"):
  for name,point in zip(("thumb","index"),calibration[f"{side}_contact_sites"]):
   m.site_pos[m.site(f"{side}_{name}_grip").id]=point
cube=CubeState(m)
ctrl=Controller(m,d)
def mission(data):
 return SolveMission(SimpleNamespace(m=m,d=data,control=Controller(m,data),cube=cube,target=data.qpos.copy()),None)
d.qpos[:]=base["qpos64"]
mujoco.mj_forward(m,d)
original=mission(d)
original.station=original.frame("D")
rows=[]
for spin in (180.,90.,0.,270.,175.,185.,85.,95.):
 if (out/"stop_requested.json").exists():break
 goal,R=original.grasp_goal("r","D",spin)
 q,er,ar=ctrl.arm_ik("r",goal,R,d.qpos[ctrl.armq["r"]],attempts=16)
 row=dict(spin=spin,ik_mm=er*1000,ik_rotation_rad=ar,passed=False)
 if er<=.0025 and ar<=.025:
  tmp=mujoco.MjData(m)
  tmp.qpos[:]=d.qpos
  tmp.qpos[ctrl.armq["r"]]=q
  tmp.qpos[ctrl.handq["r"]]=target["qpos64"][ctrl.handq["r"]]
  ctrl.couple(tmp.qpos)
  mujoco.mj_forward(m,tmp)
  candidate=mission(tmp)
  candidate.station=original.station
  try:
   path=candidate.stroke_path("D",True)
   row.update(passed=True,nodes=len(path),right_arm_q=q.tolist())
  except PlanningFailure as exc:
   row["reason"]=str(exc)
 rows.append(row)
 temp=out/"result.tmp"
 temp.write_text(json.dumps(dict(physics=0,training_decisions=0,candidates=rows,
    qualified=sum(i["passed"] for i in rows)),indent=2))
 temp.replace(out/"result.json")
 print(json.dumps(row),flush=True)

