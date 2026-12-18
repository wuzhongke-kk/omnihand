import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(sys.argv[1])
deadline=time.monotonic()+2200
names=('ur_d_receive','ur_d_bridge')
while time.monotonic()<deadline and not (root/'stop_requested.json').exists():
    results={}
    for name in names:
        p=root/name/'result.json'
        if p.is_file():
            results[name]=json.loads(p.read_text())
    if len(results)==len(names):
        break
    time.sleep(10)
else:
    raise RuntimeError('No terminal simulation pair within the registered wait')
passes={k:v for k,v in results.items() if v['physical_full_solve'] and not v['failure']
        and v['native_speed_compliant'] and not v['original_event_failures'] and not v['state_resets_after_time0']}
if not passes:
    print(json.dumps({k:v.get('failure') for k,v in results.items()}),flush=True)
    raise RuntimeError('No validated full simulation')
selected=min(passes,key=lambda k:passes[k]['new_physics_steps'])
summary={'selected':selected,'alternatives':{k:{x:v.get(x) for x in
    ('failure','physical_s','native_speed_compliant','original_event_failures','physical_full_solve')} for k,v in results.items()}}
(root/'video_selection.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name('render.py')),str(root),selected],check=True)
