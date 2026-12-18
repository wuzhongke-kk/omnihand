"""Require the frozen old batch's full 0 / 512 / 1024 results before comparison."""
from pathlib import Path
import json
import sys

registration=Path(sys.argv[1])
cfg=json.loads(registration.read_text())
base=Path(cfg['output'])
rows={}
waiting=[]
for key in cfg['cases']:
    file=base/key/'status.json'
    if not file.is_file():
        waiting.append(key)
        continue
    result=json.loads(file.read_text())
    if result['state']!='short_complete' or result['decisions']!=1024:
        waiting.append(key)
        continue
    evaluations={x['decisions']:x for x in result['evaluations']}
    if set(evaluations)!={0,512,1024}:
        raise ValueError(f'{key}: missing or extra evaluation checkpoint')
    first=evaluations[0]['rows']
    comparisons=[]
    for count in (512,1024):
        for a,b in zip(first,evaluations[count]['rows'],strict=True):
            assert a['variant']==b['variant'],key
            ref={sample['ms']:sample for sample in a['same_time']}
            measured={sample['ms']:sample for sample in b['same_time']}
            fields=('angle_deg','position_mm','layer_alignment_deg','stable_ms','left_pad_n','right_pad_n')
            same_time={t:{f:measured[t][f]-ref[t][f] for f in fields} for t in sorted(ref.keys()&measured.keys())}
            comparisons.append(dict(at=count,variant=a['variant'],same_time=same_time,
                     full_before=a['full_skill_pass'],full_after=b['full_skill_pass'],
                     discounted_before=a['discounted_reward'],discounted_after=b['discounted_reward'],
                     parts_before=a['reward_terms'],parts_after=b['reward_terms']))
    rows[key]=comparisons
print(json.dumps(dict(completed=sorted(rows),waiting=sorted(waiting),comparisons=rows) if not waiting else
                 dict(completed=sorted(rows),waiting=sorted(waiting))))
