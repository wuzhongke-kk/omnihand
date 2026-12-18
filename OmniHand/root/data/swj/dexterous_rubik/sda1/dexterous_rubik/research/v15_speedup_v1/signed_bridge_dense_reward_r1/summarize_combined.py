"""Pair arm traces by physical milliseconds; never pad a completed episode."""
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

from reward import Measurements, process_terms

root=Path('/data/sda1/dexterous_rubik')
cfg=json.loads(Path(sys.argv[1]).read_text())
out=Path(cfg['output'])
fields=tuple(Measurements.__annotations__)
names=('angle','position','contact','motion','path')
checkpoints=(40,80,100,200,400,800,1600,3000,6000,12000,14000)
comparisons=[]
bridge_only=out.with_name('signed_dense_reward_bridge_only001')
bridge_cases={'01-01-pp','05-01-mm','05-01-pm'}
case_status={}
for key,case in sorted(cfg['cases'].items()):
    folder=(bridge_only if key in bridge_cases else out)/key
    status=folder/'status.json'
    if not status.exists():continue
    state=json.loads(status.read_text())
    case_status[key]={k:state[k] for k in ('state','bridge_physics','tail_physics','wall_seconds')}
    for variant in ('nominal','perturbed'):
        zero_file=folder/f'{variant}_zero.json'
        if not zero_file.exists():continue
        zero=json.loads(zero_file.read_text())
        a={x['ms']:x for x in zero['series'] if x['ms']}
        for mode in ('correct','opposite'):
            file=folder/f'{variant}_{mode}.json'
            if not file.exists():continue
            trial=json.loads(file.read_text())
            b={x['ms']:x for x in trial['series'] if x['ms']}
            common=sorted(set(a)&set(b))
            diffs={k:[] for k in fields}
            part=Counter()
            for t in common:
                av,bv=[{f:side[t][f] for f in fields} for side in (a,b)]
                for k in fields:
                    if av[k] is not None and bv[k] is not None:
                        diffs[k].append(bv[k]-av[k])
                    else:
                        av[k]=bv[k]=None
                first=process_terms(case['edge'],Measurements(**av),10,zero['horizon_ms'])
                second=process_terms(case['edge'],Measurements(**bv),10,trial['horizon_ms'])
                for k in first:part[k]+=second[k]-first[k]
            comparisons.append(dict(case=key,variant=variant,mode=mode,tail_measured=key not in bridge_cases,common_ms=len(common)*10,
                measured_intervals={k:len(v) for k,v in diffs.items()},
                mean_diff={k:sum(v)/len(v) if v else None for k,v in diffs.items()},dense_diff=dict(part),
                dense_total=sum(part.values()),
                motion_saturation={label:sum(x[t]['motion_error']>=1 for t in common)/len(common)
                                   for label,x in [('zero',a),('trial',b)]} if common else None,
                same_time={str(t):{f:[a[t][f],b[t][f]] for f in ('angle_deg','position_mm','stable_ms','left_pad_n','right_pad_n','layer_alignment_deg')}
                           for t in checkpoints if t in a and t in b},
                zero_pass=zero['result'].get('full_skill_pass') if key not in bridge_cases else None,
                trial_pass=trial['result'].get('full_skill_pass') if key not in bridge_cases else None,
                old_discounted_diff=trial['old_discounted']-zero['old_discounted'] if key not in bridge_cases else None,
                new_discounted_diff=trial['new_discounted']-zero['new_discounted'] if key not in bridge_cases else None))
print('complete:',sum(x['state']=='complete' for x in case_status.values()),'/ 12; paired:',len(comparisons),'/ 48')
for x in comparisons:
    if x['mode']=='correct':
        m=x['mean_diff']
        print(x['case'],x['variant'],x['common_ms'],round(m['angle_deg'],4),round(m['position_mm'],4),
              round(m['contact_deficit'],4),round(m['motion_error'],4),
              round(m['path_error'],4) if m['path_error'] is not None else None,
              round(x['dense_total'],6),x['zero_pass'],x['trial_pass'])
if len(sys.argv)>2:
    assert len(case_status)==12 and len(comparisons)==48
    assert all(x['state']=='complete' for x in case_status.values())
    assert json.loads(subprocess.check_output(['python3',str(root/'manifests/check_storage.py')]))['ok']
    with Path(sys.argv[2]).open('x') as destination:
        json.dump(dict(states=case_status,pairs=comparisons),destination,indent=2)
        destination.write('\n')
