"""PPO over phase rates sampled jointly at a verified 018 turn exit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

reg = Path(sys.argv[1])
cfg = json.loads(reg.read_text())
root = Path(cfg['output'])
source = Path(cfg['source'])
stop = root/'stop_requested.json'
expected_before = cfg['expected_before']
expected_after = cfg['expected_after']
started = time.monotonic()
used = dict(rollouts=0, physics_steps=0, updates=0, policy_decisions=0)
latest = None
termination = 'preflight'

def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def event(kind, **data):
    record = dict(event=kind, **data)
    with (root/'history.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')
    print(json.dumps(record, allow_nan=False), flush=True)
    write(root/'training_status.json', dict(**record, cost=used, wall_s=time.monotonic()-started))

base = json.loads(Path(cfg['base']).read_text())
for k in ('verified_prefix', 'resource_approval', 'resource_revision'):
    base.pop(k, None)

def trial(tag, rates, evaluate=False):
    directory = root/tag
    directory.mkdir()
    run = directory/'native'
    spec = dict(base, experiment=cfg['experiment'], run=cfg['run'], attempt=tag,
                output=str(run), end_tick=cfg['end_tick'], retime_recorded=not cfg.get('resume_checkpoint'), stop_at_f_entry=not evaluate,
                ppo_phase_rates=dict(zip(map(str,range(cfg['source_interval']+1,cfg['turn_interval'])),map(float,rates))),
                f_entry_reference=cfg['entry'], ppo_summary_only=True,
                source_interval=cfg['source_interval'], source_step=cfg['source_step'], turn_interval=cfg['turn_interval'],
                batch_stop_file=str(stop), dynamic_launch_allowed=True,
                authorization=cfg['authorization'])
    spec['identity'] = base['identity'] | cfg['identity']
    spec['budget'] = dict(base['budget'], new_physics_steps=20000, new_wall_seconds=360,
                          free_floor_bytes=5368709120, output_max_bytes=33554432)
    registration=directory/'registration.json'
    write(registration,spec)
    worker_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with (directory/'worker.log').open('x') as stream:
        subprocess.run([cfg['physics_python'],'-B',cfg['runner'],'--registration',str(registration),
                        '--restore-snapshot',str(source)], stdout=stream,stderr=subprocess.STDOUT,env=worker_env)
    result_path=run/'result.json'
    d=json.loads(result_path.read_text()) if result_path.is_file() else {}
    port=d.get('ppo_f_port')
    boundary={b['interval']: b for b in d.get('boundaries',[])}
    entry=boundary.get(cfg['turn_interval']-1)
    turn=next((e for e in d.get('original_events',[]) if e.get('kind')==f'layer {cfg["turn"]}'),None)
    hard=bool(d.get('native_speed_compliant')) and not any(d.get(k) for k in
        ('state_resets_after_time0','safety_limits_changed','original_event_failures','failure'))
    gate=entry is not None and port is not None and port['cube_m']<=.003 and port['cube_deg']<=3 and (
        all(p<=.003 and a<=3 for p,a in port['wrist_errors'])) and port['min_pad_n']>=.5
    native_entry_ok=bool(hard and entry is not None and port is not None
                         and (evaluate or d.get('final_state')==expected_before))
    entry_ok=bool(native_entry_ok and gate)
    native_f_ok=bool(native_entry_ok and evaluate and cfg['turn_interval'] in boundary
              and d.get('final_state')==expected_after and turn and turn.get('passed')
              and turn.get('angle_error_deg',float('inf'))<=3)
    return dict(tag=tag, rates=list(map(float,rates)), entry_ok=entry_ok, f_ok=entry_ok and native_f_ok,
                native_entry_ok=native_entry_ok, native_f_ok=native_f_ok,
                entry_steps=entry['physics_step'] if entry else None, port=port,
                reached=max(boundary,default=cfg['source_interval']), steps=d.get('new_physics_steps',0),
                error=d.get('failure') or (None if d else 'no native result'), path=str(result_path),
                native_peak=d.get('native_speed_peak'))

def account(rows):
    used['rollouts']+=len(rows)
    used['physics_steps']+=sum(r['steps'] for r in rows)

def block(prefix, rates, evaluate=False):
    if stop.exists():
        raise InterruptedError('stop requested')
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        rows=list(pool.map(lambda x: trial(f'{prefix}_{x[0]:02d}',x[1],evaluate),enumerate(rates,1)))
    account(rows)
    if stop.exists():
        raise InterruptedError('stop requested')
    return rows

def reward(row):
    elapsed_ratio = (row['entry_steps'] or cfg['baseline_steps'])/cfg['baseline_steps']
    if row['entry_ok']:
        return 4.+4.*(1.-elapsed_ratio)
    if row['native_entry_ok']:
        port=row['port']
        normalized_errors=[port['cube_m']/.003, port['cube_deg']/3.,
                           max(0., .5-port['min_pad_n'])/.5+1.]
        for position, angle in port['wrist_errors']:
            normalized_errors.extend((position/.003, angle/3.))
        excess=sum(min(max(x-1., 0.), 4.) for x in normalized_errors)
        return 1.-.15*excess-.10*min(elapsed_ratio,2.)
    return -4.+.25*(row['reached']-cfg['source_interval'])

def rates_from(samples):
    action=np.tanh(samples)
    return 1.+np.where(action>=0.,.65,.20)*action

def main():
    global latest, termination
    if not json.loads(subprocess.check_output(['python3',base['storage_check']]))['ok']:
        raise RuntimeError('storage check failed')
    for file, sha in cfg['identity'].items():
        with open(file,'rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
                raise RuntimeError(f'identity changed: {file}')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('exactly one CUDA device must be available')
    torch.cuda.set_per_process_memory_fraction(.012, 0)
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    device=torch.device('cuda:0')
    # With a single frozen start, the policy is a learned Gaussian over the six
    # phase-rate setpoints. Contact gates still close the loop inside each phase.
    phases=cfg['turn_interval']-cfg['source_interval']-1
    mean=torch.nn.Parameter(torch.zeros(phases,device=device))
    log_std=torch.nn.Parameter(torch.full((phases,),-.85,device=device))
    critic=torch.nn.Parameter(torch.tensor(0.,device=device))
    opt=torch.optim.Adam([mean,log_std,critic],lr=.055)
    if cfg.get('resume_checkpoint'):
        checkpoint=torch.load(cfg['resume_checkpoint'],map_location='cpu')
        with torch.no_grad():
            mean.copy_(checkpoint['mean'])
            log_std.copy_(checkpoint['log_std'])
            critic.copy_(checkpoint['critic'])
        opt.load_state_dict(checkpoint['optimizer'])
        torch.random.set_rng_state(checkpoint['rng'])
        torch.cuda.set_rng_state(checkpoint['cuda_rng'])
    event('cuda_ready', device=torch.cuda.get_device_name(0), physical_gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    zero=block('zero',[np.ones(phases)],True)[0]
    event('zero_equivalence', row=zero, original_bridge_steps=cfg['baseline_steps'])
    if not zero['native_f_ok']:
        termination='zero_control_failed'
        return
    event('training_started', budget=cfg['budget'], target_steps=cfg['target_steps'])
    for update in range(1,cfg['budget']['ppo_updates']+1):
        if (time.monotonic()-started+370)>=cfg['budget']['wall_s']:
            termination='wall_budget'
            return
        with torch.no_grad():
            old=torch.distributions.Normal(mean,log_std.exp())
            samples=old.sample((cfg['batch'],))
            old_logp=old.log_prob(samples).sum(-1)
        rows=block(f'train_{update:03d}',rates_from(samples.cpu().numpy()))
        used['policy_decisions']+=len(rows)
        with torch.no_grad():
            returns=torch.tensor([reward(r) for r in rows],device=device)
            advantages=returns-critic
            advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1.e-8)
        for _ in range(4):
            dist=torch.distributions.Normal(mean,log_std.exp())
            logp=dist.log_prob(samples).sum(-1)
            ratio=(logp-old_logp).exp()
            loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
            loss=loss+.25*(critic-returns).square().mean()-.02*dist.entropy().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_std.clamp_(-3.,-.35)
                if ((ratio-1)-(logp-old_logp)).mean().item()>.03:
                    break
        used['updates']=update
        deterministic=rates_from(mean.detach().cpu().numpy())
        ckpt=root/f'checkpoint_{update:03d}.pt'
        torch.save(dict(update=update,mean=mean.detach().cpu(),log_std=log_std.detach().cpu(),
                        critic=critic.detach().cpu(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),deterministic_rates=deterministic.tolist()),ckpt)
        latest=str(ckpt)
        event('ppo_update', update=update, checkpoint=latest,
              batch=[dict(**r,reward=reward(r)) for r in rows], rates=deterministic.tolist())
        if update != 1 and update % 4 and update != cfg['budget']['ppo_updates']:
            continue
        checks=block(f'eval_{update:03d}',[deterministic]*5,True)
        passing=sum(r['f_ok'] for r in checks)
        qualifying=sum(r['f_ok'] and r['entry_steps']<=cfg['target_steps'] for r in checks)
        event('deterministic_evaluation', update=update, checkpoint=latest,
              passing=passing, raw_f_passes=sum(r['native_f_ok'] for r in checks),
              qualifying=qualifying, count=5, rows=checks)
        if qualifying>=cfg["minimum_deterministic_passes"]:
            termination='target_met'
            return
    termination='registered_update_budget'

try:
    main()
except InterruptedError:
    termination='stop_requested'
except BaseException:
    termination='error'
    raise
finally:
    write(root/'terminal.json',dict(status=termination,checkpoint=latest,cost=used,wall_s=time.monotonic()-started))
