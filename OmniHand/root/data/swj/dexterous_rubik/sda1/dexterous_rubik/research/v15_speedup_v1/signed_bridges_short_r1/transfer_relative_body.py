from relative_target import relative_delta, signed_goal

references = json.loads(Path(cfg['signed_ports']).read_text())['references']
delta = relative_delta(references['F'], references['U'])
rows = []
physics = 0
seen = set()

def report(state):
    ns['write'](out/'status.json', dict(state=state, rows=rows, physics=physics, training_decisions=0,
        checkpoint_input_size=len(env.obs()), waiting_on_sources=len(cfg['sources'])-len(seen)))

def terminal(path):
    try:
        row = json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        return None
    return row if row['state'] in ('passed','failed') else None

def source_cases(spec, label):
    result = terminal(Path(spec['result']))
    if result is None:
        return None
    if result['state']!='passed':
        return dict(capture=label, disposition='no_qualified_live_turn_exit', reason=result['reason'])
    port = next(p for p in result['ports'] if p['interface']=='05_exit')
    return Path(spec['result']).parent/port['path']

def replay(label, snap, sign):
    global physics
    env.source,env.meta=load_snapshot(snap)
    env.expected=env.meta['facelets']
    obs=env.reset()
    start_pos=env.goal_center.copy()
    start_rot=env.goal
    env.carry_center,env.carry_goal=signed_goal(start_pos,start_rot,delta,sign)
    info={}
    spent_total=0
    for _ in range(100):
        if stopped():break
        with torch.no_grad():
            action=actor(torch.as_tensor(obs)).tanh().numpy()
        obs,_,done,spent,info=env.step_policy(action)
        physics+=spent
        spent_total+=spent
        if done:break
    if info.get('passed',False):
        save_snapshot(out/f'{label}_{"p" if sign=="+" else "m"}_01_entrance.npz',
            dict(integration=integration_state(env.model,env.data),qpos64=env.data.qpos.copy(),
                 qvel64=env.data.qvel.copy(),command=env.control.command.copy()),
            dict(chest_history=env.meta['chest_history'],passed=True,source=str(snap),
                 target_center=env.carry_center.tolist(),target_rotation=env.carry_goal.as_matrix().tolist(),sign=sign))
    return dict(capture=label,initial_reference=str(snap),previous_layer_token=env.meta['token'],
                signed_next='01'+sign,physics=spent_total,
                disposition='entry_and_relative_carry_geometry_passed' if info.get('passed',False) else 'entry_not_qualified',
                target_center_m=env.carry_center.tolist(),target_rotation=env.carry_goal.as_matrix().tolist(),legacy_result=info)

report('policy_loaded_relative_target')
while not stopped() and len(seen)<len(cfg['sources']):
    for label,spec in cfg['sources'].items():
        if label in seen or stopped():continue
        src=source_cases(spec,label)
        if src is None:continue
        seen.add(label)
        if isinstance(src,dict): rows.append(src)
        else:
            for sign in ('+','-'):
                if stopped():break
                try: rows.append(replay(label,src,sign))
                except (ValueError,RuntimeError) as exc:
                    rows.append(dict(capture=label, signed_next='01'+sign, disposition='not_run',reason=str(exc)))
                report('relative_actor_transfer')
    if len(seen)<len(cfg['sources']) and not stopped():
        time.sleep(2)
report('stopped' if stopped() else 'transfer_checked')
