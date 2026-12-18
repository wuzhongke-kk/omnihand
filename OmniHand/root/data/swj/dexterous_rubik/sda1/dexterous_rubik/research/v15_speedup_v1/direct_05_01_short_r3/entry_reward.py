import math

GAMMA=.995
GAE_LAMBDA=.98

def normalized_error(error, scale):
    magnitude = abs(float(error))
    return magnitude / (magnitude + scale)

def potential(position_m, angle_rad, left_n, right_n, retreat_m, goal_m):
    # The release bonus vanishes when neither finger pair can support the cube.
    support=min(max(left_n,0.)/.5,1.)
    unload=1.-min(max(right_n,0.)/6.,1.)
    return dict(pose=-.5*normalized_error(position_m,.003)-.5*normalized_error(angle_rad,math.radians(3.)),
                left_hold=support,right_unload=support*unload,
                retreat=max(0.,1.-abs(retreat_m/goal_m-1.)))

def reward_terms(previous, current, *, position_m, angle_deg, stable_ms, last_stable_ms,
                 effort, success, failure, timeout):
    terms={}
    for name in ('pose','left_hold','right_unload','retreat'):
        weight=.00125 if name=="right_unload" else .0004
        terms[name]=weight*(current[name]-previous[name])
    terms['position_cost']=-.001*normalized_error(position_m,.003)
    terms['angle_cost']=-.001*normalized_error(angle_deg,3.)
    terms["supported_unload"] = .0015 * current["right_unload"] if position_m <= .003 and angle_deg <= 3. else 0.
    terms["dwell"]=.001*min(stable_ms,100)/100.
    terms['time']=-.0002
    terms['effort']=-.0001*min(effort,1.)
    supported_at_end=current['left_hold']>=1.
    terms['terminal']=8. if success else -12. if failure or (timeout and not supported_at_end) else -1. if timeout else 0.
    return terms

