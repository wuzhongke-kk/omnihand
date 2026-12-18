"""Rebalanced dense bridge reward. Native termination and safety stay unchanged."""
from dataclasses import dataclass
from math import isfinite

GAMMA=.995
EARLY_WINDOW_MS=300
EARLY_COST=.20
FULL_WINDOW_COST=.10
ENDPOINT_COST=.22
WEIGHTS={
 '01_to_01':(.25,.15,.15,.10,.35),
 '01_to_05':(.35,.25,.15,.15,.10),
 '05_to_01':(.25,.15,.15,.10,.35),
 '05_to_05':(.30,.20,.15,.15,.20),
}
NAMES=('angle','position','contact','motion','path')
EFFORT_CAP=.001

@dataclass(frozen=True)
class Measurements:
    angle_deg:float
    position_mm:float
    contact_deficit:float
    motion_error:float
    path_error:float|None
    layer_alignment_deg:float|None=None

def unit(value):
    if not isfinite(value):raise ValueError('Non-finite reward measurement')
    return min(1.,max(0.,value))

def pose_error(value):
    if not isfinite(value):raise ValueError('Non-finite pose error')
    x=max(0.,value/3.)
    return .80*x if x<=1. else 1.-.20/x

def process_terms(edge, values, elapsed_ms, horizon_ms, at_ms):
    if not 0.<=elapsed_ms<=horizon_ms or horizon_ms<=0:
        raise ValueError('Invalid physical time')
    start_ms=at_ms-elapsed_ms
    early_ms=max(0.,min(at_ms,EARLY_WINDOW_MS)-max(0.,start_ms))
    scale=FULL_WINDOW_COST*elapsed_ms/horizon_ms+EARLY_COST*early_ms/EARLY_WINDOW_MS
    angle=pose_error(values.angle_deg)
    if edge.endswith('_05') and values.layer_alignment_deg is not None:
        angle=.85*angle+.15*pose_error(values.layer_alignment_deg)
    errors=(angle,pose_error(values.position_mm),unit(values.contact_deficit),
            unit(values.motion_error),None if values.path_error is None else unit(values.path_error))
    return {name:-scale*weight*error for name,weight,error in zip(NAMES,WEIGHTS[edge],errors) if error is not None}

def terminal_terms(outcome,duration_fraction=0.,mean_squared_action=0.,endpoint=None):
    completion={None:0.,'passed':4.,'failed':-2.,'unsafe':-4.}[outcome]
    cost=0.
    if outcome=='passed':
        cost=-.10*unit(duration_fraction)-EFFORT_CAP*unit(mean_squared_action)
    # Actual whole-cube precision at handoff is graded even below all pass
    # thresholds. Keep the native full-skill verdict as the terminal category.
    endpoints=0. if endpoint is None or outcome is None else -ENDPOINT_COST*(
        .60*pose_error(endpoint.angle_deg)+.40*pose_error(endpoint.position_mm))
    return dict(completion=completion,quality_cost=cost,endpoint_pose=endpoints)


def entry_terms(values, seconds_ms, horizon_ms, at_ms, joint_speed, wrist_error, stable_ms):
    """Charge actual gate deficits over physical time with the original .30 cap."""
    early_ms = max(0, min(at_ms, EARLY_WINDOW_MS) - max(0, at_ms - seconds_ms))
    scale = FULL_WINDOW_COST * seconds_ms / horizon_ms + EARLY_COST * early_ms / EARLY_WINDOW_MS
    angle = pose_error(values.angle_deg)
    if values.layer_alignment_deg is not None:
        angle = .85 * angle + .15 * pose_error(values.layer_alignment_deg)
    readiness = (1. - unit(stable_ms / 100.)) if at_ms >= 100 else 0.
    return {
        'angle': -.20 * scale * angle,
        'position': -.20 * scale * pose_error(values.position_mm),
        'contact': -.18 * scale * unit(values.contact_deficit),
        'motion': -.07 * scale * unit(values.motion_error),
        'joint_settle': -.20 * scale * unit((joint_speed - .05) / .15),
        'wrist_gate': -.10 * scale * unit(wrist_error / .12),
        'continuous_stability': -.05 * scale * readiness,
    }


def stability_progress(previous_ms, current_ms, terminal):
    before = unit(previous_ms / 100.)
    after = 0. if terminal else unit(current_ms / 100.)
    return .06 * (GAMMA * after - before)


def flip_terms(values, elapsed_ms, horizon_ms, at_ms, joint_speed, retreat_mm, stable_ms):
    """Use actual left support / right release and the same signed pose as observations."""
    early_ms = max(0, min(at_ms, EARLY_WINDOW_MS) - max(0, at_ms - elapsed_ms))
    scale = FULL_WINDOW_COST * elapsed_ms / horizon_ms + EARLY_COST * early_ms / EARLY_WINDOW_MS
    target_retreat = 20. * unit((at_ms - 240.) / 1350.)
    settling_weight = unit((at_ms - 400.) / 1000.)
    return {
        'angle': -.25 * scale * pose_error(values.angle_deg),
        'position': -.15 * scale * pose_error(values.position_mm),
        'contact': -.15 * scale * unit(values.contact_deficit),
        'motion': -.05 * scale * unit(values.motion_error),
        'joint_settle': -.20 * scale * settling_weight * unit((joint_speed - .05) / .15),
        'retreat_deficit': -.15 * scale * unit((target_retreat - retreat_mm) / 20.),
        'continuous_stability': -.05 * scale * settling_weight * (1. - unit(stable_ms / 100.)),
    }
