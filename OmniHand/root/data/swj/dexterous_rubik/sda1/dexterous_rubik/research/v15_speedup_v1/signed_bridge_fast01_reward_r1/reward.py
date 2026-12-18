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
