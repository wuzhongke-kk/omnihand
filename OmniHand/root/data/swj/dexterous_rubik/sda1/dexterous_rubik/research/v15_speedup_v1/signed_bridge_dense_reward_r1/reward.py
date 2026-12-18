"""Proposed dense signed-bridge reward, independent of the active PPO runners."""
from dataclasses import dataclass
from math import isfinite

GAMMA = .995
MAX_PROCESS_COST = .30
WEIGHTS = {
    '01_to_01': (.25, .15, .15, .10, .35),
    '01_to_05': (.35, .25, .15, .15, .10),
    '05_to_01': (.25, .15, .15, .10, .35),
    '05_to_05': (.30, .20, .15, .15, .20),
}
NAMES = ('angle', 'position', 'contact', 'motion', 'path')


@dataclass(frozen=True)
class Measurements:
    angle_deg: float
    position_mm: float
    contact_deficit: float
    motion_error: float
    path_error: float | None


def unit_interval(value):
    if not isfinite(value):
        raise ValueError('Non-finite reward measurement')
    return min(1., max(0., value))


def process_terms(edge, values, elapsed_ms, horizon_ms):
    """Integrate instantaneous errors over actual controlled time."""
    if not 0. <= elapsed_ms <= horizon_ms or horizon_ms <= 0.:
        raise ValueError('Invalid physical time in reward calculation')
    scale = MAX_PROCESS_COST * elapsed_ms / horizon_ms
    errors = [
        unit_interval(values.angle_deg / 3.),
        unit_interval(values.position_mm / 3.),
        unit_interval(values.contact_deficit),
        unit_interval(values.motion_error),
        None if values.path_error is None else unit_interval(values.path_error),
    ]
    terms = {
        name: -scale * weight * error
        for name, weight, error in zip(NAMES, WEIGHTS[edge], errors)
        if error is not None
    }
    return terms


def terminal_terms(outcome, duration_fraction=0., mean_squared_action=0.):
    completion = {None: 0., 'passed': 4., 'failed': -2., 'unsafe': -4.}[outcome]
    quality = 0.
    if outcome == 'passed':
        quality = -.10 * unit_interval(duration_fraction) - .05 * unit_interval(mean_squared_action)
    return {'completion': completion, 'quality_cost': quality}
