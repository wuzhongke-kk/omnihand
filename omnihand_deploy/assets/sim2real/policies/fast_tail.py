"""Scope the signed 01 timing to the fixed flip tail of a PPO evaluation."""
from contextlib import contextmanager

from retime import install


@contextmanager
def fixed_fast_01(mission, parameters):
    execute, finger_move, hold = mission.execute, mission.finger_move, mission.hold
    install(mission, parameters)
    try:
        yield
    finally:
        mission.execute = execute
        mission.finger_move = finger_move
        mission.hold = hold
