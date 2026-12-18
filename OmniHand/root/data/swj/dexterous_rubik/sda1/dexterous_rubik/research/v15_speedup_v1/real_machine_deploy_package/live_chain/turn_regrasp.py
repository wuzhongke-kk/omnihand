"""Live, reusable right-hand regrasp to enter a signed layer turn."""

from dataclasses import dataclass
from typing import Literal


Trigger = Literal['initial_turn', 'same_face_repeat', 'live_wrist_mismatch']


@dataclass(frozen=True)
class TurnEntry:
    elapsed_ms: int
    wrist_spin_deg: float
    peak_speed: float
    peak_penetration_mm: float
    trigger: Trigger


def prepare_turn_entry(run, face, clockwise, expected_facelets, *, retime, parameters, trigger: Trigger):
    """Prepare a live 05 entry using the existing motion and stability checks.

    The caller supplies the currently integrated run. This skill moves only
    through native motor commands and leaves the resulting state in that run.
    Native planning and safety exceptions propagate to the caller.
    """
    mission = run.mission
    start = run.d.time
    mission.station = mission.frame(face)
    with retime(mission, parameters):
        mission.right_ready(face, clockwise)
    run.stable(expected_facelets, 'dual')
    return TurnEntry(
        elapsed_ms=round((run.d.time-start)*1000),
        wrist_spin_deg=float(mission.right_spin),
        peak_speed=float(run.peak_speed),
        peak_penetration_mm=float(run.peak_penetration*1000),
        trigger=trigger,
    )
