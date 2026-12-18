"""Bounded physical disturbance injection inside a rule run.

The disturbance is a ctrl offset applied for a fixed number of physics steps
starting at a fixed local step, so every variant (rule, zero residual, fast,
slow) sees the identical disturbance at the identical physical step.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Injector:
    def __init__(self, model, data, cfg: dict):
        self.model = model
        self.data = data
        self.start = int(cfg['start_step'])
        self.duration = int(cfg['duration_steps'])
        self.hold = int(cfg.get('hold_steps', 0))
        self.release = int(cfg.get('release_steps', 50))
        self.delta = np.asarray(cfg['delta'], dtype=np.float64)
        if self.delta.shape != (model.nu,):
            raise ValueError('disturbance delta must have model.nu entries')
        self.count = 0
        self.applied_steps = 0
        self.delta_absmax = 0.0

    def apply(self, model, data) -> None:
        step = self.count
        self.count += 1
        total = self.duration + self.hold + self.release
        if not (self.start <= step < self.start + total):
            return
        phase = step - self.start
        half = max(1, self.duration // 2)
        if phase < self.duration:
            gain = min(1.0, (phase + 1) / half)
        elif phase < self.duration + self.hold:
            gain = 1.0
        else:
            gain = max(0.0, (total - phase) / max(1, self.release))
        data.ctrl[:] = np.clip(data.ctrl + gain * self.delta,
                               model.actuator_ctrlrange[:, 0],
                               model.actuator_ctrlrange[:, 1])
        self.applied_steps += 1
        self.delta_absmax = max(self.delta_absmax, float(np.max(np.abs(self.delta))))

    def summary(self) -> dict:
        return dict(start_step=self.start, duration_steps=self.duration,
                    hold_steps=self.hold, release_steps=self.release,
                    applied_steps=int(self.applied_steps),
                    delta_absmax=float(self.delta_absmax),
                    nonzero_motors=int(np.flatnonzero(self.delta).size))


def install(model, main_data, cfg: dict) -> Injector:
    import mujoco
    injector = Injector(model, main_data, cfg)
    original = mujoco.mj_step

    def hooked(m, d):
        if d is main_data:
            injector.apply(m, d)
        return original(m, d)

    mujoco.mj_step = hooked
    return injector


def load(model, main_data, path: Path) -> Injector:
    return install(model, main_data, json.loads(Path(path).read_text()))
