"""Single-step shadow executor with freshness and stop gates.

For A3 ROS snapshots use a3_step.A3SingleStepExecutor. This callback-based
executor remains offline only and never publishes a hardware
command.  A complete 50x37 A3 chunk is intentionally not used here: one PPO
decision is made from one fresh feedback sample and one target is returned.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np

from .safety import SafetyError, SafetyPolicy


@dataclass(frozen=True)
class Feedback:
    qpose: np.ndarray
    timestamp_ns: int


@dataclass(frozen=True)
class StepResult:
    target: np.ndarray | None
    feedback_timestamp_ns: int
    motion_published: bool
    stopped: bool
    reason: str


class SingleStepExecutor:
    def __init__(
        self,
        *,
        mode: str = "shadow",
        max_feedback_age_ms: float = 100.0,
        safety: SafetyPolicy | None = None,
        now_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.safety = safety or SafetyPolicy(mode=mode)
        self.safety.require_shadow_or_offline()
        if max_feedback_age_ms <= 0 or not np.isfinite(max_feedback_age_ms):
            raise ValueError("max_feedback_age_ms must be positive and finite")
        self.max_feedback_age_ns = int(max_feedback_age_ms * 1_000_000.0)
        self.now_ns = now_ns
        self.stop_requested = False

    def stop(self) -> None:
        self.stop_requested = True

    def step(
        self,
        feedback: Feedback,
        target_builder: Callable[[Feedback], np.ndarray],
        *,
        publish: Callable[[np.ndarray], None] | None = None,
    ) -> StepResult:
        timestamp = int(feedback.timestamp_ns)
        if self.stop_requested:
            return StepResult(None, timestamp, False, True, "stop_requested")
        if timestamp <= 0:
            return StepResult(None, timestamp, False, True, "invalid_feedback_timestamp")
        age = self.now_ns() - timestamp
        if age < 0 or age > self.max_feedback_age_ns:
            return StepResult(None, timestamp, False, True, f"stale_feedback:{age / 1e6:.3f}ms")
        qpose = np.asarray(feedback.qpose, dtype=np.float32)
        self.safety.validate_state(qpose)
        target = np.asarray(target_builder(feedback), dtype=np.float32)
        self.safety.validate_target(target)
        # ``publish`` is accepted for integration tests but cannot be reached
        # in the current offline/shadow safety policy.
        if publish is not None:
            raise SafetyError("shadow executor refuses to publish hardware motion")
        return StepResult(target, timestamp, False, False, "shadow_target_ready")

