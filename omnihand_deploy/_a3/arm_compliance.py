"""Require verified MDU gravity compensation before advancing robot targets."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import threading
import time

from .compliance_rpc import DEFAULT_HOST
from .compliance_rpc import DEFAULT_PORT
from .compliance_rpc import ComplianceClient
from .compliance_rpc import ComplianceError


class ArmComplianceGuard:
    """RPCs run off the action thread; target checks only inspect cached state.

    This is the global MDU arm-compliance switch, including for single-arm tasks.
    Closing the guard deliberately leaves compensation enabled.
    """

    def __init__(self, client: ComplianceClient, *, poll_interval_s: float = 0.5, audit_path: Path | None = None):
        if not math.isfinite(poll_interval_s) or poll_interval_s <= 0:
            raise ValueError("compliance poll interval must be finite and positive")
        self.client = client
        self.poll_interval_s = poll_interval_s
        self.max_status_age_s = poll_interval_s + client.request_timeout_s + 0.5
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._closed = False
        self._checked_at = None
        self._state = None
        self._fault = "gravity compensation has not been verified"
        self._audit = audit_path.open("a", encoding="utf-8", buffering=1) if audit_path else None

    def _record(self, event, **values):
        if self._audit:
            self._audit.write(
                json.dumps(
                    {
                        "event": event,
                        "wall_time": time.time(),
                        "monotonic_ns": time.monotonic_ns(),
                        **values,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    def snapshot(self):
        with self._lock:
            return {
                "mode": "gravity-compliance",
                "scope": "global_mdu_arms",
                "endpoint": self.client.base_url,
                "enabled": self._state.enabled if self._state else None,
                "raw": self._state.raw if self._state else None,
                "fault": self._fault,
                "checked_monotonic_s": self._checked_at,
                "poll_interval_s": self.poll_interval_s,
                "request_timeout_s": self.client.request_timeout_s,
                "max_status_age_s": self.max_status_age_s,
                "exit_policy": "leave_enabled",
            }

    def _accept(self, state, event, started):
        fault = None if state.enabled else "MDU gravity compensation is disabled"
        with self._lock:
            previous_fault = self._fault
            self._state = state
            # Age from request start, so a slow RPC never looks freshly sampled.
            self._checked_at = started
            self._fault = fault
        self._record(
            event, enabled=state.enabled, raw=state.raw, request_ms=(time.monotonic() - started) * 1000, fault=fault
        )
        if fault and fault != previous_fault:
            logging.error("gravity-compliance: %s; target advancement blocked", fault)
        elif previous_fault and not fault:
            logging.info("gravity-compliance verified enabled endpoint=%s", self.client.base_url)

    def _failed(self, error, event):
        fault = f"gravity compensation status unavailable: {error}"
        with self._lock:
            previous_fault = self._fault
            self._fault = fault
        self._record(event, error=str(error), enabled=None)
        if previous_fault != fault:
            logging.error("%s; target advancement blocked", fault)

    def prepare(self, *, read_only=False):
        """Verify before publishers exist; validation never changes MDU state."""
        try:
            started = time.monotonic()
            state = self.client.status()
            self._accept(state, "startup_check", started)
            if not state.enabled and not read_only:
                self._record("enable_requested")
                self.client.set_enabled(True)
                # An independent read confirms the resulting state, not just the enable ACK.
                started = time.monotonic()
                state = self.client.status()
                self._accept(state, "enable_verified", started)
            self.assert_enabled()
        except Exception as error:
            self._failed(error, "startup_failed")
            raise
        return self.snapshot()

    def poll_once(self):
        try:
            started = time.monotonic()
            self._accept(self.client.status(), "status", started)
        except Exception as error:
            self._failed(error, "status_failed")

    def start(self):
        self.assert_enabled()
        if self._thread is not None:
            raise RuntimeError("gravity compensation monitor already started")
        self._thread = threading.Thread(target=self._monitor, name="a3-gravity-monitor", daemon=True)
        self._thread.start()

    def _monitor(self):
        while not self._stop.wait(self.poll_interval_s):
            self.poll_once()

    def assert_enabled(self):
        with self._lock:
            fault, checked_at = self._fault, self._checked_at
        if self._stop.is_set():
            raise ComplianceError("gravity compensation monitor is stopped")
        if fault:
            raise ComplianceError(fault)
        if checked_at is None or time.monotonic() - checked_at > self.max_status_age_s:
            raise ComplianceError("gravity compensation status is stale; target advancement blocked")

    def close(self):
        if self._closed:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.client.request_timeout_s + 1.0)
            if self._thread.is_alive():
                # Keep its audit handle valid if the HTTP stack exceeds its timeout.
                logging.error("gravity monitor did not stop within timeout")
                return
        self._record("monitor_stopped", last_status=self.snapshot(), disabled_on_exit=False)
        if self._audit:
            self._audit.close()
        self._closed = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--request-timeout", type=float, default=1.0)
    parser.add_argument(
        "--ensure-enabled",
        action="store_true",
        help="enable if necessary, verify, and leave enabled; no motion publishers",
    )
    parser.add_argument("--audit-path", type=Path)
    args = parser.parse_args()
    guard = ArmComplianceGuard(ComplianceClient(args.host, args.port, args.request_timeout), audit_path=args.audit_path)
    try:
        result = guard.prepare(read_only=not args.ensure_enabled)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        guard.close()


if __name__ == "__main__":
    main()
