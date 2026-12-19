"""Small standard-library client for the MDU arm-compliance RPC."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
import json
import math
import os
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_HOST = os.environ.get("ARM_COMPLIANCE_HOST", "10.42.10.12")
DEFAULT_PORT = int(os.environ.get("ARM_COMPLIANCE_PORT", "56322"))
SERVICE = "aimdk.protocol.MotionControlMotionService"
SUCCESS_STATE = "CommonState_SUCCESS"


class ComplianceError(RuntimeError):
    """Raised when the MDU compliance RPC fails or returns an unknown state."""


@dataclass(frozen=True)
class ComplianceState:
    enabled: bool
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return "enabled" if self.enabled else "disabled"


class ComplianceClient:
    """Query and change the global A3 arm compliance state."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        request_timeout_s: float = 3.0,
    ) -> None:
        if not str(host).strip():
            raise ValueError("compliance host cannot be empty")
        if not 1 <= int(port) <= 65535:
            raise ValueError("compliance port must be in [1,65535]")
        if not math.isfinite(request_timeout_s) or request_timeout_s <= 0.0:
            raise ValueError("compliance request timeout must be positive")
        self.base_url = f"http://{str(host).strip()}:{int(port)}/rpc/{SERVICE}"
        self.request_timeout_s = float(request_timeout_s)

    @staticmethod
    def _header() -> dict[str, Any]:
        now = datetime.now(UTC)
        return {
            "timestamp": {
                "seconds": int(now.timestamp()),
                "nanos": now.microsecond * 1000,
                "ms_since_epoch": int(now.timestamp() * 1000),
            },
            "control_source": "ControlSource_SAFE",
            "uuid": "",
            "trace_id": "user_PI05Executor",
            "domin": "",
        }

    def _call(self, method: str) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/{method}",
            data=json.dumps({"header": self._header()}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.request_timeout_s) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise ComplianceError(f"{method} HTTP {exc.code}: {detail or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ComplianceError(f"{method} request failed: {reason}") from exc

        try:
            result = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ComplianceError(f"{method} returned invalid JSON: {body!r}") from exc
        if not isinstance(result, dict):
            raise ComplianceError(f"{method} returned a non-object response: {result!r}")
        header = result.get("header")
        if not isinstance(header, dict):
            raise ComplianceError(f"{method} returned no valid header: {result!r}")
        if result.get("state") != SUCCESS_STATE:
            raise ComplianceError(f"{method} failed: state={result.get('state')!r}, response={result!r}")
        return result

    def status(self) -> ComplianceState:
        result = self._call("CheckArmCompliance")
        header = result["header"]
        code = str(header.get("code", "")).strip()
        message = str(header.get("msg", "")).strip().lower()
        response_state = {("0", "disabled"): False, ("1", "enabled"): True}.get((code, message))
        if response_state is None:
            raise ComplianceError(f"CheckArmCompliance returned an unknown state: code={code!r}, msg={message!r}")
        return ComplianceState(enabled=response_state, raw=result)

    def set_enabled(
        self,
        enabled: bool,  # noqa: FBT001
        verify_timeout_s: float = 10.0,
    ) -> ComplianceState:
        if not math.isfinite(verify_timeout_s) or verify_timeout_s <= 0.0:
            raise ValueError("compliance verification timeout must be positive")
        current = self.status()
        if current.enabled == enabled:
            return current
        self._call("EnableArmCompliance" if enabled else "DisableArmCompliance")
        deadline = time.monotonic() + verify_timeout_s
        last_state = current
        while True:
            try:
                last_state = self.status()
                if last_state.enabled == enabled:
                    return last_state
            except ComplianceError:
                if time.monotonic() >= deadline:
                    raise
            if time.monotonic() >= deadline:
                target = "enabled" if enabled else "disabled"
                raise ComplianceError(f"state verification timed out: expected {target}, got {last_state.name}")
            time.sleep(0.25)
