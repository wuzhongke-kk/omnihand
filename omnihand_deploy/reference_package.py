"""Static and runtime contracts for the supplied OmniHand Sim2Sim package.

The packaged assets provide the native baseline, Mission, Controller and PPO
bridge. Inspect them without importing baseline.py, which starts a MuJoCo run.

The helpers here make the dependency explicit and extract the actuator names
from a *live* Controller/Model pair.  They never infer an actuator order from
an array length or from the manifest comments.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


DEFAULT_REFERENCE_ROOT = Path(__file__).resolve().parent / "assets" / "sim2real"


class ReferencePackageError(RuntimeError):
    """The external native reference cannot be used in the current environment."""


@dataclass(frozen=True)
class ReferencePackagePaths:
    """Important files in the external deployment/reference package."""

    root: Path

    @classmethod
    def from_root(cls, root: str | Path = DEFAULT_REFERENCE_ROOT) -> "ReferencePackagePaths":
        return cls(Path(root).expanduser().resolve())

    @property
    def source_root(self) -> Path:
        sources = self.root / "sources"
        return sources if sources.is_dir() else self.root

    @property
    def baseline(self) -> Path:
        return self.source_root / "baseline/baseline.py"

    @property
    def controller(self) -> Path:
        return self.source_root / "backend/src/a3_rubik/control.py"

    @property
    def mission(self) -> Path:
        return self.source_root / "backend/src/a3_rubik/mission.py"

    @property
    def simulation(self) -> Path:
        return self.source_root / "backend/src/a3_rubik/simulation.py"

    @property
    def training(self) -> Path:
        return self.root / "policies/train.py"

    @property
    def reference_runtime(self) -> Path:
        if self.root == DEFAULT_REFERENCE_ROOT:
            return Path(__file__).with_name("real_machine_deploy_reference.py")
        return self.root / "reference/real_machine_deploy_reference.py"

    @property
    def manifest(self) -> Path:
        if self.source_root == self.root:
            return self.root / "backend/build/manifest.json"
        return self.source_root / "baseline/build/manifest.json"

    @property
    def registration(self) -> Path:
        return self.baseline.with_name("registration.json")

    def as_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "baseline": str(self.baseline),
            "controller": str(self.controller),
            "mission": str(self.mission),
            "simulation": str(self.simulation),
            "training": str(self.training),
            "reference_runtime": str(self.reference_runtime),
            "manifest": str(self.manifest),
            "registration": str(self.registration),
        }


@dataclass(frozen=True)
class ReferencePackageReport:
    """A serializable report used by tests, dry-runs and deployment logs."""

    paths: ReferencePackagePaths
    files: Mapping[str, bool]
    symbols: Mapping[str, bool]
    registration_available: bool
    manifest_nu: int | None

    @property
    def executable(self) -> bool:
        """Whether baseline construction can start without an external file."""
        if "registered_assets" in self.files:
            required = ("baseline", "controller", "mission", "manifest", "registered_assets")
            return all(self.files[name] for name in required)
        return self.registration_available and all(self.files.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "paths": self.paths.as_dict(),
            "files": dict(self.files),
            "symbols": dict(self.symbols),
            "registration_available": self.registration_available,
            "manifest_nu": self.manifest_nu,
            "executable": self.executable,
        }


def _contains(path: Path, snippets: Sequence[str]) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return all(snippet in text for snippet in snippets)


def inspect_reference_package(root: str | Path = DEFAULT_REFERENCE_ROOT) -> ReferencePackageReport:
    """Inspect the supplied package without importing MuJoCo or SB3.

    ``executable`` is intentionally false when ``registration.json`` is absent.
    The static files can still be used as the authoritative contract for the
    bridge and controller implementation.
    """
    paths = ReferencePackagePaths.from_root(root)
    file_paths = {
        "baseline": paths.baseline,
        "controller": paths.controller,
        "mission": paths.mission,
        "simulation": paths.simulation,
        "training": paths.training,
        "reference_runtime": paths.reference_runtime,
        "manifest": paths.manifest,
    }
    files = {name: path.is_file() for name, path in file_paths.items()}
    if paths.source_root == paths.root:
        try:
            registration = json.loads(paths.registration.read_text(encoding="utf-8"))
            assets = [paths.root / registration[name] for name in ("model", "initial", "entry")]
            assets.append(paths.root / registration["snapshot_module"] / "snapshot_io.py")
            assets.extend(paths.root / name for name in registration["identity"])
            files["registered_assets"] = all(
                path.resolve().is_relative_to(paths.root) and path.is_file() for path in assets
            )
        except (OSError, ValueError, KeyError, TypeError):
            files["registered_assets"] = False
    symbols = {
        "baseline.Baseline": _contains(paths.baseline, ("class Baseline:", "self.mission=SolveMission")),
        "control.Controller": _contains(paths.controller, ("class Controller:", "self.actj = model.actuator_trnid[:, 0]")),
        "mission.SolveMission": _contains(paths.mission, ("class SolveMission", "def advance(")),
        "simulation.data.ctrl": _contains(paths.simulation, ("d.ctrl", "mj_step")),
        "train.Bridge": _contains(paths.training, ("class Bridge", "shape=(60,)", "shape=(9,)")),
        "train.mission.advance(10)": _contains(paths.training, ("self.mission.advance(10)",)),
        "train.phase_target": _contains(paths.training, ("def phase_target(self,action):", "r.target[:]=self.base_target")),
    }
    manifest_nu = None
    try:
        manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
        raw_nu = manifest.get("nu")
        manifest_nu = int(raw_nu) if raw_nu is not None else None
    except (OSError, ValueError, TypeError):
        pass
    return ReferencePackageReport(
        paths=paths,
        files=files,
        symbols=symbols,
        registration_available=paths.registration.is_file(),
        manifest_nu=manifest_nu,
    )


def require_reference_registration(root: str | Path = DEFAULT_REFERENCE_ROOT) -> Path:
    """Return the private registration file or raise an actionable error."""
    paths = ReferencePackagePaths.from_root(root)
    if not paths.registration.is_file():
        raise ReferencePackageError(
            "OmniHand Baseline cannot be constructed: missing "
            f"{paths.registration}. The supplied package contains baseline.py, "
            "but its model/backend/snapshot paths are provided through this file."
        )
    return paths.registration


def controller_actuator_contract(controller: Any, model: Any) -> dict[str, Any]:
    """Extract the runtime Controller ``actj/actq/actv`` contract by name.

    The returned order is exactly the order used by ``controller.step`` and
    therefore by ``data.ctrl``.  ``model.joint(id).name`` is required so a
    caller cannot silently use a positional 34/36 dimensional guess.
    """
    missing = [name for name in ("actj", "actq", "actv") if not hasattr(controller, name)]
    if missing:
        raise ReferencePackageError(f"controller is missing runtime fields: {missing}")
    actj = np.asarray(controller.actj, dtype=int).reshape(-1)
    actq = np.asarray(controller.actq, dtype=int).reshape(-1)
    actv = np.asarray(controller.actv, dtype=int).reshape(-1)
    if not (actj.size == actq.size == actv.size):
        raise ReferencePackageError(
            f"controller actj/actq/actv lengths differ: {actj.size}/{actq.size}/{actv.size}"
        )
    names = tuple(str(model.joint(int(j)).name) for j in actj)
    if len(names) != len(set(names)):
        raise ReferencePackageError("controller actuator joint names are not unique")
    if not all(names):
        raise ReferencePackageError("controller contains an unnamed actuator joint")
    return {"count": int(actj.size), "actj": actj.copy(), "actq": actq.copy(), "actv": actv.copy(), "names": names}


def controller_target_to_named_values(
    controller: Any,
    model: Any,
    target_qpos: Sequence[float],
) -> dict[str, float]:
    """Convert a full MuJoCo target to ``controller.actq`` values by joint name."""
    contract = controller_actuator_contract(controller, model)
    target = np.asarray(target_qpos, dtype=np.float64).reshape(-1)
    actq = contract["actq"]
    if np.any(actq < 0) or np.any(actq >= target.size):
        raise ValueError("target qpos does not contain every controller.actq index")
    values = target[actq]
    if not np.isfinite(values).all():
        raise ValueError("controller target contains non-finite actuator values")
    return {name: float(value) for name, value in zip(contract["names"], values, strict=True)}


def controller_actuator_names(controller: Any, model: Any, *, expected_count: int | None = None) -> tuple[str, ...]:
    """Return names and optionally enforce a separately verified count."""
    contract = controller_actuator_contract(controller, model)
    if expected_count is not None and contract["count"] != int(expected_count):
        raise ReferencePackageError(
            f"runtime controller exposes {contract['count']} active actuators; expected {expected_count}"
        )
    return contract["names"]

