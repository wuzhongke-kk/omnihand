"""Prepare the native MuJoCo model offline from the repository's raw byte ranges."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .reference_package import DEFAULT_REFERENCE_ROOT


def ensure_sim_model(root: Path = DEFAULT_REFERENCE_ROOT) -> Path:
    """Use an existing intact MJB, or assemble it atomically before simulation."""
    model = root / "model/model.mjb"
    expected = json.loads((root / "asset_sha256.json").read_text("utf-8"))["model/model.mjb"]
    if model.exists():
        with model.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {model}. Existing file left untouched.")
        return model

    pieces = sorted(model.parent.glob("model.mjb.part[0-9][0-9][0-9]"))
    if not pieces:
        raise FileNotFoundError(f"Missing {model} and its model.mjb.partNNN files")
    digest = hashlib.sha256()
    output = NamedTemporaryFile(dir=model.parent, prefix=".model-", suffix=".tmp", delete=False)
    pending = Path(output.name)
    try:
        with output:
            for index, piece in enumerate(pieces):
                name = f"model.mjb.part{index:03d}"
                if piece.name != name:
                    raise FileNotFoundError(f"Missing model part {name}")
                with piece.open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        output.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("MuJoCo model parts are incomplete or corrupt. Check model.mjb.partNNN.")
        pending.replace(model)
    finally:
        pending.unlink(missing_ok=True)
    return model


if __name__ == "__main__":
    print(ensure_sim_model())
