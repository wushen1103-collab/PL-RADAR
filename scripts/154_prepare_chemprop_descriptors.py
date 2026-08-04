#!/usr/bin/env python3
"""Convert fixed H150 context matrices to Chemprop's required NPZ payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/h150_ntab_unified_multimodel_inputs"
RESULT = ROOT / "experiments/h154_ntab_chemprop_descriptor_preparation.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    source = {"train": INPUT / "train_context.npy", "validation": INPUT / "validation_context.npy"}
    destination = {name: INPUT / f"{name}_context_chemprop.npz" for name in source}
    if RESULT.exists() or any(path.exists() for path in destination.values()):
        raise RuntimeError("H154 Chemprop descriptor outputs already exist; refusing to overwrite")
    arrays = {name: np.load(path, mmap_mode="r") for name, path in source.items()}
    if arrays["train"].shape != (256000, 152) or arrays["validation"].shape != (22302, 152):
        raise RuntimeError("unexpected H150 descriptor shapes")
    for name, array in arrays.items():
        np.savez_compressed(destination[name], arr_0=np.asarray(array, dtype=np.float32))
    result = {
        "classification": "format_only_chemprop_descriptor_conversion",
        "source_sha256": {name: sha256(path) for name, path in source.items()},
        "outputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for name, path in destination.items()},
        "gates": {"same_rows": True, "same_152_context_columns": True, "no_labels_or_predictions_changed": True},
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
