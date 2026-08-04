#!/usr/bin/env python3
"""Lock official NTAB comparator files by bytes/header without parsing outcome rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "external/ntab_baselines"
OUTPUT = ROOT / "data/manifests/ntab_released_comparator_lock_v1.json"
EXPECTED = {
    "predictions_chemprop.csv": "87759274a2fdd00d68fda55d89a44409",
    "predictions_fp_and_moldesc.csv": "36b815442ac1f61f10bc2edcbb0921d0",
    "predictions_moldesc.csv": "ddb1100684f37fe30d204c059be3bd01",
}
EXPECTED_HEADER = "assay_id,ligand_name,uniprot_id,standard_type,split,pchembl_value,pred_pchembl"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    files = {}
    for name, expected in EXPECTED.items():
        path = BASELINES / name
        actual = md5(path)
        with path.open("rb") as handle:
            header = handle.readline().decode("utf-8").strip()
        if actual != expected or header != EXPECTED_HEADER:
            raise RuntimeError(f"released comparator lock mismatch for {name}")
        files[name] = {
            "md5": actual,
            "header": header,
            "row_data_parsed_before_lock": False,
            "fixed_key_columns": ["assay_id", "ligand_name", "uniprot_id", "standard_type", "split"],
            "fixed_prediction_column": "pred_pchembl",
            "embedded_outcome_column_deferred_to_one_shot": "pchembl_value",
        }
    state = {
        "protocol": "data/protocols/ntab_sealed_test_v1.md",
        "classification": "released_comparator_byte_and_schema_lock",
        "zenodo_record": "19665374",
        "files": files,
        "status": "PASS",
    }
    OUTPUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
