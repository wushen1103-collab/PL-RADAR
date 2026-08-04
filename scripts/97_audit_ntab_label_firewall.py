#!/usr/bin/env python3
"""Audit physical NTAB split isolation without opening any outcome column."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
OUTPUT = ROOT / "data/manifests/ntab_label_firewall_v1.json"


def main() -> None:
    parquet = pq.ParquetFile(ACTIVITIES)
    schema_names = parquet.schema_arrow.names
    split_index = schema_names.index("split")
    outcome_names = [name for name in schema_names if "pchembl" in name.lower()]
    groups = []
    test_mixed = []
    for index in range(parquet.metadata.num_row_groups):
        row_group = parquet.metadata.row_group(index)
        stats = row_group.column(split_index).statistics
        minimum = None if stats is None else stats.min
        maximum = None if stats is None else stats.max
        minimum = minimum.decode() if isinstance(minimum, bytes) else minimum
        maximum = maximum.decode() if isinstance(maximum, bytes) else maximum
        item = {
            "row_group": index,
            "rows": row_group.num_rows,
            "split_min": minimum,
            "split_max": maximum,
            "has_statistics": stats is not None,
        }
        groups.append(item)
        has_test = any(str(value).startswith("test_") for value in (minimum, maximum))
        has_non_test = any(value is not None and not str(value).startswith("test_") for value in (minimum, maximum))
        if has_test and (has_non_test or minimum != maximum):
            test_mixed.append(index)
    pure_statistics = all(item["has_statistics"] and item["split_min"] == item["split_max"] for item in groups)
    state = {
        "protocol": "data/protocols/ntab_validation_multismoke_v1.md",
        "classification": "label_free_physical_outcome_firewall",
        "columns_read": [],
        "parquet_columns": schema_names,
        "outcome_columns_present_but_unread": outcome_names,
        "num_row_groups": len(groups),
        "row_groups": groups,
        "mixed_test_row_groups": test_mixed,
        "all_row_groups_single_split_by_statistics": pure_statistics,
        "status": "PASS" if pure_statistics and not test_mixed else "FAIL",
    }
    OUTPUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))
    if state["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
