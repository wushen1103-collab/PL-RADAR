#!/usr/bin/env python3
"""List or wait for genuinely unoccupied GPUs without stealing partial devices."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import time


def _run(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def snapshot(memory_limit_mib: int) -> list[dict[str, object]]:
    gpu_text = _run(
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    try:
        app_text = _run(
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        )
    except subprocess.CalledProcessError:
        app_text = ""
    occupied_uuids = set()
    for row in csv.reader(io.StringIO(app_text)):
        if row:
            occupied_uuids.add(row[0].strip())
    rows = []
    for row in csv.reader(io.StringIO(gpu_text)):
        if not row:
            continue
        index, uuid, name, memory_used, utilization = [item.strip() for item in row]
        memory = int(memory_used)
        rows.append(
            {
                "index": int(index),
                "uuid": uuid,
                "name": name,
                "memory_used_mib": memory,
                "utilization_percent": int(utilization),
                "has_compute_process": uuid in occupied_uuids,
                "free": uuid not in occupied_uuids and memory <= memory_limit_mib,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--memory-limit-mib", type=int, default=64)
    args = parser.parse_args()
    while True:
        rows = snapshot(args.memory_limit_mib)
        free = [row["index"] for row in rows if row["free"]]
        print(json.dumps({"gpus": rows, "free_indices": free}, ensure_ascii=False), flush=True)
        if len(free) >= args.wait_for:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
