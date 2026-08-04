#!/usr/bin/env python3
"""Guard once, assign distinct free GPUs, and run multiple NTAB jobs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from gpu_guard import snapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.config) < 2:
        raise RuntimeError("parallel launcher requires at least two configs")
    rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in rows if row["free"]]
    if len(free) < len(args.config):
        print(json.dumps({"status": "INSUFFICIENT_POLICY_FREE_GPUS", "gpus": rows}, indent=2))
        raise SystemExit(3)
    assignments = list(zip(args.config, free[: len(args.config)]))
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    processes = []
    for config, gpu in assignments:
        command = [
            str(args.python),
            "-m",
            "ntab_baseline.train",
            "fit",
            "--config",
            str(config),
        ]
        manifest = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "selected_physical_gpu": gpu,
            "memory_limit_mib": 64,
            "snapshot": rows,
            "config": str(config),
            "command": command,
        }
        path = args.manifest_dir / f"{config.stem}_launch.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = "external/ntab/src" + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
        env.setdefault("OPENBLAS_NUM_THREADS", "8")
        processes.append((config, gpu, subprocess.Popen(command, env=env)))
    result = []
    for config, gpu, process in processes:
        code = process.wait()
        result.append({"config": str(config), "gpu": gpu, "returncode": code})
    print(json.dumps({"status": "PASS" if all(x["returncode"] == 0 for x in result) else "FAIL", "jobs": result}, indent=2))
    if any(item["returncode"] != 0 for item in result):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
