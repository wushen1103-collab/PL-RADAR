#!/usr/bin/env python3
"""Select a policy-free GPU and immediately launch an NTAB training config."""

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
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--launch-manifest", type=Path, required=True)
    args = parser.parse_args()

    rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in rows if row["free"]]
    if not free:
        print(json.dumps({"status": "NO_POLICY_FREE_GPU", "gpus": rows}, indent=2))
        raise SystemExit(3)
    chosen = free[0]
    launch = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "selected_physical_gpu": chosen,
        "memory_limit_mib": 64,
        "snapshot": rows,
        "config": str(args.config),
        "command": [str(args.python), "-m", "ntab_baseline.train", "fit", "--config", str(args.config)],
    }
    args.launch_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.launch_manifest.write_text(json.dumps(launch, indent=2) + "\n")
    print(json.dumps(launch, indent=2), flush=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(chosen)
    env["PYTHONPATH"] = "external/ntab/src" + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    completed = subprocess.run(launch["command"], env=env)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
