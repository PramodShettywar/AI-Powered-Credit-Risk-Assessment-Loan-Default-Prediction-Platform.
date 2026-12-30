"""Rebuild every model and artifact from the raw data with one command.

Usage (from the repository root, with requirements-dev.txt installed):
    python scripts/run_pipeline.py              # download, prepare, tune, evaluate, analyse
    python scripts/run_pipeline.py --quick      # 2 tuning trials per model, to check the setup
    python scripts/run_pipeline.py --from evaluate   # restart from a later step

Results go to artifacts/. Set CREDITWISE_ROOT to another folder to leave the current ones untouched.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRIALS = {"logistic": 8, "random_forest": 6, "xgboost": 12, "lightgbm": 12, "catboost": 8}


def main() -> None:
    steps = ["download", "ingest", "prepare", "train", "evaluate", "experiments", "analytics", "german"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from", dest="start", choices=steps, default=steps[0])
    args = ap.parse_args()

    def module(name: str, *extra: str) -> list[str]:
        return [sys.executable, "-m", f"creditwise.{name}", *extra]

    # Random forest is memory-hungry, so it tunes on fewer rows
    train = [module("models.train", "--model", m, "--trials", "2" if args.quick else str(n),
                    "--jobs", str(os.cpu_count() or 1), *(["--tune-rows", "30000"] if m == "random_forest" else []))
             for m, n in TRIALS.items()]
    commands = {
        "download": [[sys.executable, str(REPO / "scripts" / "download_data.py")]],
        "ingest": [module("data.ingest")], "prepare": [module("data.prepare")], "train": train,
        "evaluate": [module("models.evaluate")], "experiments": [module("models.experiments")],
        "analytics": [module("analytics.build")], "german": [module("analytics.german")],
    }
    for step in steps[steps.index(args.start):]:
        for cmd in commands[step]:
            began = time.time()
            print(f"--- {step}: {' '.join(cmd[1:])}", flush=True)
            subprocess.run(cmd, cwd=REPO / "backend", check=True)  # stop at the first failure
            print(f"    done in {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
