"""Smoke test: rerun one locked reader on one seed and compare it with its sealed record.

Runs the locked Global reader (fcsg_ctx_global_t2_safe) at hazard share .44 on seed 1009 with the
frozen Stage II configuration, then checks every logged metric of every round against
supplement/runs/phase10_remediation_v2/share_0p44/noise_0p00/seed_1009/eval_metrics.csv.
Each reader draws from its own random stream, so a single reader reproduces the record that was
sealed when all locked readers ran together.

Usage (from the repository root): python addendum/scripts/smoke_test.py
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUPP = ROOT / "supplement"
SEALED = (SUPP / "runs" / "phase10_remediation_v2" / "share_0p44" / "noise_0p00"
          / "seed_1009" / "eval_metrics.csv")
METHOD = "fcsg_ctx_global_t2_safe"
ARGS = [
    "--rounds", "10", "--tasks-per-round", "80", "--eval-tasks-per-round", "120",
    "--tasks-per-split", "240", "--library-size", "300", "--conflict-rate", "0.30",
    "--substitute-rate", "0.35", "--relational-task-share", "0.44",
    "--generic-relational-hazards", "exclude", "--diagnosis-noise", "0.0",
    "--diagnosis-noise-mode", "attribution_crn", "--budget", "5", "--seed", "1009",
    "--diagnoser", "oracle", "--eval-task-policy", "shared", "--method-rng-policy", "isolated",
    "--methods", METHOD, "--quiet",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["method"] == METHOD]


def main() -> None:
    with tempfile.TemporaryDirectory() as out:
        env = dict(os.environ, PYTHONHASHSEED="0",
                   PYTHONPATH=str(SUPP / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
        subprocess.run([sys.executable, "-m", "evo_skill_graph.run_experiment", *ARGS, "--outdir", out],
                       cwd=SUPP, env=env, check=True, stdout=subprocess.DEVNULL)
        new = read_rows(Path(out) / "eval_metrics.csv")
    old = read_rows(SEALED)
    diff = 0.0
    for a, b in zip(new, old):
        for key in b:
            if key == "method":
                continue
            diff = max(diff, abs(float(a[key]) - float(b[key])))
    ok = len(new) == len(old) == 10 and diff == 0.0
    print(json.dumps({
        "ok": ok,
        "reader": "Global",
        "seed": 1009,
        "hazard_share": 0.44,
        "rounds_compared": len(new),
        "final_round_heldout_completion": float(new[-1]["success_rate"]) if new else None,
        "max_abs_difference": diff,
    }, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
