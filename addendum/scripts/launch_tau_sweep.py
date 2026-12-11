"""Parallel launcher for the post hoc threshold sweep (camera-ready, Stage-II seeds).

r = .44 at 0, 10 and 20% misattribution, 21 seeds, nine readers per work item.
The tau = 2 readers rerun existing records (Global, Top-3 sealed; Local count,
Soft global and no memory from the factorial) and serve as a reproduction check.

Usage: python launch_tau_sweep.py <supp_root> <out_root> [parallel] [share,noise,seed]
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPP = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
PARALLEL = int(sys.argv[3]) if len(sys.argv) > 3 else 20
ONLY = sys.argv[4] if len(sys.argv) > 4 else ""

SEEDS = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063,
         1069, 1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123, 1129]
CONDITIONS = [(0.44, 0.00), (0.44, 0.10), (0.44, 0.20)]
METHODS = [
    "fcsg_ctx_global_t2_safe",       # Global, tau 2 (sealed)
    "fcsg_ctx_global_t3_safe",       # Global, tau 3 (new)
    "fcsg_ctx_global_t4_safe",       # Global, tau 4 (new)
    "fcsg_ctx_eligraw_t2_s50_safe",  # Local count, tau 2 (factorial)
    "fcsg_ctx_eligraw_t3_s50_safe",  # Local count, tau 3 (new)
    "fcsg_ctx_eligraw_t4_s50_safe",  # Local count, tau 4 (new)
    "fcsg_ctx_globalw_t2_safe",      # Soft global, tau 2 (factorial)
    "fcsg_ctx_top3_t2_s50_safe",     # Top-3, tau 2 (sealed)
    "fcsg_ctx_nomem_safe",           # no-memory reference
]


def key(v: float) -> str:
    return f"{v:.2f}".replace(".", "p")


def run(share: float, noise: float, seed: int):
    path = OUT / f"share_{key(share)}" / f"noise_{key(noise)}" / f"seed_{seed}"
    if (path / "eval_summary.json").exists():
        return share, noise, seed, True, 0.0, "skip"
    path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(HERE / "tau_sweep_item.py"), str(SUPP),
        "--rounds", "10", "--tasks-per-round", "80",
        "--eval-tasks-per-round", "120", "--tasks-per-split", "240",
        "--library-size", "300", "--conflict-rate", "0.30",
        "--substitute-rate", "0.35", "--relational-task-share", str(share),
        "--generic-relational-hazards", "exclude",
        "--diagnosis-noise", str(noise),
        "--diagnosis-noise-mode", "attribution_crn",
        "--budget", "5", "--seed", str(seed), "--diagnoser", "oracle",
        "--eval-task-policy", "shared", "--method-rng-policy", "isolated",
        "--outdir", str(path), "--methods", *METHODS, "--quiet",
    ]
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    with (path / "run.log").open("w", encoding="utf-8") as log:
        p = subprocess.run(cmd, cwd=str(SUPP), stdout=log,
                           stderr=subprocess.STDOUT, env=env)
    return share, noise, seed, p.returncode == 0, time.time() - t0, "run"


items = [(s, n, seed) for (s, n) in CONDITIONS for seed in SEEDS]
if ONLY:
    s, n, seed = ONLY.split(",")
    items = [(float(s), float(n), int(seed))]
t_start = time.time()
ok = 0
with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
    futs = [pool.submit(run, *it) for it in items]
    for f in as_completed(futs):
        share, noise, seed, success, dt, kind = f.result()
        ok += int(success)
        print(f"{kind} share={share} noise={noise} seed={seed} ok={success} "
              f"{dt:.1f}s  [{ok}/{len(items)} done, {time.time()-t_start:.0f}s]",
              flush=True)
print("ALL_DONE", ok, len(items), f"{time.time()-t_start:.0f}s", flush=True)
