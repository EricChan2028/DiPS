"""Launch the prospectively frozen Phase-10 review-remediation matrix.

Each work item contains all registered methods, shared held-out task IDs,
isolated method RNG streams, and (when nonzero) task-keyed culprit-only
attribution corruption.

Output layout:
    <outdir>/share_<share>/noise_<noise>/seed_<seed>/
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS = [
    1009, 1013, 1019, 1021, 1031, 1033, 1039,
    1049, 1051, 1061, 1063, 1069, 1087, 1091,
    1093, 1097, 1103, 1109, 1117, 1123, 1129,
]
DEFAULT_METHODS = [
    "fcsg_ctx_global_t2_safe",
    "fcsg_ctx_max_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_bypass",
    "fcsg_ctx_bayes_t2_s50_safe",
    "fcsg_ctx_bayes_hybrid_t2_s50_safe",
    "fcsg",
]
DEFAULT_CONDITIONS = [
    (0.20, 0.00),
    (0.44, 0.00),
    (0.60, 0.00),
    (0.44, 0.10),
    (0.44, 0.20),
]


def value_key(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("runs/phase10_remediation_v2"),
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=DEFAULT_SEEDS
    )
    parser.add_argument(
        "--methods", nargs="+", default=DEFAULT_METHODS
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--tasks-per-round", type=int, default=80)
    parser.add_argument("--eval-tasks-per-round", type=int, default=120)
    parser.add_argument("--tasks-per-split", type=int, default=240)
    parser.add_argument("--library-size", type=int, default=300)
    parser.add_argument("--conflict-rate", type=float, default=0.30)
    parser.add_argument("--substitute-rate", type=float, default=0.35)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument(
        "--parallel",
        type=int,
        default=min(10, multiprocessing.cpu_count()),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def item_dir(
    outdir: Path, share: float, noise: float, seed: int
) -> Path:
    return (
        outdir
        / f"share_{value_key(share)}"
        / f"noise_{value_key(noise)}"
        / f"seed_{seed}"
    )


def item_is_complete(
    path: Path, rounds: int, methods: list[str]
) -> bool:
    eval_csv = path / "eval_metrics.csv"
    if not (path / "eval_summary.json").exists() or not eval_csv.exists():
        return False
    try:
        import pandas as pd

        frame = pd.read_csv(eval_csv)
    except Exception:
        return False
    if frame.empty or not {"round", "method"} <= set(frame.columns):
        return False
    final = frame[frame["round"] == rounds - 1]
    return (
        int(frame["round"].max()) == rounds - 1
        and set(final["method"]) == set(methods)
        and len(final) == len(methods)
    )


def run_item(
    args: argparse.Namespace,
    share: float,
    noise: float,
    seed: int,
) -> tuple[float, float, int, bool, float]:
    path = item_dir(args.outdir, share, noise, seed)
    path.mkdir(parents=True, exist_ok=True)
    command = [
        args.python,
        "-m",
        "evo_skill_graph.run_experiment",
        "--rounds",
        str(args.rounds),
        "--tasks-per-round",
        str(args.tasks_per_round),
        "--eval-tasks-per-round",
        str(args.eval_tasks_per_round),
        "--tasks-per-split",
        str(args.tasks_per_split),
        "--library-size",
        str(args.library_size),
        "--conflict-rate",
        str(args.conflict_rate),
        "--substitute-rate",
        str(args.substitute_rate),
        "--relational-task-share",
        str(share),
        "--generic-relational-hazards",
        "exclude",
        "--diagnosis-noise",
        str(noise),
        "--diagnosis-noise-mode",
        "attribution_crn",
        "--budget",
        str(args.budget),
        "--seed",
        str(seed),
        "--diagnoser",
        "oracle",
        "--eval-task-policy",
        "shared",
        "--method-rng-policy",
        "isolated",
        "--outdir",
        str(path),
        "--methods",
        *args.methods,
        "--quiet",
    ]
    environment = dict(os.environ)
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    environment["PYTHONHASHSEED"] = "0"
    environment["PYTHONPATH"] = (
        str(REPO_ROOT / "src")
        + os.pathsep
        + environment.get("PYTHONPATH", "")
    )
    started = time.time()
    with (path / "run.log").open("w", encoding="utf-8") as log:
        log.write(
            f"# relational_task_share {share}\n"
            f"# attribution_noise {noise}\n"
            f"# seed {seed}\n"
            f"# cmd: {' '.join(command)}\n"
        )
        log.flush()
        process = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    return (
        share,
        noise,
        seed,
        process.returncode == 0,
        time.time() - started,
    )


def main() -> None:
    args = parse_args()
    args.outdir = (
        args.outdir
        if args.outdir.is_absolute()
        else REPO_ROOT / args.outdir
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "conditions": [
                {"share": share, "attribution_noise": noise}
                for share, noise in DEFAULT_CONDITIONS
            ],
            "generic_relational_hazards": "exclude",
            "eval_task_policy": "shared",
            "method_rng_policy": "isolated",
            "diagnoser": "oracle",
            "diagnosis_noise_mode": "attribution_crn",
            "python_hash_seed": "0",
            "launched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    (args.outdir / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    pending: list[tuple[float, float, int]] = []
    skipped: list[tuple[float, float, int]] = []
    for share, noise in DEFAULT_CONDITIONS:
        for seed in args.seeds:
            path = item_dir(args.outdir, share, noise, seed)
            if args.resume and item_is_complete(
                path, args.rounds, args.methods
            ):
                skipped.append((share, noise, seed))
            else:
                pending.append((share, noise, seed))

    print(
        f"[phase10] outdir={args.outdir}\n"
        f"[phase10] total={len(DEFAULT_CONDITIONS) * len(args.seeds)} "
        f"complete={len(skipped)} to-run={len(pending)}\n"
        f"[phase10] methods={' '.join(args.methods)}\n"
        f"[phase10] parallel={args.parallel}",
        flush=True,
    )
    if not pending:
        print("[phase10] nothing to do.")
        return

    failures: list[tuple[float, float, int]] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = {
            pool.submit(run_item, args, share, noise, seed): (
                share,
                noise,
                seed,
            )
            for share, noise, seed in pending
        }
        for future in as_completed(futures):
            share, noise, seed, ok, seconds = future.result()
            status = "OK" if ok else "FAILED"
            print(
                f"[phase10] share={share:.2f} noise={noise:.2f} "
                f"seed={seed}: {status} ({seconds / 60:.1f} min)",
                flush=True,
            )
            if not ok:
                failures.append((share, noise, seed))
    print(
        f"[phase10] done in {(time.time() - started) / 60:.1f} min; "
        f"ok={len(pending) - len(failures)}/{len(pending)}; "
        f"failed={failures if failures else 'none'}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
