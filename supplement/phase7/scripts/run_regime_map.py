"""B8 relational-density regime map for EvoSkillGraph.

Runs the controlled synthetic benchmark across a prespecified sweep of the
task-distribution mass assigned to conflict-trap, substitute-ambiguity, and
hard-mixed profiles. Every seed uses shared held-out task items across methods
and an isolated exploration RNG per method.

Outputs:
    <outdir>/share_<key>/seed_<seed>/

Resume semantics match scripts/run_b1_unified.py: a work item is complete only
when eval_summary.json exists and eval_metrics.csv contains every requested
method at the final round.

Typical usage:
    python scripts/run_regime_map.py --outdir runs/b8_regime_map --resume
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
DEFAULT_SHARES = [0.10, 0.20, 0.30, 0.44, 0.60]
DEFAULT_SEEDS = [11, 13, 17, 19, 23, 29, 31]
DEFAULT_METHODS = ["fcsg", "skillsdag_plus", "skillmas_lite", "grasp"]


def share_key(value: float) -> str:
    """Stable path component for a relational-task share."""
    return f"{value:.2f}".replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path("runs/b8_regime_map")
    )
    parser.add_argument(
        "--shares", type=float, nargs="+", default=DEFAULT_SHARES
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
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
    parser.add_argument(
        "--generic-relational-hazards",
        choices=["include", "exclude"],
        default="include",
        help="Use 'exclude' for a profile-only boundary sweep in which "
        "relational_task_share=0 yields no forbidden task pairs.",
    )
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument(
        "--parallel",
        type=int,
        default=min(6, multiprocessing.cpu_count()),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def item_is_complete(
    item_dir: Path, rounds: int, methods: list[str]
) -> bool:
    eval_csv = item_dir / "eval_metrics.csv"
    if not (item_dir / "eval_summary.json").exists() or not eval_csv.exists():
        return False
    try:
        import pandas as pd

        frame = pd.read_csv(eval_csv)
    except Exception:
        return False
    if frame.empty or "round" not in frame or "method" not in frame:
        return False
    final_round = rounds - 1
    if int(frame["round"].max()) != final_round:
        return False
    present = set(frame.loc[frame["round"] == final_round, "method"])
    return set(methods) <= present


def run_item(
    args: argparse.Namespace, share: float, seed: int
) -> tuple[float, int, bool, float]:
    item_dir = (
        args.outdir / f"share_{share_key(share)}" / f"seed_{seed}"
    )
    item_dir.mkdir(parents=True, exist_ok=True)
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
        args.generic_relational_hazards,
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
        str(item_dir),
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
    start = time.time()
    with (item_dir / "run.log").open("w", encoding="utf-8") as log:
        log.write(
            f"# relational_task_share {share}\n"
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
    return share, seed, process.returncode == 0, time.time() - start


def main() -> None:
    args = parse_args()
    for share in args.shares:
        if not 0.0 <= share <= 0.95:
            raise SystemExit(
                f"all --shares must lie in [0.0, 0.95]; got {share}"
            )
    args.outdir = (
        REPO_ROOT / args.outdir
        if not args.outdir.is_absolute()
        else args.outdir
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "eval_task_policy": "shared",
            "method_rng_policy": "isolated",
            "diagnoser": "oracle",
            "launched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "code_version_note": (
                "post-Phase4 protocol repair: matched held-out tasks and "
                "isolated method RNG"
            ),
        }
    )
    (args.outdir / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    pending: list[tuple[float, int]] = []
    skipped: list[tuple[float, int]] = []
    for share in args.shares:
        for seed in args.seeds:
            item_dir = (
                args.outdir
                / f"share_{share_key(share)}"
                / f"seed_{seed}"
            )
            if args.resume and item_is_complete(
                item_dir, args.rounds, args.methods
            ):
                skipped.append((share, seed))
            else:
                pending.append((share, seed))

    print(
        f"[b8] outdir={args.outdir}\n"
        f"[b8] work items total={len(args.shares) * len(args.seeds)} "
        f"complete(skipped)={len(skipped)} to-run={len(pending)}\n"
        f"[b8] shares={args.shares} seeds={args.seeds}\n"
        f"[b8] methods={' '.join(args.methods)} parallel={args.parallel}"
    )
    if not pending:
        print("[b8] nothing to do -- all work items complete.")
        return

    failures: list[tuple[float, int]] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = {
            pool.submit(run_item, args, share, seed): (share, seed)
            for share, seed in pending
        }
        for future in as_completed(futures):
            share, seed, ok, seconds = future.result()
            status = "OK" if ok else "FAILED"
            print(
                f"[b8] share={share:.2f} seed={seed}: {status} "
                f"({seconds / 60:.1f} min)",
                flush=True,
            )
            if not ok:
                failures.append((share, seed))

    print(
        f"[b8] done in {(time.time() - started) / 60:.1f} min; "
        f"ran {len(pending) - len(failures)}/{len(pending)} items OK; "
        f"failed={failures if failures else 'none'}"
    )
    if failures:
        print("[b8] re-invoke with --resume to retry failed work items.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
