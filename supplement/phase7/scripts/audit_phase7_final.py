"""Audit the sealed Phase-7 final confirmation before outcome analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
METHODS = [
    "fcsg_ctx_t1_s50",
    "fcsg_ctx_t2_s50",
    "fcsg_ctx_t2_s75",
    "fcsg_v2_t2",
    "skillsdag_plus",
    "fcsg",
]
SHARES = [0.20, 0.44, 0.60]
SEEDS = [
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
]
REQUIRED_METRICS = {
    "success_rate",
    "missing_prereq_rate",
    "missing_required_rate",
    "missing_prerequisite_rate",
    "conflict_rate",
    "substitute_rate",
    "learned_negative_edges",
    "pending_negative_pairs",
    "learned_context_relations",
    "pending_context_relations",
}


def key(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indir",
        type=Path,
        default=Path("runs/phase7_final_confirmation"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/phase7_negative_confirmation_v1.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    indir = (
        args.indir
        if args.indir.is_absolute()
        else REPO_ROOT / args.indir
    )
    protocol_path = (
        args.protocol
        if args.protocol.is_absolute()
        else REPO_ROOT / args.protocol
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    items: dict[str, list[str]] = {}

    if protocol.get("status") != "locked_before_final_execution":
        errors.append("protocol is not marked locked_before_final_execution")
    registered = protocol["execution"]
    if registered.get("methods") != METHODS:
        errors.append("protocol method registry differs from auditor")
    if registered.get("relational_task_shares") != SHARES:
        errors.append("protocol share registry differs from auditor")
    if registered.get("final_seeds") != SEEDS:
        errors.append("protocol seed registry differs from auditor")

    for relative, wanted in protocol["frozen_code_sha256"].items():
        path = REPO_ROOT / relative
        if not path.exists():
            errors.append(f"frozen source missing: {relative}")
            continue
        got = sha256(path)
        if got != wanted:
            errors.append(
                f"frozen source hash differs: {relative} "
                f"{got} != {wanted}"
            )

    expected_dirs = {
        (f"share_{key(share)}", f"seed_{seed}")
        for share in SHARES
        for seed in SEEDS
    }
    observed_dirs = {
        (path.parent.name, path.name)
        for path in indir.glob("share_*/seed_*")
        if path.is_dir()
    }
    unexpected = sorted(observed_dirs - expected_dirs)
    if unexpected:
        errors.append(f"unexpected share/seed directories: {unexpected}")

    for share in SHARES:
        for seed in SEEDS:
            label = f"{share:.2f}/seed_{seed}"
            item = indir / f"share_{key(share)}" / f"seed_{seed}"
            item_errors: list[str] = []
            required_files = [
                "experiment_config.json",
                "metrics.csv",
                "eval_metrics.csv",
                "eval_task_manifest.csv",
                "traces.jsonl",
                "summary.json",
                "eval_summary.json",
            ]
            missing = [
                filename
                for filename in required_files
                if not (item / filename).exists()
            ]
            if missing:
                item_errors.append(f"missing files: {missing}")
                items[label] = item_errors
                continue

            config_text = (
                item / "experiment_config.json"
            ).read_text(encoding="utf-8")
            config = json.loads(config_text)
            expected = {
                "seed": seed,
                "relational_task_share": share,
                "generic_relational_hazards": "exclude",
                "eval_task_policy": "shared",
                "method_rng_policy": "isolated",
                "python_hash_seed": "0",
                "methods": METHODS,
                "rounds": 10,
                "tasks_per_round": 80,
                "eval_tasks_per_round": 120,
                "tasks_per_split": 240,
                "library_size": 300,
                "budget": 5,
                "diagnosis_noise": 0.0,
                "diagnoser": "oracle",
            }
            for field, wanted in expected.items():
                got = config.get(field)
                if isinstance(wanted, float):
                    try:
                        matches = abs(float(got) - wanted) <= 1e-12
                    except (TypeError, ValueError):
                        matches = False
                else:
                    matches = got == wanted
                if not matches:
                    item_errors.append(
                        f"{field}={got!r}, expected {wanted!r}"
                    )
            if "api_key" in config:
                item_errors.append("config contains api_key")
            if re.search(r"sk-[A-Za-z0-9_.-]{8,}", config_text):
                item_errors.append("config contains credential-like text")

            for filename in ("metrics.csv", "eval_metrics.csv"):
                frame = pd.read_csv(item / filename)
                if len(frame) != 10 * len(METHODS):
                    item_errors.append(
                        f"{filename} has {len(frame)} rows"
                    )
                absent = REQUIRED_METRICS - set(frame.columns)
                if absent:
                    item_errors.append(
                        f"{filename} missing {sorted(absent)}"
                    )
                for round_index in range(10):
                    present = set(
                        frame.loc[
                            frame["round"] == round_index, "method"
                        ]
                    )
                    if present != set(METHODS):
                        item_errors.append(
                            f"{filename} round {round_index} methods differ"
                        )

            manifest = pd.read_csv(item / "eval_task_manifest.csv")
            expected_manifest_rows = 10 * 120 * len(METHODS)
            if len(manifest) != expected_manifest_rows:
                item_errors.append(
                    f"manifest has {len(manifest)} rows"
                )
            for round_index, group in manifest.groupby("round"):
                by_method = {
                    method: tuple(sorted(rows["task_id"].astype(str)))
                    for method, rows in group.groupby("method")
                }
                if set(by_method) != set(METHODS):
                    item_errors.append(
                        f"manifest round {round_index} methods differ"
                    )
                    continue
                reference = by_method[METHODS[0]]
                if len(reference) != 120 or any(
                    value != reference for value in by_method.values()
                ):
                    item_errors.append(
                        f"manifest round {round_index} tasks differ"
                    )
            trace_count = sum(
                1
                for _ in (item / "traces.jsonl").open(
                    encoding="utf-8"
                )
            )
            if trace_count != 10 * 80 * len(METHODS):
                item_errors.append(f"trace line count {trace_count}")
            items[label] = item_errors

    for label, item_errors in items.items():
        errors.extend(f"{label}: {error}" for error in item_errors)
    report = {
        "protocol": "phase7-negative-confirmation-v1",
        "protocol_path": str(protocol_path),
        "expected_items": len(SHARES) * len(SEEDS),
        "audited_items": sum(not value for value in items.values()),
        "source_hashes_passed": not any(
            error.startswith("frozen source") for error in errors
        ),
        "passed": not errors and len(items) == len(expected_dirs),
        "errors": errors,
        "items": items,
    }
    indir.mkdir(parents=True, exist_ok=True)
    (indir / "final_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[phase7-audit] audited={report['audited_items']}/"
        f"{report['expected_items']} errors={len(errors)} "
        f"passed={report['passed']}"
    )
    if not report["passed"]:
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
