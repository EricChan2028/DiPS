"""Outcome-blind audit for the sealed Phase-10 remediation matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
METHODS = [
    "fcsg_ctx_global_t2_safe",
    "fcsg_ctx_max_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_bypass",
    "fcsg_ctx_bayes_t2_s50_safe",
    "fcsg_ctx_bayes_hybrid_t2_s50_safe",
    "fcsg",
]
SEEDS = [
    1009, 1013, 1019, 1021, 1031, 1033, 1039,
    1049, 1051, 1061, 1063, 1069, 1087, 1091,
    1093, 1097, 1103, 1109, 1117, 1123, 1129,
]
CONDITIONS = [
    (0.20, 0.00),
    (0.44, 0.00),
    (0.60, 0.00),
    (0.44, 0.10),
    (0.44, 0.20),
]
REQUIRED_METRICS = {
    "success_rate",
    "missing_prereq_rate",
    "missing_required_rate",
    "missing_prerequisite_rate",
    "conflict_rate",
    "substitute_rate",
    "executor_mismatch_rate",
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
        default=Path("runs/phase10_remediation_v2"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/phase10_remediation_v2.json"),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def expected_policy(method: str) -> dict:
    policies = {
        "fcsg_ctx_global_t2_safe": {
            "context_representation": "unigram",
            "context_pooling_mode": "global_sum",
            "context_top_k": 1,
            "context_activation_mode": "threshold",
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_max_t2_s50_safe": {
            "context_representation": "unigram",
            "context_pooling_mode": "max",
            "context_top_k": 1,
            "context_activation_mode": "threshold",
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_top3_t2_s50_safe": {
            "context_representation": "unigram",
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "context_activation_mode": "threshold",
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_top3_t2_s50_bypass": {
            "context_representation": "unigram",
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "context_activation_mode": "threshold",
            "bypass_relations_during_exploration": True,
        },
        "fcsg_ctx_bayes_t2_s50_safe": {
            "context_representation": "unigram",
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "context_activation_mode": "bayes",
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_bayes_hybrid_t2_s50_safe": {
            "context_representation": "hybrid",
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "context_activation_mode": "bayes",
            "bypass_relations_during_exploration": False,
        },
    }
    return policies.get(method, {})


def main() -> None:
    args = parse_args()
    indir = resolve(args.indir)
    protocol_path = resolve(args.protocol)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    item_errors: dict[str, list[str]] = {}

    if protocol.get("status") != "locked_before_execution":
        errors.append("protocol is not locked_before_execution")
    execution = protocol.get("execution", {})
    if execution.get("methods") != METHODS:
        errors.append("protocol method registry differs")
    if execution.get("seeds") != SEEDS:
        errors.append("protocol seed registry differs")
    registered_conditions = [
        (row["share"], row["attribution_noise"])
        for row in execution.get("conditions", [])
    ]
    if registered_conditions != CONDITIONS:
        errors.append("protocol condition registry differs")

    for relative, wanted in protocol.get(
        "frozen_code_sha256", {}
    ).items():
        path = REPO_ROOT / relative
        if not path.exists():
            errors.append(f"frozen file missing: {relative}")
            continue
        got = sha256(path)
        if got != wanted:
            errors.append(
                f"frozen hash differs: {relative} {got} != {wanted}"
            )

    expected_dirs = {
        (
            f"share_{key(share)}",
            f"noise_{key(noise)}",
            f"seed_{seed}",
        )
        for share, noise in CONDITIONS
        for seed in SEEDS
    }
    observed_dirs = {
        (path.parent.parent.name, path.parent.name, path.name)
        for path in indir.glob("share_*/noise_*/seed_*")
        if path.is_dir()
    }
    unexpected = sorted(observed_dirs - expected_dirs)
    if unexpected:
        errors.append(f"unexpected condition directories: {unexpected}")

    for share, noise in CONDITIONS:
        for seed in SEEDS:
            label = f"{share:.2f}/{noise:.2f}/seed_{seed}"
            path = (
                indir
                / f"share_{key(share)}"
                / f"noise_{key(noise)}"
                / f"seed_{seed}"
            )
            local: list[str] = []
            required = [
                "experiment_config.json",
                "context_policy_manifest.json",
                "metrics.csv",
                "eval_metrics.csv",
                "eval_task_manifest.csv",
                "traces.jsonl",
                "summary.json",
                "eval_summary.json",
            ]
            missing = [
                filename
                for filename in required
                if not (path / filename).exists()
            ]
            if missing:
                local.append(f"missing files: {missing}")
                item_errors[label] = local
                continue

            config_text = (
                path / "experiment_config.json"
            ).read_text(encoding="utf-8")
            config = json.loads(config_text)
            expected_config = {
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
                "conflict_rate": 0.30,
                "substitute_rate": 0.35,
                "diagnosis_noise": noise,
                "diagnosis_noise_mode": "attribution_crn",
                "diagnoser": "oracle",
            }
            for field, wanted in expected_config.items():
                got = config.get(field)
                if isinstance(wanted, float):
                    try:
                        matches = abs(float(got) - wanted) <= 1e-12
                    except (TypeError, ValueError):
                        matches = False
                else:
                    matches = got == wanted
                if not matches:
                    local.append(
                        f"{field}={got!r}, expected {wanted!r}"
                    )
            if "api_key" in config:
                local.append("experiment config contains api_key")
            if re.search(r"sk-[A-Za-z0-9_.-]{8,}", config_text):
                local.append("experiment config contains credential text")

            policy = json.loads(
                (path / "context_policy_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            if set(policy) != set(METHODS):
                local.append("context policy methods differ")
            for method in METHODS:
                for field, wanted in expected_policy(method).items():
                    got = policy.get(method, {}).get(field)
                    if got != wanted:
                        local.append(
                            f"{method}.{field}={got!r}, "
                            f"expected {wanted!r}"
                        )

            for filename in ("metrics.csv", "eval_metrics.csv"):
                frame = pd.read_csv(path / filename)
                if len(frame) != 10 * len(METHODS):
                    local.append(f"{filename} rows={len(frame)}")
                absent = REQUIRED_METRICS - set(frame.columns)
                if absent:
                    local.append(
                        f"{filename} missing {sorted(absent)}"
                    )
                for round_index in range(10):
                    present = set(
                        frame.loc[
                            frame["round"] == round_index,
                            "method",
                        ]
                    )
                    if present != set(METHODS):
                        local.append(
                            f"{filename} round {round_index} methods differ"
                        )

            manifest = pd.read_csv(path / "eval_task_manifest.csv")
            if len(manifest) != 10 * 120 * len(METHODS):
                local.append(f"manifest rows={len(manifest)}")
            for round_index, group in manifest.groupby("round"):
                task_sets = {
                    method: tuple(rows["task_id"].astype(str))
                    for method, rows in group.groupby("method")
                }
                if set(task_sets) != set(METHODS):
                    local.append(
                        f"manifest round {round_index} methods differ"
                    )
                    continue
                reference = task_sets[METHODS[0]]
                if len(reference) != 120 or any(
                    tasks != reference for tasks in task_sets.values()
                ):
                    local.append(
                        f"manifest round {round_index} tasks differ"
                    )

            trace_count = sum(
                1
                for _ in (path / "traces.jsonl").open(
                    encoding="utf-8"
                )
            )
            if trace_count != 10 * 80 * len(METHODS):
                local.append(f"trace lines={trace_count}")

            stats_path = path / "diagnoser_stats.json"
            if noise > 0:
                if not stats_path.exists():
                    local.append("missing attribution-noise stats")
                else:
                    stats = json.loads(
                        stats_path.read_text(encoding="utf-8")
                    )
                    eligible = int(stats.get("eligible_diagnoses", -1))
                    intended = int(
                        stats.get("intended_corruptions", -1)
                    )
                    realized = int(
                        stats.get("realized_corruptions", -1)
                    )
                    skipped = int(
                        stats.get("skipped_no_alternative", -1)
                    )
                    if not (
                        eligible > 0
                        and 0 <= realized <= intended <= eligible
                        and skipped == intended - realized
                    ):
                        local.append(
                            "invalid attribution-noise counters"
                        )
            item_errors[label] = local

    for label, local in item_errors.items():
        errors.extend(f"{label}: {error}" for error in local)
    passed_items = sum(not local for local in item_errors.values())
    report = {
        "protocol": protocol.get("manifest_version"),
        "protocol_path": str(protocol_path),
        "expected_items": len(CONDITIONS) * len(SEEDS),
        "audited_items": passed_items,
        "source_hashes_passed": not any(
            error.startswith("frozen") for error in errors
        ),
        "passed": (
            not errors
            and len(item_errors) == len(expected_dirs)
            and observed_dirs == expected_dirs
        ),
        "errors": errors,
        "items": item_errors,
    }
    indir.mkdir(parents=True, exist_ok=True)
    (indir / "final_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[phase10-audit] audited={passed_items}/"
        f"{report['expected_items']} errors={len(errors)} "
        f"passed={report['passed']}"
    )
    if not report["passed"]:
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
