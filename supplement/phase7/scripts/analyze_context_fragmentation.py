"""Reconstruct and diagnose context-relation evidence fragmentation.

This is evaluator-only analysis. It rebuilds task text from each run's seed
and configuration, replays the saved online traces into a fresh graph, and
measures whether a contextual relation was supported before each relational
failure. Privileged task fields are never fed to retrieval.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from evo_skill_graph.benchmark import build_synthetic_benchmark
from evo_skill_graph.execution import OracleDiagnoser
from evo_skill_graph.graph import SkillGraph, observable_task_context
from evo_skill_graph.retrievers import build_retriever
from evo_skill_graph.types import ExecutionTrace


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTEXT_METHODS = [
    "fcsg_ctx_t1_s50",
    "fcsg_ctx_t2_s50",
    "fcsg_ctx_t2_s75",
]
EDGE_TYPES = {
    "skill_conflict": "conflicts_with",
    "redundant_substitute": "substitutes",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indir",
        type=Path,
        default=Path("runs/phase6_context_primary"),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_share(path: Path) -> float:
    match = re.fullmatch(r"share_(\d+)p(\d+)", path.name)
    if not match:
        raise ValueError(path.name)
    return float(f"{match.group(1)}.{match.group(2)}")


def jaccard(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def reconstruct_item(
    item: Path,
    share: float,
    seed: int,
    method: str,
) -> tuple[list[dict], dict, list[str]]:
    config = json.loads(
        (item / "experiment_config.json").read_text(encoding="utf-8")
    )
    bench = build_synthetic_benchmark(
        library_size=int(config["library_size"]),
        tasks_per_split=int(config["tasks_per_split"]),
        seed=seed,
        conflict_rate=float(config["conflict_rate"]),
        substitute_rate=float(config["substitute_rate"]),
        predicate_noise=float(config["predicate_noise"]),
        relational_task_share=float(config["relational_task_share"]),
        generic_relational_hazards=str(
            config["generic_relational_hazards"]
        ),
    )
    task_by_id = {
        task.task_id: task
        for task in [*bench.train_tasks, *bench.test_tasks]
    }
    graph = SkillGraph.from_skills(
        bench.skills, include_ground_truth_positive=True
    )
    hyperparams = {
        "ema_alpha": float(config["ema_alpha"]),
        "conflict_weight": float(config["conflict_weight"]),
        "substitute_weight": float(config["substitute_weight"]),
        "exploration_rate": float(config["exploration_rate_fcsg"]),
        "type_eps": float(config["type_eps"]),
        "type_weight": float(config["type_weight"]),
    }
    retriever = build_retriever(
        method, int(config["budget"]), hyperparams=hyperparams
    )
    graph.ema_alpha = hyperparams["ema_alpha"]
    graph.third_skill_control = retriever.third_skill_control
    graph.negative_update_mode = retriever.graph_update_mode
    graph.negative_evidence_threshold = retriever.evidence_threshold
    graph.source_target_attribution = (
        retriever.source_target_attribution
    )
    graph.context_similarity_threshold = (
        retriever.context_similarity_threshold
    )

    diagnoser = OracleDiagnoser()
    events: list[dict] = []
    observation_counts: Counter = Counter()
    with (item / "traces.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["method"] != method:
                continue
            trace = ExecutionTrace(**record)
            task = task_by_id[trace.task_id]
            context = observable_task_context(task.domain, task.query)
            if trace.success:
                graph.update_from_success(
                    trace.selected_skills,
                    trace.assignments,
                    trace.reward,
                )
                continue
            for diagnosis in diagnoser.diagnose(trace):
                event: dict | None = None
                if (
                    diagnosis.failure_type in EDGE_TYPES
                    and diagnosis.source_skill
                    and diagnosis.target_skill
                ):
                    edge_type = EDGE_TYPES[diagnosis.failure_type]
                    relation_key = (
                        edge_type,
                        diagnosis.source_skill,
                        diagnosis.target_skill,
                    )
                    prior = [
                        (stored_context, evidence)
                        for (
                            stored_type,
                            source,
                            target,
                            stored_context,
                        ), evidence in graph.contextual_negative_evidence.items()
                        if (stored_type, source, target) == relation_key
                    ]
                    similarities = [
                        jaccard(context, stored_context)
                        for stored_context, _ in prior
                    ]
                    max_similarity = max(similarities, default=0.0)
                    max_weight = graph.contextual_relation_weight(
                        diagnosis.source_skill,
                        diagnosis.target_skill,
                        edge_type,
                        context,
                    )
                    signature_key = (*relation_key, context)
                    before_exact = float(
                        graph.contextual_negative_evidence.get(
                            signature_key, 0.0
                        )
                    )
                    event = {
                        "share": share,
                        "seed": seed,
                        "method": method,
                        "round": trace.round_idx,
                        "task_id": trace.task_id,
                        "failure_type": diagnosis.failure_type,
                        "source": diagnosis.source_skill,
                        "target": diagnosis.target_skill,
                        "context": " ".join(context),
                        "context_token_count": len(context),
                        "prior_relation_signatures": len(prior),
                        "exact_seen_before": before_exact > 0,
                        "max_similarity_before": max_similarity,
                        "similar_seen_before": (
                            max_similarity
                            >= graph.context_similarity_threshold
                        ),
                        "max_weight_before": max_weight,
                        "active_before": (
                            max_weight
                            >= graph.negative_evidence_threshold
                        ),
                        "evidence_threshold": (
                            graph.negative_evidence_threshold
                        ),
                        "similarity_threshold": (
                            graph.context_similarity_threshold
                        ),
                        "_signature_key": signature_key,
                        "_before_exact": before_exact,
                    }
                graph.update_from_diagnosis(
                    diagnosis,
                    selected=trace.selected_skills,
                    context=context,
                )
                if event is not None:
                    signature_key = event.pop("_signature_key")
                    before_exact = event.pop("_before_exact")
                    after_exact = float(
                        graph.contextual_negative_evidence.get(
                            signature_key, 0.0
                        )
                    )
                    increment = after_exact - before_exact
                    event["stored_increment"] = increment
                    event["stored"] = increment > 0
                    if increment > 0:
                        observation_counts[signature_key] += 1
                    events.append(event)

    evidence_by_relation: dict[tuple[str, str, str], list[float]] = (
        defaultdict(list)
    )
    for (
        edge_type,
        source,
        target,
        _context,
    ), evidence in graph.contextual_negative_evidence.items():
        evidence_by_relation[(edge_type, source, target)].append(
            float(evidence)
        )
    relation_context_counts = [
        len(values) for values in evidence_by_relation.values()
    ]
    concentration = [
        max(values) / sum(values)
        for values in evidence_by_relation.values()
        if sum(values) > 0
    ]
    signatures = list(graph.contextual_negative_evidence)
    active_signatures = sum(
        graph.contextual_negative_evidence[key]
        >= graph.negative_evidence_threshold
        for key in signatures
    )
    pending_signatures = sum(
        0
        < graph.contextual_negative_evidence[key]
        < graph.negative_evidence_threshold
        for key in signatures
    )
    stored_events = [event for event in events if event["stored"]]
    summary = {
        "share": share,
        "seed": seed,
        "method": method,
        "relational_failure_events": len(events),
        "stored_relational_events": len(stored_events),
        "active_before_count": sum(
            event["active_before"] for event in stored_events
        ),
        "active_before_rate": (
            float(np.mean([event["active_before"] for event in stored_events]))
            if stored_events
            else float("nan")
        ),
        "exact_repeat_rate": (
            float(
                np.mean(
                    [event["exact_seen_before"] for event in stored_events]
                )
            )
            if stored_events
            else float("nan")
        ),
        "similar_repeat_rate": (
            float(
                np.mean(
                    [event["similar_seen_before"] for event in stored_events]
                )
            )
            if stored_events
            else float("nan")
        ),
        "no_similar_context_rate": (
            float(
                np.mean(
                    [
                        not event["similar_seen_before"]
                        for event in stored_events
                    ]
                )
            )
            if stored_events
            else float("nan")
        ),
        "similar_but_inactive_rate": (
            float(
                np.mean(
                    [
                        event["similar_seen_before"]
                        and not event["active_before"]
                        for event in stored_events
                    ]
                )
            )
            if stored_events
            else float("nan")
        ),
        "mean_max_similarity_before": (
            float(
                np.mean(
                    [
                        event["max_similarity_before"]
                        for event in stored_events
                    ]
                )
            )
            if stored_events
            else float("nan")
        ),
        "relation_keys": len(evidence_by_relation),
        "context_signatures": len(signatures),
        "active_context_signatures": active_signatures,
        "pending_context_signatures": pending_signatures,
        "mean_signatures_per_relation": (
            float(np.mean(relation_context_counts))
            if relation_context_counts
            else float("nan")
        ),
        "singleton_signature_fraction": (
            float(
                np.mean(
                    [
                        observation_counts[key] == 1
                        for key in observation_counts
                    ]
                )
            )
            if observation_counts
            else float("nan")
        ),
        "mean_relation_evidence_concentration": (
            float(np.mean(concentration))
            if concentration
            else float("nan")
        ),
    }

    final_metrics = pd.read_csv(item / "metrics.csv")
    final_metrics = final_metrics[
        (final_metrics["method"] == method)
        & (final_metrics["round"] == final_metrics["round"].max())
    ]
    errors: list[str] = []
    if len(final_metrics) != 1:
        errors.append("missing or duplicate final metric row")
    else:
        logged_active = int(
            final_metrics.iloc[0]["learned_context_relations"]
        )
        logged_pending = int(
            final_metrics.iloc[0]["pending_context_relations"]
        )
        if logged_active != active_signatures:
            errors.append(
                f"active reconstruction={active_signatures}, "
                f"logged={logged_active}"
            )
        if logged_pending != pending_signatures:
            errors.append(
                f"pending reconstruction={pending_signatures}, "
                f"logged={logged_pending}"
            )
    return events, summary, errors


def main() -> None:
    args = parse_args()
    indir = resolve(args.indir)
    audit_paths = [
        path
        for path in (
            indir / "context_audit.json",
            indir / "final_audit.json",
        )
        if path.exists()
    ]
    if not audit_paths:
        raise SystemExit("run an artifact audit before fragmentation analysis")
    for audit_path in audit_paths:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if not audit.get("passed"):
            raise SystemExit(
                f"input artifact audit did not pass: {audit_path}"
            )

    all_events: list[dict] = []
    summaries: list[dict] = []
    errors: list[str] = []
    for share_dir in sorted(indir.glob("share_*")):
        share = parse_share(share_dir)
        for seed_dir in sorted(share_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_", 1)[1])
            available = set(
                pd.read_csv(seed_dir / "metrics.csv")["method"]
            )
            for method in CONTEXT_METHODS:
                if method not in available:
                    continue
                events, summary, item_errors = reconstruct_item(
                    seed_dir, share, seed, method
                )
                all_events.extend(events)
                summaries.append(summary)
                errors.extend(
                    f"{share:.2f}/seed_{seed}/{method}: {error}"
                    for error in item_errors
                )

    events_frame = pd.DataFrame(all_events)
    summary_frame = pd.DataFrame(summaries)
    events_frame.to_csv(
        indir / "context_fragmentation_events.csv", index=False
    )
    summary_frame.to_csv(
        indir / "context_fragmentation_by_seed.csv", index=False
    )
    aggregate_columns = [
        "active_before_rate",
        "exact_repeat_rate",
        "similar_repeat_rate",
        "no_similar_context_rate",
        "similar_but_inactive_rate",
        "mean_max_similarity_before",
        "relation_keys",
        "context_signatures",
        "active_context_signatures",
        "pending_context_signatures",
        "mean_signatures_per_relation",
        "singleton_signature_fraction",
        "mean_relation_evidence_concentration",
    ]
    aggregate = (
        summary_frame.groupby(["share", "method"])[aggregate_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    aggregate.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in aggregate.columns
    ]
    aggregate.to_csv(
        indir / "context_fragmentation_summary.csv", index=False
    )
    report = {
        "analysis": "context-relation-evidence-fragmentation-v1",
        "evaluator_only": True,
        "input": str(indir),
        "items_reconstructed": len(summaries),
        "relational_events": len(all_events),
        "reconstruction_passed": not errors and bool(summaries),
        "errors": errors,
        "notes": [
            "Task domain/query are reconstructed from the saved seed/config.",
            "Required skills and forbidden pairs are not read by retrieval.",
            "active_before is memory-state coverage before graph update; "
            "scheduled exploration may still ignore an active relation.",
        ],
    }
    (indir / "context_fragmentation_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[context-fragmentation] items={len(summaries)} "
        f"events={len(all_events)} errors={len(errors)} "
        f"passed={report['reconstruction_passed']}"
    )
    if not report["reconstruction_passed"]:
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
