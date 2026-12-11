"""Evaluator-only Phase-10 replay for pooling and exploration diagnostics.

The replay reconstructs only public task text plus saved online traces. It
compares max, top-3, and global evidence coverage before each relational
failure, records the actual policy decision, and marks scheduled relation
bypass exposure. Coverage is diagnostic and is not a counterfactual
completion estimate.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from evo_skill_graph.benchmark import build_synthetic_benchmark
from evo_skill_graph.execution import OracleDiagnoser
from evo_skill_graph.graph import SkillGraph
from evo_skill_graph.retrievers import build_retriever
from evo_skill_graph.run_experiment import (
    AttributionNoisyDiagnoser,
    configure_context_policy,
)
from evo_skill_graph.types import ExecutionTrace

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTEXT_METHODS = [
    "fcsg_ctx_global_t2_safe",
    "fcsg_ctx_max_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_bypass",
    "fcsg_ctx_bayes_t2_s50_safe",
    "fcsg_ctx_bayes_hybrid_t2_s50_safe",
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
        default=Path("runs/phase10_remediation_v2"),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_value(name: str, prefix: str) -> float:
    match = re.fullmatch(rf"{prefix}_(\d+)p(\d+)", name)
    if not match:
        raise ValueError(name)
    return float(f"{match.group(1)}.{match.group(2)}")


def relation_weight_under(
    graph: SkillGraph,
    mode: str,
    top_k: int,
    source: str,
    target: str,
    edge_type: str,
    context: tuple[str, ...],
) -> float:
    old_mode = graph.context_pooling_mode
    old_top_k = graph.context_top_k
    try:
        graph.context_pooling_mode = mode
        graph.context_top_k = top_k
        return graph.contextual_relation_weight(
            source, target, edge_type, context
        )
    finally:
        graph.context_pooling_mode = old_mode
        graph.context_top_k = old_top_k


def reconstruct(
    path: Path,
    share: float,
    noise: float,
    seed: int,
    method: str,
) -> tuple[list[dict], dict, list[str]]:
    config = json.loads(
        (path / "experiment_config.json").read_text(encoding="utf-8")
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
    tasks = {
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
    graph.source_target_attribution = retriever.source_target_attribution
    configure_context_policy(graph, retriever)
    base_diagnoser = OracleDiagnoser()
    diagnoser = (
        AttributionNoisyDiagnoser(base_diagnoser, noise, seed)
        if noise > 0
        else base_diagnoser
    )

    events: list[dict] = []
    within_round: defaultdict[int, int] = defaultdict(int)
    with (path / "traces.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["method"] != method:
                continue
            trace = ExecutionTrace(**record)
            within_round[trace.round_idx] += 1
            online_position = within_round[trace.round_idx]
            call_index = (
                trace.round_idx
                * (
                    int(config["tasks_per_round"])
                    + int(config["eval_tasks_per_round"])
                )
                + online_position
            )
            schedule_period = max(
                1,
                int(
                    1.0
                    / float(config["exploration_rate_fcsg"])
                ),
            )
            scheduled = (
                float(config["exploration_rate_fcsg"]) > 0
                and call_index % schedule_period == 0
            )
            task = tasks[trace.task_id]
            context = retriever.context_for_task(task)
            if trace.success:
                graph.update_from_success(
                    trace.selected_skills,
                    trace.assignments,
                    trace.reward,
                    context=context,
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
                    source = diagnosis.source_skill
                    target = diagnosis.target_skill
                    matching_contexts = [
                        stored_context
                        for (
                            stored_type,
                            stored_source,
                            stored_target,
                            stored_context,
                        ) in graph.contextual_negative_evidence
                        if stored_type == edge_type
                        and stored_source == source
                        and stored_target == target
                    ]
                    similarities = [
                        graph._context_similarity(
                            context, stored_context
                        )
                        for stored_context in matching_contexts
                    ]
                    max_similarity = max(similarities, default=0.0)
                    max_weight = relation_weight_under(
                        graph,
                        "max",
                        1,
                        source,
                        target,
                        edge_type,
                        context,
                    )
                    top3_weight = relation_weight_under(
                        graph,
                        "topk_sum",
                        3,
                        source,
                        target,
                        edge_type,
                        context,
                    )
                    global_weight = relation_weight_under(
                        graph,
                        "global_sum",
                        1,
                        source,
                        target,
                        edge_type,
                        context,
                    )
                    actual_active = graph.contextual_relation_active(
                        source, target, edge_type, context
                    )
                    belief = (
                        graph.contextual_relation_belief(
                            source,
                            target,
                            edge_type,
                            context,
                        )
                        if graph.context_activation_mode == "bayes"
                        else None
                    )
                    exact_key = (
                        edge_type,
                        source,
                        target,
                        context,
                    )
                    event = {
                        "share": share,
                        "noise": noise,
                        "seed": seed,
                        "method": method,
                        "round": trace.round_idx,
                        "task_id": trace.task_id,
                        "call_index": call_index,
                        "scheduled_exploration": scheduled,
                        "relation_bypass_enabled": bool(
                            retriever.bypass_relations_during_exploration
                        ),
                        "failure_type": diagnosis.failure_type,
                        "source": source,
                        "target": target,
                        "prior_relation_signatures": len(
                            matching_contexts
                        ),
                        "max_similarity_before": max_similarity,
                        "similar_seen_before": (
                            max_similarity
                            >= graph.context_similarity_threshold
                        ),
                        "max_weight_before": max_weight,
                        "top3_weight_before": top3_weight,
                        "global_weight_before": global_weight,
                        "max_active_before": (
                            max_weight
                            >= graph.negative_evidence_threshold
                        ),
                        "top3_active_before": (
                            top3_weight
                            >= graph.negative_evidence_threshold
                        ),
                        "global_active_before": (
                            global_weight
                            >= graph.negative_evidence_threshold
                        ),
                        "actual_active_before": actual_active,
                        "bypass_exposed": bool(
                            actual_active
                            and scheduled
                            and retriever.bypass_relations_during_exploration
                        ),
                        "posterior_mean": (
                            belief["posterior_mean"]
                            if belief is not None
                            else float("nan")
                        ),
                        "posterior_variance": (
                            belief["posterior_variance"]
                            if belief is not None
                            else float("nan")
                        ),
                        "local_negative": (
                            belief["local_negative"]
                            if belief is not None
                            else float("nan")
                        ),
                        "local_positive": (
                            belief["local_positive"]
                            if belief is not None
                            else float("nan")
                        ),
                        "_exact_key": exact_key,
                        "_before": float(
                            graph.contextual_negative_evidence.get(
                                exact_key, 0.0
                            )
                        ),
                    }
                graph.update_from_diagnosis(
                    diagnosis,
                    selected=trace.selected_skills,
                    context=context,
                )
                if event is not None:
                    exact_key = event.pop("_exact_key")
                    before = event.pop("_before")
                    increment = float(
                        graph.contextual_negative_evidence.get(
                            exact_key, 0.0
                        )
                    ) - before
                    event["stored_increment"] = increment
                    event["stored"] = increment > 0
                    events.append(event)

    stored_events = [event for event in events if event["stored"]]
    signatures = list(graph.contextual_negative_evidence)
    raw_active = sum(
        graph.contextual_negative_evidence[key]
        >= graph.negative_evidence_threshold
        for key in signatures
    )
    raw_pending = sum(
        0
        < graph.contextual_negative_evidence[key]
        < graph.negative_evidence_threshold
        for key in signatures
    )

    def rate(field: str) -> float:
        return (
            float(np.mean([event[field] for event in stored_events]))
            if stored_events
            else float("nan")
        )

    summary = {
        "share": share,
        "noise": noise,
        "seed": seed,
        "method": method,
        "relational_events": len(events),
        "stored_relational_events": len(stored_events),
        "max_coverage_rate": rate("max_active_before"),
        "top3_coverage_rate": rate("top3_active_before"),
        "global_coverage_rate": rate("global_active_before"),
        "actual_coverage_rate": rate("actual_active_before"),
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
        "similar_but_max_inactive_rate": (
            float(
                np.mean(
                    [
                        event["similar_seen_before"]
                        and not event["max_active_before"]
                        for event in stored_events
                    ]
                )
            )
            if stored_events
            else float("nan")
        ),
        "scheduled_failure_rate": rate("scheduled_exploration"),
        "bypass_exposed_rate": rate("bypass_exposed"),
        "actual_active_count": sum(
            event["actual_active_before"] for event in stored_events
        ),
        "actual_active_scheduled_count": sum(
            event["actual_active_before"]
            and event["scheduled_exploration"]
            for event in stored_events
        ),
        "bypass_exposed_count": sum(
            event["bypass_exposed"] for event in stored_events
        ),
        "raw_active_signatures": raw_active,
        "raw_pending_signatures": raw_pending,
        "positive_signatures": len(
            graph.contextual_positive_evidence
        ),
    }
    final = pd.read_csv(path / "metrics.csv")
    final = final[
        (final["method"] == method)
        & (final["round"] == final["round"].max())
    ]
    errors: list[str] = []
    if len(final) != 1:
        errors.append("missing or duplicate final metric")
    else:
        logged_active = int(
            final.iloc[0]["learned_context_relations"]
        )
        logged_pending = int(
            final.iloc[0]["pending_context_relations"]
        )
        if logged_active != raw_active:
            errors.append(
                f"raw active={raw_active}, logged={logged_active}"
            )
        if logged_pending != raw_pending:
            errors.append(
                f"raw pending={raw_pending}, logged={logged_pending}"
            )
    return events, summary, errors


def main() -> None:
    args = parse_args()
    indir = resolve(args.indir)
    audit_path = indir / "final_audit.json"
    if not audit_path.exists():
        raise SystemExit("run the Phase-10 audit before replay")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("passed"):
        raise SystemExit("Phase-10 audit did not pass")

    all_events: list[dict] = []
    summaries: list[dict] = []
    errors: list[str] = []
    for share_dir in sorted(indir.glob("share_*")):
        share = parse_value(share_dir.name, "share")
        for noise_dir in sorted(share_dir.glob("noise_*")):
            noise = parse_value(noise_dir.name, "noise")
            for seed_dir in sorted(noise_dir.glob("seed_*")):
                seed = int(seed_dir.name.split("_", 1)[1])
                available = set(
                    pd.read_csv(seed_dir / "metrics.csv")["method"]
                )
                for method in CONTEXT_METHODS:
                    if method not in available:
                        continue
                    events, summary, local = reconstruct(
                        seed_dir,
                        share,
                        noise,
                        seed,
                        method,
                    )
                    all_events.extend(events)
                    summaries.append(summary)
                    errors.extend(
                        f"{share:.2f}/{noise:.2f}/seed_{seed}/"
                        f"{method}: {error}"
                        for error in local
                    )

    events_frame = pd.DataFrame(all_events)
    summary_frame = pd.DataFrame(summaries)
    events_frame.to_csv(
        indir / "phase10_replay_events.csv", index=False
    )
    summary_frame.to_csv(
        indir / "phase10_replay_by_seed.csv", index=False
    )
    aggregate_columns = [
        "max_coverage_rate",
        "top3_coverage_rate",
        "global_coverage_rate",
        "actual_coverage_rate",
        "no_similar_context_rate",
        "similar_but_max_inactive_rate",
        "scheduled_failure_rate",
        "bypass_exposed_rate",
        "actual_active_count",
        "actual_active_scheduled_count",
        "bypass_exposed_count",
        "raw_active_signatures",
        "raw_pending_signatures",
        "positive_signatures",
    ]
    aggregate = (
        summary_frame.groupby(["share", "noise", "method"])[
            aggregate_columns
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    aggregate.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else str(column)
        for column in aggregate.columns
    ]
    aggregate.to_csv(
        indir / "phase10_replay_summary.csv", index=False
    )
    report = {
        "analysis": "phase10-pooling-exploration-replay-v1",
        "evaluator_only": True,
        "items_reconstructed": len(summaries),
        "relational_events": len(all_events),
        "reconstruction_passed": not errors and bool(summaries),
        "errors": errors,
        "causal_boundary": (
            "Weights and active-before flags are memory-state coverage. "
            "Only the prospectively matched safe-vs-bypass policy contrast "
            "supports a trajectory-level exploration comparison."
        ),
    }
    (indir / "phase10_replay_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[phase10-replay] items={len(summaries)} "
        f"events={len(all_events)} errors={len(errors)} "
        f"passed={report['reconstruction_passed']}"
    )
    if not report["reconstruction_passed"]:
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
