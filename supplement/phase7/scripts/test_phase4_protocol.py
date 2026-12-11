"""Fast regression checks for the Phase 4 evaluation protocol.

The test is intentionally runnable without pytest:
    python scripts/test_phase4_protocol.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def benchmark_fingerprint(share: float | None) -> tuple:
    from evo_skill_graph.benchmark import build_synthetic_benchmark

    kwargs = {}
    if share is not None:
        kwargs["relational_task_share"] = share
    benchmark = build_synthetic_benchmark(
        library_size=100,
        tasks_per_split=80,
        seed=42,
        conflict_rate=0.30,
        substitute_rate=0.35,
        **kwargs,
    )
    return tuple(
        (
            task.task_id,
            task.query,
            task.required_skills,
            task.forbidden_pairs,
            task.expected_executor,
        )
        for task in benchmark.train_tasks + benchmark.test_tasks
    )


def main() -> None:
    from evo_skill_graph.benchmark import build_synthetic_benchmark

    # r=0.44 must be a true backward-compatible alias for the historical
    # profile mixture.
    assert benchmark_fingerprint(None) == benchmark_fingerprint(0.44)

    # In the stricter profile-only mode, r=0 must literally remove every
    # task-level forbidden pair. Dedicated relational profiles restore them
    # as soon as their mass is non-zero.
    strict_zero = build_synthetic_benchmark(
        library_size=300,
        tasks_per_split=120,
        seed=42,
        conflict_rate=0.30,
        substitute_rate=0.35,
        relational_task_share=0.0,
        generic_relational_hazards="exclude",
    )
    assert all(
        not task.forbidden_pairs
        for task in strict_zero.train_tasks + strict_zero.test_tasks
    )
    strict_relational = build_synthetic_benchmark(
        library_size=300,
        tasks_per_split=120,
        seed=42,
        conflict_rate=0.30,
        substitute_rate=0.35,
        relational_task_share=0.20,
        generic_relational_hazards="exclude",
    )
    assert any(
        task.forbidden_pairs
        for task in strict_relational.train_tasks
        + strict_relational.test_tasks
    )

    # Simulator relations must be task-scoped: identical selected skills are
    # allowed when the pair is absent from the task and rejected when listed.
    from evo_skill_graph.execution import Simulator
    from evo_skill_graph.graph import (
        SkillGraph,
        observable_task_context,
    )
    from evo_skill_graph.retrievers import (
        add_prerequisites,
        build_retriever,
        prerequisite_closure,
    )
    from evo_skill_graph.types import Diagnosis, Executor, Skill, Task

    core = Skill("core", "core", "d", ("core",))
    decoy = Skill(
        "decoy",
        "decoy",
        "d",
        ("decoy",),
        conflicts=("core",),
    )
    simulator = Simulator({"core": core, "decoy": decoy})
    allowed_task = Task(
        "allowed",
        "d",
        "q",
        ("core",),
        forbidden_pairs=(),
    )
    forbidden_task = Task(
        "forbidden",
        "d",
        "q",
        ("core",),
        forbidden_pairs=(("decoy", "core"),),
    )
    allowed_trace = simulator.execute(
        "test", 0, allowed_task, ["decoy"], {}
    )
    forbidden_trace = simulator.execute(
        "test", 0, forbidden_task, ["decoy"], {}
    )
    assert allowed_trace.failure_type == "missing_required"
    assert forbidden_trace.failure_type == "skill_conflict"

    # Complete-closure invariant: a chain is emitted prerequisite-first only
    # when the whole closure fits.  An oversized root is skipped rather than
    # returning a composition with a guaranteed prerequisite failure.
    chain_skills = [
        Skill("p0", "p0", "d", ("op0",)),
        Skill("p1", "p1", "d", ("op1",), prerequisites=("p0",)),
        Skill("tail", "tail", "d", ("op2",), prerequisites=("p1",)),
        Skill("free", "free", "d", ("op3",)),
    ]
    chain_graph = SkillGraph.from_skills(chain_skills)
    assert prerequisite_closure(
        chain_graph, "tail"
    ) == ["p0", "p1", "tail"]
    assert add_prerequisites(
        chain_graph, ["tail"], 3
    ) == ["p0", "p1", "tail"]
    assert add_prerequisites(chain_graph, ["tail"], 2) == []
    assert add_prerequisites(
        chain_graph, ["free", "tail"], 2
    ) == ["free"]

    # Calibrated graph update: threshold-two evidence creates exactly one
    # directed culprit->protected edge.  The protected target receives no
    # failure count, sample, or reverse edge.
    pair_skills = [
        Skill("decoy", "decoy", "d", ("op0",), quality=2.0),
        Skill("core", "core", "d", ("op0",), quality=1.0),
    ]
    pair_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    calibrated = build_retriever(
        "fcsg_v2_t2",
        budget=1,
        hyperparams={"exploration_rate": 0.0},
    )
    pair_graph.negative_update_mode = calibrated.graph_update_mode
    pair_graph.negative_evidence_threshold = calibrated.evidence_threshold
    pair_graph.source_target_attribution = (
        calibrated.source_target_attribution
    )
    conflict = Diagnosis(
        "skill_conflict", "decoy", "core", reason="test"
    )
    pair_graph.update_from_diagnosis(
        conflict, selected=["decoy", "core"]
    )
    assert not pair_graph.has_edge(
        "decoy", "core", "conflicts_with"
    )
    pair_graph.update_from_diagnosis(
        conflict, selected=["decoy", "core"]
    )
    assert pair_graph.get_edge_weight(
        "decoy", "core", "conflicts_with"
    ) == 1.0
    assert not pair_graph.has_edge(
        "core", "decoy", "conflicts_with"
    )
    assert pair_graph.skill_sample_count["core"] == 0
    assert pair_graph.failure_risk("core") == 0.0

    # A protected target can displace an already selected culprit even when
    # the budget is full.  The same edge therefore removes the decoy without
    # globally suppressing the required core.
    replacement_task = Task(
        "replacement", "d", "op0", ("core",)
    )
    replacement, _ = calibrated.retrieve(
        replacement_task,
        pair_graph,
        [Executor("exec_d", "exec_d", ("d",))],
    )
    assert replacement == ["core"]

    # Missing-skill feedback may add corrective structure/positive utility
    # but must not become generic failure risk in source-target mode.
    attribution_graph = SkillGraph.from_skills(pair_skills)
    attribution_graph.source_target_attribution = True
    attribution_graph.update_from_diagnosis(
        Diagnosis(
            "missing_required", "core", reason="test missing"
        ),
        selected=["decoy"],
    )
    assert attribution_graph.failure_risk("core") == 0.0
    assert attribution_graph.skill_utility["core"] >= 0.0
    before_sample = attribution_graph.skill_sample_count["decoy"]
    before_utility = attribution_graph.skill_utility["decoy"]
    attribution_graph.executor_affinity[("decoy", "exec_bad")] = 1.0
    attribution_graph.update_from_diagnosis(
        Diagnosis(
            "executor_mismatch",
            "decoy",
            executor_id="exec_bad",
            reason="test executor",
        ),
        selected=["decoy"],
    )
    assert attribution_graph.skill_sample_count["decoy"] == before_sample
    assert attribution_graph.skill_utility["decoy"] == before_utility
    assert attribution_graph.failure_risk("decoy") == 0.0
    assert (
        attribution_graph.executor_affinity[("decoy", "exec_bad")]
        < 1.0
    )

    # Context-indexed relations activate only in a sufficiently similar
    # public domain/query context. No global negative graph edge is created.
    context_a = observable_task_context(
        "d", "task: collect -> verify in d environment"
    )
    context_b = observable_task_context(
        "d", "task: render -> deploy in d environment"
    )
    assert context_a != context_b
    contextual_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    contextual_retriever = build_retriever(
        "fcsg_ctx_t2_s50",
        budget=1,
        hyperparams={"exploration_rate": 0.0},
    )
    contextual_graph.negative_update_mode = (
        contextual_retriever.graph_update_mode
    )
    contextual_graph.negative_evidence_threshold = (
        contextual_retriever.evidence_threshold
    )
    contextual_graph.context_similarity_threshold = (
        contextual_retriever.context_similarity_threshold
    )
    contextual_graph.source_target_attribution = True
    contextual_graph.update_from_diagnosis(
        conflict,
        selected=["decoy", "core"],
        context=context_a,
    )
    assert not contextual_graph.contextual_relation_active(
        "decoy", "core", "conflicts_with", context_a
    )
    contextual_graph.update_from_diagnosis(
        conflict,
        selected=["decoy", "core"],
        context=context_a,
    )
    assert contextual_graph.contextual_relation_active(
        "decoy", "core", "conflicts_with", context_a
    )
    assert not contextual_graph.contextual_relation_active(
        "decoy", "core", "conflicts_with", context_b
    )
    assert not contextual_graph.has_edge(
        "decoy", "core", "conflicts_with"
    )
    context_task_a = Task(
        "context_a",
        "d",
        "task: collect -> verify in d environment",
        ("core",),
    )
    context_task_b = Task(
        "context_b",
        "d",
        "task: render -> deploy in d environment",
        ("decoy",),
    )
    selected_a, _ = contextual_retriever.retrieve(
        context_task_a,
        contextual_graph,
        [Executor("exec_d", "exec_d", ("d",))],
    )
    selected_b, _ = contextual_retriever.retrieve(
        context_task_b,
        contextual_graph,
        [Executor("exec_d", "exec_d", ("d",))],
    )
    assert selected_a == ["core"]
    assert selected_b == ["decoy"]

    try:
        build_synthetic_benchmark(
            library_size=80,
            tasks_per_split=20,
            seed=1,
            relational_task_share=0.96,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("invalid relational_task_share was accepted")

    # Diagnosis-noise draws for one method must not depend on whether another
    # method is evaluated before, after, or interleaved with it.
    from evo_skill_graph.run_experiment import NoisyDiagnoser
    from evo_skill_graph.types import ExecutionTrace

    class FixedDiagnoser:
        @staticmethod
        def diagnose(_trace):
            return [Diagnosis("skill_conflict", "a", "b")]

    traces_a = [
        ExecutionTrace(
            "method_a", 0, f"a_{index}", ["a", "b"], {"a": "exec_a"},
            False, "skill_conflict", {}, 0.0, 280,
        )
        for index in range(12)
    ]
    traces_b = [
        ExecutionTrace(
            "method_b", 0, f"b_{index}", ["a", "b"], {"a": "exec_a"},
            False, "skill_conflict", {}, 0.0, 280,
        )
        for index in range(12)
    ]
    sequential = NoisyDiagnoser(FixedDiagnoser(), 0.5, 7)
    seq_a = [sequential.diagnose(trace) for trace in traces_a]
    seq_b = [sequential.diagnose(trace) for trace in traces_b]
    interleaved = NoisyDiagnoser(FixedDiagnoser(), 0.5, 7)
    int_a, int_b = [], []
    for trace_a, trace_b in zip(traces_a, traces_b):
        int_a.append(interleaved.diagnose(trace_a))
        int_b.append(interleaved.diagnose(trace_b))
    assert seq_a == int_a
    assert seq_b == int_b

    environment = dict(os.environ)
    environment["PYTHONPATH"] = (
        str(REPO_ROOT / "src")
        + os.pathsep
        + environment.get("PYTHONPATH", "")
    )
    with tempfile.TemporaryDirectory(prefix="fcsg_phase4_") as temp_dir:
        output = Path(temp_dir)
        command = [
            sys.executable,
            "-m",
            "evo_skill_graph.run_experiment",
            "--rounds",
            "2",
            "--tasks-per-round",
            "8",
            "--eval-tasks-per-round",
            "12",
            "--tasks-per-split",
            "30",
            "--library-size",
            "80",
            "--seed",
            "7",
            "--relational-task-share",
            "0.0",
            "--generic-relational-hazards",
            "exclude",
            "--eval-task-policy",
            "shared",
            "--method-rng-policy",
            "isolated",
            "--methods",
            "fcsg",
            "skillsdag_plus",
            "fcsg_v2_t1",
            "fcsg_v2_t2",
            "fcsg_v2_t3",
            "fcsg_v2_t2_no_replace",
            "fcsg_ctx_t1_s50",
            "fcsg_ctx_t2_s50",
            "fcsg_ctx_t2_s75",
            "--outdir",
            str(output),
            "--quiet",
        ]
        subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        manifest = pd.read_csv(output / "eval_task_manifest.csv")
        for _, group in manifest.groupby("round"):
            task_sets = [
                frozenset(rows["task_id"])
                for _, rows in group.groupby("method")
            ]
            assert len(task_sets) == 9
            assert all(task_set == task_sets[0] for task_set in task_sets)
        eval_metrics = pd.read_csv(output / "eval_metrics.csv")
        v2_methods = [
            "fcsg_v2_t1",
            "fcsg_v2_t2",
            "fcsg_v2_t3",
            "fcsg_v2_t2_no_replace",
            "fcsg_ctx_t1_s50",
            "fcsg_ctx_t2_s50",
            "fcsg_ctx_t2_s75",
        ]
        comparison_columns = [
            column
            for column in eval_metrics.columns
            if column != "method"
        ]
        reference = (
            eval_metrics[eval_metrics["method"] == v2_methods[0]]
            [comparison_columns]
            .reset_index(drop=True)
        )
        for method in v2_methods[1:]:
            candidate = (
                eval_metrics[eval_metrics["method"] == method]
                [comparison_columns]
                .reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(reference, candidate)
        config_text = (output / "experiment_config.json").read_text(
            encoding="utf-8"
        )
        assert '"eval_task_policy": "shared"' in config_text
        assert '"method_rng_policy": "isolated"' in config_text
        assert "api_key" not in config_text

    print("[phase4 protocol] all checks passed")


if __name__ == "__main__":
    main()
