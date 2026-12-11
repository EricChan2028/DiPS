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
        observable_task_context_hybrid,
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

    # Phase-10 representation sensitivity: the legacy set signature is
    # order-invariant, while the public unigram-bigram signature preserves
    # action order without gaining access to any private Task fields.
    forward_query = "task: collect -> verify in d environment"
    reverse_query = "task: verify -> collect in d environment"
    assert observable_task_context(
        "d", forward_query
    ) == observable_task_context("d", reverse_query)
    assert observable_task_context_hybrid(
        "d", forward_query
    ) != observable_task_context_hybrid("d", reverse_query)

    # Two individually sub-threshold buckets remain inactive under max but
    # cross threshold under the frozen top-3 kernel sum. The matched global
    # read pools the same context-keyed writes without a similarity gate.
    pool_context = observable_task_context("d", forward_query)
    nearby_context = observable_task_context(
        "d", "task: collect -> verify -> audit in d environment"
    )
    pooling_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    pooling_graph.negative_evidence_threshold = 2
    pooling_graph.context_similarity_threshold = 0.5
    pooling_graph.contextual_negative_evidence[
        ("conflicts_with", "decoy", "core", pool_context)
    ] = 1.2
    pooling_graph.contextual_negative_evidence[
        ("conflicts_with", "decoy", "core", nearby_context)
    ] = 1.0
    assert not pooling_graph.contextual_relation_active(
        "decoy", "core", "conflicts_with", pool_context
    )
    pooling_graph.context_pooling_mode = "topk_sum"
    pooling_graph.context_top_k = 3
    assert pooling_graph.contextual_relation_active(
        "decoy", "core", "conflicts_with", pool_context
    )
    pooling_graph.context_pooling_mode = "global_sum"
    assert pooling_graph.contextual_relation_weight(
        "decoy", "core", "conflicts_with", pool_context
    ) == 2.2

    # The empirical-Bayes gate activates with sufficient local negative
    # evidence and abstains after strong successful co-composition evidence.
    belief_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    belief_graph.context_pooling_mode = "topk_sum"
    belief_graph.context_top_k = 3
    belief_graph.context_activation_mode = "bayes"
    belief_graph.context_min_negative_evidence = 2.0
    belief_graph.contextual_negative_evidence[
        ("conflicts_with", "decoy", "core", pool_context)
    ] = 2.0
    assert belief_graph.contextual_relation_active(
        "decoy", "core", "conflicts_with", pool_context
    )
    belief_graph.contextual_positive_evidence[
        ("conflicts_with", "decoy", "core", pool_context)
    ] = 4.0
    belief = belief_graph.contextual_relation_belief(
        "decoy", "core", "conflicts_with", pool_context
    )
    assert not belief["active"]
    assert belief["posterior_mean"] < belief["decision_threshold"]

    # Success-side evidence exists only for Bayesian policies, covers both
    # directions and relation types, and is independently cloned.
    success_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    success_graph.context_activation_mode = "bayes"
    success_graph.update_from_success(
        ["decoy", "core"], {}, 1.0, context=pool_context
    )
    for edge_type in ("conflicts_with", "substitutes"):
        for source, target in (("decoy", "core"), ("core", "decoy")):
            assert success_graph.contextual_positive_evidence[
                (edge_type, source, target, pool_context)
            ] == 1.0
    non_bayes_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    non_bayes_graph.update_from_success(
        ["decoy", "core"], {}, 1.0, context=pool_context
    )
    assert not non_bayes_graph.contextual_positive_evidence
    cloned_success_graph = success_graph.clone()
    assert (
        cloned_success_graph.contextual_positive_evidence
        == success_graph.contextual_positive_evidence
    )
    cloned_success_graph.contextual_positive_evidence[
        ("conflicts_with", "decoy", "core", pool_context)
    ] += 1.0
    assert success_graph.contextual_positive_evidence[
        ("conflicts_with", "decoy", "core", pool_context)
    ] == 1.0

    # Factory and graph-policy transfer must preserve all Phase-10 settings.
    from evo_skill_graph.run_experiment import configure_context_policy

    phase10_specs = {
        "fcsg_ctx_global_t2_safe": ("global_sum", 1, "threshold"),
        "fcsg_ctx_max_t2_s50_safe": ("max", 1, "threshold"),
        "fcsg_ctx_top3_t2_s50_safe": (
            "topk_sum", 3, "threshold"
        ),
        "fcsg_ctx_top3_t2_s50_bypass": (
            "topk_sum", 3, "threshold"
        ),
        "fcsg_ctx_bayes_t2_s50_safe": ("topk_sum", 3, "bayes"),
        "fcsg_ctx_bayes_hybrid_t2_s50_safe": (
            "topk_sum", 3, "bayes"
        ),
    }
    for method_name, expected in phase10_specs.items():
        phase10_retriever = build_retriever(
            method_name,
            budget=1,
            hyperparams={"exploration_rate": 0.0},
        )
        phase10_graph = SkillGraph.from_skills(pair_skills)
        configure_context_policy(phase10_graph, phase10_retriever)
        assert (
            phase10_graph.context_pooling_mode,
            phase10_graph.context_top_k,
            phase10_graph.context_activation_mode,
        ) == expected
    assert (
        build_retriever(
            "fcsg_ctx_bayes_hybrid_t2_s50_safe",
            1,
        ).context_representation
        == "hybrid"
    )

    # Safe exploration still relaxes the score gate, but it never bypasses an
    # active relation. The matched bypass policy reproduces the old behavior.
    safe = build_retriever(
        "fcsg_ctx_top3_t2_s50_safe",
        budget=1,
        hyperparams={"exploration_rate": 0.15},
    )
    bypass = build_retriever(
        "fcsg_ctx_top3_t2_s50_bypass",
        budget=1,
        hyperparams={"exploration_rate": 0.15},
    )
    safe_graph = SkillGraph.from_skills(
        pair_skills, include_ground_truth_positive=False
    )
    configure_context_policy(safe_graph, safe)
    safe_graph.negative_evidence_threshold = 2
    safe_graph.contextual_negative_evidence[
        ("conflicts_with", "decoy", "core", pool_context)
    ] = 2.0
    bypass_graph = safe_graph.clone()
    safe._call_count = 5
    bypass._call_count = 5
    exploration_task = Task(
        "exploration", "d", forward_query, ("core",)
    )
    selected_safe, _ = safe.retrieve(
        exploration_task,
        safe_graph,
        [Executor("exec_d", "exec_d", ("d",))],
    )
    selected_bypass, _ = bypass.retrieve(
        exploration_task,
        bypass_graph,
        [Executor("exec_d", "exec_d", ("d",))],
    )
    assert selected_safe == ["core"]
    assert selected_bypass == ["decoy"]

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
    from evo_skill_graph.run_experiment import (
        AttributionNoisyDiagnoser,
        NoisyDiagnoser,
    )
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

    # Phase-10 attribution noise preserves relation label/target, changes
    # only to a distinct culprit, and uses method-independent nested draws.
    culprit_noise = AttributionNoisyDiagnoser(
        FixedDiagnoser(), 1.0, 7
    )
    culprit_trace = ExecutionTrace(
        "method_a",
        2,
        "shared_task",
        ["a", "b", "c"],
        {"a": "exec_a"},
        False,
        "skill_conflict",
        {},
        0.0,
        280,
    )
    corrupted = culprit_noise.diagnose(culprit_trace)[0]
    assert corrupted.failure_type == "skill_conflict"
    assert corrupted.target_skill == "b"
    assert corrupted.source_skill == "c"
    assert corrupted.source_skill != corrupted.target_skill
    low_noise = AttributionNoisyDiagnoser(FixedDiagnoser(), 0.1, 11)
    high_noise = AttributionNoisyDiagnoser(FixedDiagnoser(), 0.2, 11)
    low_corrupted, high_corrupted = set(), set()
    for index in range(100):
        trace = ExecutionTrace(
            "ignored_method",
            0,
            f"nested_{index}",
            ["a", "b", "c"],
            {"a": "exec_a"},
            False,
            "skill_conflict",
            {},
            0.0,
            280,
        )
        if low_noise.diagnose(trace)[0].source_skill != "a":
            low_corrupted.add(index)
        if high_noise.diagnose(trace)[0].source_skill != "a":
            high_corrupted.add(index)
    assert low_corrupted
    assert low_corrupted < high_corrupted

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
            "fcsg_ctx_global_t2_safe",
            "fcsg_ctx_max_t2_s50_safe",
            "fcsg_ctx_top3_t2_s50_safe",
            "fcsg_ctx_top3_t2_s50_bypass",
            "fcsg_ctx_bayes_t2_s50_safe",
            "fcsg_ctx_bayes_hybrid_t2_s50_safe",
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
            assert len(task_sets) == 15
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
            "fcsg_ctx_global_t2_safe",
            "fcsg_ctx_max_t2_s50_safe",
            "fcsg_ctx_top3_t2_s50_safe",
            "fcsg_ctx_top3_t2_s50_bypass",
            "fcsg_ctx_bayes_t2_s50_safe",
            "fcsg_ctx_bayes_hybrid_t2_s50_safe",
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
