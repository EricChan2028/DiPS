from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from dataclasses import replace

import pandas as pd
from tqdm import tqdm

from .benchmark import build_synthetic_benchmark
from .execution import OracleDiagnoser, Simulator
from .graph import SkillGraph, observable_task_context
from .qwen import QwenDiagnoser
from .retrievers import build_retriever
from .types import Diagnosis


METHODS = ["vector", "gos", "grasp", "skillmas_lite", "skilldag", "skillsmith", "kintsugi", "skillsdag_plus", "fcsg"]
ADAPTIVE_METHODS = {
    "vector", "gos", "grasp", "skillmas_lite",
    "fcsg", "fcsg_no_conflict", "fcsg_no_substitute", "fcsg_no_executor",
    "fcsg_no_third", "fcsg_no_type",
    "fcsg_v2_t1", "fcsg_v2_t2", "fcsg_v2_t3",
    "fcsg_v2_t2_no_replace",
    "fcsg_ctx_t1_s50", "fcsg_ctx_t2_s50",
    "fcsg_ctx_t2_s75",
    "fcsg_ctx_global_t2_safe",
    "fcsg_ctx_max_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_bypass",
    "fcsg_ctx_bayes_t2_s50_safe",
    "fcsg_ctx_bayes_hybrid_t2_s50_safe",
    "skilldag", "skillsmith", "skillsdag_plus",
}


CONTEXT_POLICY_FIELDS = (
    "context_similarity_threshold",
    "context_pooling_mode",
    "context_top_k",
    "context_activation_mode",
    "context_prior_strength",
    "context_min_negative_evidence",
    "false_allow_cost",
    "false_block_cost",
)


def configure_context_policy(graph: SkillGraph, retriever) -> None:
    """Transfer the complete read/write policy onto a shared graph."""
    defaults = SkillGraph(skills={})
    for field_name in CONTEXT_POLICY_FIELDS:
        setattr(
            graph,
            field_name,
            getattr(retriever, field_name, getattr(defaults, field_name)),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tasks-per-round", type=int, default=80)
    parser.add_argument("--library-size", type=int, default=300)
    parser.add_argument("--tasks-per-split", type=int, default=240)
    parser.add_argument("--conflict-rate", type=float, default=0.25)
    parser.add_argument("--substitute-rate", type=float, default=0.30)
    parser.add_argument(
        "--relational-task-share",
        type=float,
        default=None,
        help="Optional total probability mass assigned to conflict-trap, "
        "substitute-ambiguity, and hard-mixed task profiles. The historical "
        "default is 0.44. If omitted, the exact historical profile weights "
        "are preserved.",
    )
    parser.add_argument(
        "--generic-relational-hazards",
        choices=["include", "exclude"],
        default="include",
        help="Whether prerequisite-oriented and executor-challenge profiles "
        "also inherit forbidden decoy pairs. 'include' preserves the "
        "historical benchmark; 'exclude' reserves pairwise hazards for the "
        "dedicated relational profiles.",
    )
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=Path("runs/default"))
    parser.add_argument("--diagnoser", choices=["oracle", "qwen"], default="oracle")
    parser.add_argument("--diagnosis-noise", type=float, default=0.0)
    parser.add_argument(
        "--diagnosis-noise-mode",
        choices=["legacy", "attribution_crn"],
        default="legacy",
        help="Noise intervention. 'legacy' corrupts labels and endpoints; "
        "'attribution_crn' preserves relation type/target and corrupts only "
        "the culprit using task-keyed common random numbers.",
    )
    parser.add_argument("--eval-tasks-per-round", type=int, default=120)
    parser.add_argument(
        "--eval-task-policy",
        choices=["shared", "independent"],
        default="shared",
        help="Held-out sampling policy. 'shared' samples one task set per "
        "round and reuses it for every method (default, fair paired "
        "evaluation). 'independent' reproduces the historical behavior of "
        "sampling separately inside the method loop.",
    )
    parser.add_argument(
        "--method-rng-policy",
        choices=["isolated", "shared"],
        default="isolated",
        help="Exploration RNG policy. 'isolated' gives every method a "
        "persistent deterministic random stream, so results do not depend "
        "on method order. 'shared' reproduces the historical module-level "
        "random stream.",
    )
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--quiet", action="store_true")
    # Hyperparameter tuning (ICLR reviewer request #3)
    parser.add_argument("--ema-alpha", type=float, default=0.3,
                        help="EMA learning rate for executor affinity (default: 0.3)")
    parser.add_argument("--conflict-weight", type=float, default=3.0,
                        help="Conflict penalty weight in FCSG scoring (default: 3.0)")
    parser.add_argument("--substitute-weight", type=float, default=1.5,
                        help="Substitute penalty weight in FCSG scoring (default: 1.5)")
    parser.add_argument("--exploration-rate-fcsg", type=float, default=0.15,
                        help="Epsilon-greedy exploration rate for FCSG (default: 0.15)")
    # Typed-interface layer (review Q7)
    parser.add_argument("--type-eps", type=float, default=0.3,
                        help="Epsilon for sqsubseteq_eps predicate unification "
                        "in the FCSG type gate (default: 0.3)")
    parser.add_argument("--type-weight", type=float, default=2.0,
                        help="Penalty weight per unsatisfied precondition in "
                        "the FCSG type gate (default: 2.0)")
    parser.add_argument("--predicate-noise", type=float, default=0.30,
                        help="Benchmark-side consumer/producer predicate "
                        "surface-form noise level (default: 0.30)")
    # LLM diagnoser options
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the Qwen/DashScope LLM endpoint. "
        "Defaults to DASHSCOPE_API_KEY or QWEN_API_KEY env var.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Override the LLM base URL (auto-detected if omitted).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the LLM model name (auto-detected if omitted).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    # Determinism fix (audit honesty rule): the adaptive baselines'
    # epsilon-greedy exploration (``_enhanced_greedy_select`` in
    # retrievers.py) draws from the MODULE-LEVEL ``random`` generator, which
    # was previously never seeded — baseline runs were not reproducible.
    # Seeding it here makes every method's trajectory a pure function of
    # --seed.  (Historical runs predate this fix; all paper numbers must
    # come from new runs anyway — see docs/impl/core_third_executor.md.)
    random.seed(args.seed)

    bench = build_synthetic_benchmark(
        args.library_size,
        args.tasks_per_split,
        args.seed,
        conflict_rate=args.conflict_rate,
        substitute_rate=args.substitute_rate,
        predicate_noise=args.predicate_noise,
        relational_task_share=args.relational_task_share,
        generic_relational_hazards=args.generic_relational_hazards,
    )
    simulator = Simulator({s.skill_id: s for s in bench.skills})
    if args.diagnoser == "oracle":
        diagnoser = OracleDiagnoser()
    else:
        try:
            diagnoser = QwenDiagnoser(
                api_key=args.api_key,
                base_url=args.base_url,
                model=args.model,
            )
        except RuntimeError as exc:
            print(f"[WARNING] QwenDiagnoser init failed: {exc}")
            print("[WARNING] Falling back to OracleDiagnoser.")
            diagnoser = OracleDiagnoser()
    if args.diagnosis_noise > 0:
        if args.diagnosis_noise_mode == "attribution_crn":
            diagnoser = AttributionNoisyDiagnoser(
                diagnoser, args.diagnosis_noise, args.seed
            )
        else:
            diagnoser = NoisyDiagnoser(
                diagnoser, args.diagnosis_noise, args.seed
            )

    graphs = {m: SkillGraph.from_skills(bench.skills, include_ground_truth_positive=(m != "vector")) for m in args.methods}
    # Apply configurable EMA alpha to all graphs
    hyperparams = {
        "ema_alpha": args.ema_alpha,
        "conflict_weight": args.conflict_weight,
        "substitute_weight": args.substitute_weight,
        "exploration_rate": args.exploration_rate_fcsg,
        # Typed-interface gate (review Q7)
        "type_eps": args.type_eps,
        "type_weight": args.type_weight,
    }
    for g in graphs.values():
        g.ema_alpha = hyperparams["ema_alpha"]
    retrievers = {m: build_retriever(m, args.budget, hyperparams=hyperparams) for m in args.methods}
    # Some adaptive baselines use the module-level ``random`` generator for
    # epsilon-greedy exploration.  A single shared stream makes their random
    # draws depend on method ordering.  Preserve one stream per method and
    # swap its state in/out around that method's work so adding or reordering
    # another method cannot change its trajectory.
    method_rngs = {
        method: random.Random(f"evoskillgraph:{args.seed}:{method}")
        for method in args.methods
    }
    # Retriever-selected update policy lives on the shared graph.  Legacy
    # methods retain the graph defaults; calibrated candidates opt into
    # directed, evidence-gated updates and source/target attribution.
    for m in args.methods:
        retriever = retrievers[m]
        graph = graphs[m]
        graph.third_skill_control = getattr(
            retriever, "third_skill_control", True
        )
        graph.negative_update_mode = getattr(
            retriever, "graph_update_mode", "legacy"
        )
        graph.negative_evidence_threshold = getattr(
            retriever, "evidence_threshold", 1
        )
        graph.source_target_attribution = getattr(
            retriever, "source_target_attribution", False
        )
        configure_context_policy(graph, retriever)
    context_policy_manifest = {}
    for method, retriever in retrievers.items():
        context_policy_manifest[method] = {
            "graph_update_mode": getattr(
                retriever, "graph_update_mode", "legacy"
            ),
            "evidence_threshold": getattr(
                retriever, "evidence_threshold", 1
            ),
            "source_target_attribution": getattr(
                retriever, "source_target_attribution", False
            ),
            "context_representation": getattr(
                retriever, "context_representation", None
            ),
            "bypass_relations_during_exploration": getattr(
                retriever,
                "bypass_relations_during_exploration",
                None,
            ),
            **{
                field_name: getattr(graphs[method], field_name)
                for field_name in CONTEXT_POLICY_FIELDS
            },
        }
    (args.outdir / "context_policy_manifest.json").write_text(
        json.dumps(context_policy_manifest, indent=2),
        encoding="utf-8",
    )
    metrics_rows = []
    eval_rows = []
    # A4 (audit §2): per-domain success logging.  Logging only — task
    # generation, sampling and method behavior are untouched.
    per_domain_rows = []
    # Explicit held-out item manifest.  This makes the shared-task invariant
    # independently checkable without reconstructing the benchmark RNG.
    eval_task_manifest_rows = []
    trace_path = args.outdir / "traces.jsonl"
    # Persist the exact direct-run protocol without ever serializing an API
    # credential.  Root-level launchers may add their own run_config.json,
    # but every seed directory remains independently auditable.
    safe_args = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
        if key != "api_key"
    }
    safe_args["python_hash_seed"] = os.environ.get(
        "PYTHONHASHSEED", "unset"
    )
    (args.outdir / "experiment_config.json").write_text(
        json.dumps(safe_args, indent=2), encoding="utf-8"
    )

    with trace_path.open("w", encoding="utf-8") as trace_file:
        for round_idx in range(args.rounds):
            tasks = rng.sample(bench.train_tasks, min(args.tasks_per_round, len(bench.train_tasks)))
            shared_eval_tasks = None
            if args.eval_task_policy == "shared":
                shared_eval_tasks = rng.sample(
                    bench.test_tasks,
                    min(args.eval_tasks_per_round, len(bench.test_tasks)),
                )
            for method in args.methods:
                if args.method_rng_policy == "isolated":
                    random.setstate(method_rngs[method].getstate())
                traces = []
                for task in tqdm(tasks, desc=f"round {round_idx} {method}", disable=args.quiet):
                    graph = graphs[method]
                    selected, assignments = retrievers[method].retrieve(task, graph, bench.executors)
                    context_builder = getattr(
                        retrievers[method], "context_for_task", None
                    )
                    cached_context = getattr(
                        retrievers[method], "_retrieval_context", None
                    )
                    context = (
                        cached_context
                        if cached_context is not None
                        else (
                            context_builder(task)
                            if callable(context_builder)
                            else observable_task_context(
                                task.domain, task.query
                            )
                        )
                    )
                    trace = simulator.execute(method, round_idx, task, selected, assignments)
                    traces.append(trace)
                    if trace.success:
                        graph.update_from_success(
                            selected,
                            assignments,
                            trace.reward,
                            context=context,
                        )
                    elif method in ADAPTIVE_METHODS:
                        filtered = filter_diagnoses(method, diagnoser.diagnose(trace))
                        for diagnosis in filtered:
                            # ``selected`` feeds the third-skill-control
                            # evidence buffer (review Q5).
                            graph.update_from_diagnosis(
                                diagnosis,
                                selected=selected,
                                context=context,
                            )
                        # Retriever-internal learning (e.g. SkillSmith anti-pattern memory)
                        retrievers[method].update(trace, filtered)
                    trace_file.write(json.dumps(trace.__dict__, ensure_ascii=False) + "\n")
                metrics_rows.append(summarize(method, round_idx, traces, graphs[method]))
                per_domain_rows.extend(
                    summarize_domains(method, round_idx, "train_online", tasks, traces))
                if shared_eval_tasks is not None:
                    eval_tasks = shared_eval_tasks
                else:
                    eval_tasks = rng.sample(
                        bench.test_tasks,
                        min(args.eval_tasks_per_round, len(bench.test_tasks)),
                    )
                eval_traces = evaluate(method, round_idx, eval_tasks, retrievers[method], graphs[method], bench.executors, simulator)
                eval_task_manifest_rows.extend(
                    {
                        "round": round_idx,
                        "method": method,
                        "task_id": task.task_id,
                        "domain": task.domain,
                    }
                    for task in eval_tasks
                )
                eval_rows.append(summarize(method, round_idx, eval_traces, graphs[method]))
                per_domain_rows.extend(
                    summarize_domains(method, round_idx, "heldout_eval", eval_tasks, eval_traces))
                if args.method_rng_policy == "isolated":
                    method_rngs[method].setstate(random.getstate())

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(args.outdir / "metrics.csv", index=False)
    eval_metrics = pd.DataFrame(eval_rows)
    eval_metrics.to_csv(args.outdir / "eval_metrics.csv", index=False)
    # A4: separate file, so existing consumers of metrics.csv /
    # eval_metrics.csv are unaffected (backward compatible).
    pd.DataFrame(per_domain_rows).to_csv(
        args.outdir / "per_domain_metrics.csv", index=False)
    pd.DataFrame(eval_task_manifest_rows).to_csv(
        args.outdir / "eval_task_manifest.csv", index=False
    )
    final = metrics[metrics["round"] == metrics["round"].max()].sort_values("success_rate", ascending=False)
    final_eval = eval_metrics[eval_metrics["round"] == eval_metrics["round"].max()].sort_values("success_rate", ascending=False)
    (args.outdir / "summary.json").write_text(final.to_json(orient="records", indent=2), encoding="utf-8")
    (args.outdir / "eval_summary.json").write_text(final_eval.to_json(orient="records", indent=2), encoding="utf-8")
    # B5 honesty (audit): persist LLM diagnoser call statistics so a qwen run
    # can state its actual LLM-call rate vs silent rule-based fallback.
    inner_diagnoser = getattr(diagnoser, "base", diagnoser)
    diagnoser_stats = getattr(diagnoser, "stats", None)
    if diagnoser_stats is None:
        diagnoser_stats = getattr(inner_diagnoser, "stats", None)
    if diagnoser_stats is not None:
        (args.outdir / "diagnoser_stats.json").write_text(
            json.dumps({"diagnoser": args.diagnoser,
                        "model": getattr(inner_diagnoser, "_model", None),
                        **diagnoser_stats}, indent=2),
            encoding="utf-8")
        print(f"\nDiagnoser stats ({args.diagnoser}): {diagnoser_stats}")
    print(final[["method", "success_rate", "failure_recurrence_rate", "avg_token_cost", "learned_negative_edges", "learned_executor_edges", "third_skill_attenuations"]].to_string(index=False))
    print("\nEvaluation on held-out tasks")
    print(final_eval[["method", "success_rate", "failure_recurrence_rate", "avg_token_cost", "learned_negative_edges", "learned_executor_edges"]].to_string(index=False))


def evaluate(method: str, round_idx: int, tasks: list, retriever, graph: SkillGraph, executors: list, simulator: Simulator) -> list:
    traces = []
    for task in tasks:
        selected, assignments = retriever.retrieve(task, graph, executors)
        traces.append(simulator.execute(method, round_idx, task, selected, assignments))
    return traces


def summarize(method: str, round_idx: int, traces: list, graph: SkillGraph) -> dict:
    total = len(traces)
    failures = [t for t in traces if not t.success]
    repeated = sum(1 for t in failures if t.failure_type in {"skill_conflict", "redundant_substitute", "executor_mismatch"})
    neg_edges = sum(1 for _, _, data in graph.graph.edges(data=True) if data.get("type") in {"conflicts_with", "substitutes"})
    exec_edges = sum(1 for value in graph.executor_affinity.values() if abs(value) > 0)
    pending_negative_pairs = sum(
        1
        for edge_type, source, target in graph.negative_pair_evidence
        if not graph.has_edge(source, target, edge_type)
    )
    active_context_relations = sum(
        1
        for evidence in graph.contextual_negative_evidence.values()
        if evidence >= graph.negative_evidence_threshold
    )
    pending_context_relations = sum(
        1
        for evidence in graph.contextual_negative_evidence.values()
        if evidence < graph.negative_evidence_threshold
    )
    return {
        "method": method,
        "round": round_idx,
        "success_rate": sum(1 for t in traces if t.success) / total,
        "avg_reward": sum(t.reward for t in traces) / total,
        "avg_token_cost": sum(t.token_cost for t in traces) / total,
        "failure_recurrence_rate": repeated / total,
        "missing_prereq_rate": sum(1 for t in failures if t.failure_type in {"missing_prerequisite", "missing_required"}) / total,
        "missing_required_rate": sum(1 for t in failures if t.failure_type == "missing_required") / total,
        "missing_prerequisite_rate": sum(1 for t in failures if t.failure_type == "missing_prerequisite") / total,
        "conflict_rate": sum(1 for t in failures if t.failure_type == "skill_conflict") / total,
        "substitute_rate": sum(1 for t in failures if t.failure_type == "redundant_substitute") / total,
        "executor_mismatch_rate": sum(1 for t in failures if t.failure_type == "executor_mismatch") / total,
        "learned_negative_edges": neg_edges,
        "pending_negative_pairs": pending_negative_pairs,
        "learned_context_relations": active_context_relations,
        "pending_context_relations": pending_context_relations,
        "learned_executor_edges": exec_edges,
        # Cumulative count of third-skill-control attenuation events (review
        # Q5).  Expected ~0 under the oracle diagnoser; grows under noise.
        "third_skill_attenuations": getattr(graph, "third_skill_attenuations", 0),
    }


def summarize_domains(method: str, round_idx: int, split: str, tasks: list, traces: list) -> list[dict]:
    """A4 (audit §2): per-domain success counts for one (method, round, split).

    ``tasks`` and ``traces`` are parallel lists (one trace per task, in
    order); we zip them so no reliance on trace field contents is needed.
    Pure logging — no behavioral change.
    """
    counts: dict[str, list[int]] = {}
    for task, trace in zip(tasks, traces):
        bucket = counts.setdefault(task.domain, [0, 0])
        bucket[0] += 1
        bucket[1] += int(trace.success)
    return [
        {
            "method": method,
            "round": round_idx,
            "split": split,
            "domain": domain,
            "n_tasks": n_tasks,
            "n_success": n_success,
        }
        for domain, (n_tasks, n_success) in sorted(counts.items())
    ]


def filter_diagnoses(method: str, diagnoses: list) -> list:
    if method == "fcsg_no_conflict":
        return [d for d in diagnoses if d.failure_type != "skill_conflict"]
    if method == "fcsg_no_substitute":
        return [d for d in diagnoses if d.failure_type != "redundant_substitute"]
    if method == "fcsg_no_executor":
        return [d for d in diagnoses if d.failure_type != "executor_mismatch"]
    if method == "skilldag":
        # SkillDAG baseline: only learns prerequisite structure (requires edges)
        # from missing_prerequisite diagnoses.  Does NOT learn conflict/substitute
        # edges or executor affinity — that is FCSG's unique contribution.
        return [d for d in diagnoses if d.failure_type == "missing_prerequisite"]
    # "skillsmith" receives all diagnoses (learns pairwise interaction penalties
    # from all failure types).  "kintsugi" is not in ADAPTIVE_METHODS so its
    # diagnoses never reach this function (no learning — static contracts only).
    return diagnoses


class NoisyDiagnoser:
    def __init__(self, base, noise_rate: float, seed: int):
        self.base = base
        self.noise_rate = noise_rate
        self.seed = seed
        # One deterministic stream per method prevents diagnosis corruption
        # from depending on method order.  String seeding is stable across
        # processes in ``random.Random`` and does not use Python's salted
        # ``hash``.
        self._method_rngs: dict[str, random.Random] = {}

    def _rng(self, trace) -> random.Random:
        method = str(getattr(trace, "method", "unknown"))
        if method not in self._method_rngs:
            self._method_rngs[method] = random.Random(
                f"evoskillgraph:diagnosis-noise:{self.seed}:{method}"
            )
        return self._method_rngs[method]

    def diagnose(self, trace) -> list[Diagnosis]:
        diagnoses = self.base.diagnose(trace)
        if not diagnoses:
            return diagnoses
        rng = self._rng(trace)
        out = []
        for diagnosis in diagnoses:
            if rng.random() >= self.noise_rate:
                out.append(diagnosis)
                continue
            out.append(self._corrupt(diagnosis, trace, rng))
        return out

    def _corrupt(
        self, diagnosis: Diagnosis, trace, rng: random.Random
    ) -> Diagnosis:
        failure_types = ["missing_required", "missing_prerequisite", "skill_conflict", "redundant_substitute", "executor_mismatch"]
        corrupted_type = rng.choice([ft for ft in failure_types if ft != diagnosis.failure_type])
        selected = trace.selected_skills or [diagnosis.source_skill, diagnosis.target_skill]
        selected = [sid for sid in selected if sid]
        source = rng.choice(selected) if selected else diagnosis.source_skill
        target = rng.choice(selected) if selected else diagnosis.target_skill
        executor = rng.choice(list(trace.assignments.values())) if trace.assignments else diagnosis.executor_id
        return replace(diagnosis, failure_type=corrupted_type, source_skill=source, target_skill=target, executor_id=executor, reason="noisy corrupted diagnosis")


class AttributionNoisyDiagnoser:
    """Task-keyed culprit corruption for relational diagnoses only.

    The uniform draw excludes method and noise rate, so methods share the
    corruption schedule and lower noise levels are nested within higher ones.
    Relation type, protected target, direction, and executor are preserved.
    """

    ELIGIBLE_TYPES = {"skill_conflict", "redundant_substitute"}

    def __init__(self, base, noise_rate: float, seed: int):
        if not 0.0 <= noise_rate <= 1.0:
            raise ValueError("noise_rate must be in [0, 1]")
        self.base = base
        self.noise_rate = noise_rate
        self.seed = seed
        self.stats = {
            "eligible_diagnoses": 0,
            "intended_corruptions": 0,
            "realized_corruptions": 0,
            "skipped_no_alternative": 0,
        }

    def diagnose(self, trace) -> list[Diagnosis]:
        diagnoses = self.base.diagnose(trace)
        out: list[Diagnosis] = []
        for diagnosis_index, diagnosis in enumerate(diagnoses):
            if diagnosis.failure_type not in self.ELIGIBLE_TYPES:
                out.append(diagnosis)
                continue
            self.stats["eligible_diagnoses"] += 1
            rng = random.Random(
                "evoskillgraph:phase10-attribution:"
                f"{self.seed}:{trace.round_idx}:{trace.task_id}:"
                f"{diagnosis_index}"
            )
            if rng.random() >= self.noise_rate:
                out.append(diagnosis)
                continue
            self.stats["intended_corruptions"] += 1
            alternatives = sorted(
                {
                    skill_id
                    for skill_id in trace.selected_skills
                    if skill_id
                    and skill_id != diagnosis.source_skill
                    and skill_id != diagnosis.target_skill
                }
            )
            if not alternatives:
                self.stats["skipped_no_alternative"] += 1
                out.append(diagnosis)
                continue
            corrupted_source = alternatives[
                rng.randrange(len(alternatives))
            ]
            self.stats["realized_corruptions"] += 1
            out.append(
                replace(
                    diagnosis,
                    source_skill=corrupted_source,
                    reason="task-keyed corrupted culprit attribution",
                )
            )
        return out


if __name__ == "__main__":
    main()
