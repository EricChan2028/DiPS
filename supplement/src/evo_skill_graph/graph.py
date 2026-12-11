from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx

from .types import Diagnosis, Skill


POSITIVE_EDGES = {"requires", "follows"}
NEGATIVE_EDGES = {"conflicts_with", "substitutes"}

# Severity weights for different failure types (used in conflict edge weighting)
_FAILURE_SEVERITY: dict[str, float] = {
    "skill_conflict": 1.0,
    "redundant_substitute": 0.8,
    "executor_mismatch": 0.5,
    "missing_required": 0.6,
    "missing_prerequisite": 0.4,
}

# ── Third-skill control constants (review Q5) ──────────────────────────────
# Before adding/strengthening a negative edge for pair (i, j), a buffer of
# recent failure traces is consulted; if a third skill k plausibly explains
# the (i, j) co-failures, the edge update is attenuated (never blocked).
_THIRD_SKILL_BUFFER_SIZE = 300   # recent failure traces kept as evidence
_THIRD_SKILL_MIN_CO = 3          # min traces containing both i and j before control can fire
_THIRD_SKILL_RATIO = 0.7         # k must appear in >= this fraction of (i,j) co-failure traces
_THIRD_SKILL_ATTENUATION = 0.5   # edge-weight multiplier when the control fires

_CONTEXT_BOILERPLATE = {
    "a",
    "an",
    "and",
    "core",
    "environment",
    "in",
    "procedure",
    "requiring",
    "reusable",
    "task",
    "the",
    "to",
    "with",
}


def observable_task_context(domain: str, query: str) -> tuple[str, ...]:
    """Deterministic task context built only from public retrieval inputs.

    The representation deliberately accepts strings rather than a ``Task``
    object, so required skills, forbidden pairs, task IDs, and evaluator-only
    metadata cannot be reached accidentally.
    """
    raw_tokens = re.findall(r"[a-z0-9_]+", query.lower())
    tokens = {
        token
        for token in raw_tokens
        if token not in _CONTEXT_BOILERPLATE
    }
    has_operation = any(
        token.startswith("op")
        and (
            token[2:].isdigit()
            or (
                "_" in token[2:]
                and token[2:].rsplit("_", 1)[-1].isdigit()
            )
        )
        for token in tokens
    )
    tokens.add(f"domain_{domain.lower()}")
    tokens.add("explicit_ops" if has_operation else "implicit_ops")
    return tuple(sorted(tokens))


def observable_task_context_hybrid(
    domain: str, query: str
) -> tuple[str, ...]:
    """Public-input context with unigrams and adjacent filtered bigrams.

    The two-string interface is intentional: as with
    :func:`observable_task_context`, evaluator-only task metadata cannot be
    reached by this representation.
    """
    raw_tokens = re.findall(r"[a-z0-9_]+", query.lower())
    filtered = [
        token
        for token in raw_tokens
        if token not in _CONTEXT_BOILERPLATE
    ]
    tokens = set(filtered)
    tokens.update(
        f"bigram_{left}__{right}"
        for left, right in zip(filtered, filtered[1:])
    )
    has_operation = any(
        token.startswith("op")
        and (
            token[2:].isdigit()
            or (
                "_" in token[2:]
                and token[2:].rsplit("_", 1)[-1].isdigit()
            )
        )
        for token in filtered
    )
    tokens.add(f"domain_{domain.lower()}")
    tokens.add("explicit_ops" if has_operation else "implicit_ops")
    return tuple(sorted(tokens))


def _skill_op_tokens(skill: Skill) -> tuple[str, ...]:
    """Op tokens among a skill's keywords.

    Mirrors :func:`retrievers.op_tokens` (both the old ``op3`` and the new
    ``opweb_3`` formats) without importing ``retrievers`` — that would be a
    circular import, since ``retrievers`` imports this module.
    """
    out: list[str] = []
    for token in skill.keywords:
        if not token.startswith("op"):
            continue
        rest = token[2:]
        if rest.isdigit():
            out.append(token)
        elif "_" in rest:
            parts = rest.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                out.append(token)
    return tuple(out)


@dataclass
class SkillGraph:
    skills: dict[str, Skill]
    graph: nx.MultiDiGraph = field(default_factory=nx.MultiDiGraph)
    executor_affinity: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    op_skill_affinity: dict[tuple[str, str, str], float] = field(default_factory=lambda: defaultdict(float))
    skill_utility: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    edge_history: list[dict] = field(default_factory=list)

    # ── Enhanced FCSG fields ──────────────────────────────────────────────
    # Temporal decay: controls how quickly old evidence fades
    temporal_decay_factor: float = field(default=0.99)

    # Confidence-weighted updates: per-skill observation count
    skill_sample_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Failure pattern memory: aggregate counters for failure-type analytics
    failure_patterns: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # Per-skill failure counts: skill_id -> {failure_type -> count}
    skill_failure_counts: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    # Co-failure pairs: (skill_a, skill_b) sorted tuple -> count
    skill_pair_failures: dict[tuple[str, str], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    # Phase-5 calibrated update mode. Legacy graphs preserve the historical
    # immediate bidirectional updates; calibrated FCSG variants opt into
    # repeated-evidence, culprit->protected directed edges.
    negative_update_mode: str = field(default="legacy")
    negative_evidence_threshold: int = field(default=1)
    source_target_attribution: bool = field(default=False)
    negative_pair_evidence: dict[tuple[str, str, str], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    context_similarity_threshold: float = field(default=0.5)
    contextual_negative_evidence: dict[
        tuple[str, str, str, tuple[str, ...]], float
    ] = field(default_factory=lambda: defaultdict(float))
    # Phase-10 review-remediation controls. Defaults reproduce H3--H5:
    # max similarity-weighted negative evidence, threshold activation, and
    # no success-side contextual counterevidence.
    context_pooling_mode: str = field(default="max")
    context_top_k: int = field(default=1)
    context_activation_mode: str = field(default="threshold")
    context_prior_strength: float = field(default=0.5)
    context_min_negative_evidence: float = field(default=2.0)
    false_allow_cost: float = field(default=1.0)
    false_block_cost: float = field(default=2.0)
    contextual_positive_evidence: dict[
        tuple[str, str, str, tuple[str, ...]], float
    ] = field(default_factory=lambda: defaultdict(float))
    # Semantics-free lookup indexes. Values remain authoritative in the two
    # evidence dictionaries above; indexes only map a relation to its stored
    # contexts. The size sentinels trigger a rebuild after direct fixture
    # mutation, preserving test/replay compatibility.
    _contextual_negative_index: dict[
        tuple[str, str, str], set[tuple[str, ...]]
    ] = field(default_factory=lambda: defaultdict(set), repr=False)
    _contextual_positive_index: dict[
        tuple[str, str, str], set[tuple[str, ...]]
    ] = field(default_factory=lambda: defaultdict(set), repr=False)
    _contextual_negative_index_size: int = field(default=-1, repr=False)
    _contextual_positive_index_size: int = field(default=-1, repr=False)

    # Global update tick — incremented on every update_from_* call
    _update_tick: int = field(default=0)

    # Configurable EMA learning rate for executor affinity updates
    ema_alpha: float = field(default=0.3)

    # ── Third-skill control (review Q5) ───────────────────────────────
    # When False, negative-edge updates are never attenuated (ablation
    # variant "fcsg_no_third" sets this to False via the experiment runner).
    third_skill_control: bool = field(default=True)
    # Evidence buffer of recent failure traces, one record per
    # update_from_diagnosis call:
    #   (failure_type, involved_skill_ids frozenset, diagnosis-pair frozenset | None)
    failure_trace_buffer: deque = field(
        default_factory=lambda: deque(maxlen=_THIRD_SKILL_BUFFER_SIZE)
    )
    # Number of attenuation events (logged per round for later analysis)
    third_skill_attenuations: int = field(default=0)

    # ── Executor structural affinity (review Q6) ──────────────────────
    # EMA success rate per (executor_id, op_token), learned ONLY from
    # actually executed assignments: success -> observation 1.0,
    # executor_mismatch -> observation 0.0.  Backs the struct_match
    # feature in FCSG executor assignment.
    executor_op_success: dict[tuple[str, str], float] = field(
        default_factory=lambda: defaultdict(float)
    )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_skills(
        cls, skills: Iterable[Skill], include_ground_truth_positive: bool = True
    ) -> "SkillGraph":
        skill_map = {s.skill_id: s for s in skills}
        sg = cls(skills=skill_map)
        for skill in skill_map.values():
            sg.graph.add_node(skill.skill_id, domain=skill.domain)
            if include_ground_truth_positive:
                for prereq in skill.prerequisites:
                    if prereq in skill_map:
                        sg.add_edge(prereq, skill.skill_id, "requires", 1.0, "cold_start_prereq")
        return sg

    def clone(self) -> "SkillGraph":
        copied = SkillGraph(self.skills.copy())
        copied.graph = self.graph.copy()
        copied.executor_affinity = defaultdict(float, self.executor_affinity.copy())
        copied.op_skill_affinity = defaultdict(float, self.op_skill_affinity.copy())
        copied.skill_utility = defaultdict(float, self.skill_utility.copy())
        copied.edge_history = list(self.edge_history)
        # Enhanced fields
        copied.temporal_decay_factor = self.temporal_decay_factor
        copied.skill_sample_count = defaultdict(int, self.skill_sample_count.copy())
        copied.failure_patterns = defaultdict(int, self.failure_patterns.copy())
        copied.skill_failure_counts = defaultdict(
            lambda: defaultdict(int),
            {k: dict(v) for k, v in self.skill_failure_counts.items()},
        )
        copied.skill_pair_failures = defaultdict(int, self.skill_pair_failures.copy())
        copied.negative_update_mode = self.negative_update_mode
        copied.negative_evidence_threshold = self.negative_evidence_threshold
        copied.source_target_attribution = self.source_target_attribution
        copied.negative_pair_evidence = defaultdict(
            int, self.negative_pair_evidence.copy()
        )
        copied.context_similarity_threshold = (
            self.context_similarity_threshold
        )
        copied.contextual_negative_evidence = defaultdict(
            float, self.contextual_negative_evidence.copy()
        )
        copied.context_pooling_mode = self.context_pooling_mode
        copied.context_top_k = self.context_top_k
        copied.context_activation_mode = self.context_activation_mode
        copied.context_prior_strength = self.context_prior_strength
        copied.context_min_negative_evidence = (
            self.context_min_negative_evidence
        )
        copied.false_allow_cost = self.false_allow_cost
        copied.false_block_cost = self.false_block_cost
        copied.contextual_positive_evidence = defaultdict(
            float, self.contextual_positive_evidence.copy()
        )
        # Rebuild lookup indexes lazily from the authoritative copied stores.
        copied._contextual_negative_index = defaultdict(set)
        copied._contextual_positive_index = defaultdict(set)
        copied._contextual_negative_index_size = -1
        copied._contextual_positive_index_size = -1
        copied._update_tick = self._update_tick
        copied.ema_alpha = self.ema_alpha
        # Third-skill control state
        copied.third_skill_control = self.third_skill_control
        copied.failure_trace_buffer = deque(
            self.failure_trace_buffer, maxlen=self.failure_trace_buffer.maxlen
        )
        copied.third_skill_attenuations = self.third_skill_attenuations
        # Executor structural affinity state
        copied.executor_op_success = defaultdict(float, self.executor_op_success.copy())
        return copied

    # ------------------------------------------------------------------
    # Temporal Decay Engine
    # ------------------------------------------------------------------

    def _decay(self, skill_ids: set[str]) -> None:
        """Apply temporal decay to utility / affinity for *skill_ids* and their
        immediate graph neighbors.  This ensures that old evidence gradually
        fades, preventing early noise from permanently distorting retrieval.
        """
        if not skill_ids:
            return
        # Expand to 1-hop neighbors so the local graph context also decays
        affected: set[str] = set(skill_ids)
        for sid in skill_ids:
            if self.graph.has_node(sid):
                affected.update(self.graph.successors(sid))
                affected.update(self.graph.predecessors(sid))

        decay = self.temporal_decay_factor
        for sid in affected:
            if sid in self.skill_utility:
                self.skill_utility[sid] *= decay
            # Executor affinity pairs involving this skill
            for key in list(self.executor_affinity):
                if key[0] == sid:
                    self.executor_affinity[key] *= decay
            # Op-skill affinity triples involving this skill
            for key in list(self.op_skill_affinity):
                if key[2] == sid:
                    self.op_skill_affinity[key] *= decay

    # ------------------------------------------------------------------
    # Confidence-Weighted Bayesian Update
    # ------------------------------------------------------------------

    def _confidence_update(self, skill_id: str, reward: float) -> None:
        """Bayesian-style utility update.

        ``prior_weight`` starts high when sample_count is low (strong shrinkage
        toward zero) and decreases as more evidence accumulates, allowing the
        data to dominate.

        Formula:
            new_utility = (prior_weight * prior + reward) / (prior_weight + 1)

        This is deterministic: same (skill_id, reward, sample_count) always
        yields the same result.
        """
        count = self.skill_sample_count[skill_id]
        prior = self.skill_utility[skill_id]
        prior_weight = max(1.0, 10.0 / math.sqrt(max(1, count)))
        self.skill_utility[skill_id] = (prior_weight * prior + reward) / (prior_weight + 1.0)

    # ------------------------------------------------------------------
    # Exponential Moving Average (EMA) Helper
    # ------------------------------------------------------------------

    def _ema_update(
        self, store: dict, key: tuple, new_value: float, alpha: float = 0.3
    ) -> None:
        """Exponential moving average update for affinity tracking.

        ``alpha`` controls the learning rate: higher values weight the new
        observation more heavily.  This replaces the unbounded additive scheme
        with a bounded, exponentially-weighted running average.
        """
        current = store[key]
        store[key] = (1.0 - alpha) * current + alpha * new_value

    # ------------------------------------------------------------------
    # Third-Skill Control (review Q5)
    # ------------------------------------------------------------------

    def _record_failure_trace(
        self, diagnosis: Diagnosis, selected: list[str] | None
    ) -> None:
        """Append one evidence record for every diagnosis update.

        ``involved_skill_ids`` = the skills selected in the failing execution
        plus the diagnosed pair (the diagnosed target may be a *missing*
        skill that was never selected but is still involved in the failure).
        """
        involved: set[str] = set(selected or ())
        if diagnosis.source_skill:
            involved.add(diagnosis.source_skill)
        if diagnosis.target_skill:
            involved.add(diagnosis.target_skill)
        pair: frozenset[str] | None = None
        if diagnosis.source_skill and diagnosis.target_skill:
            pair = frozenset((diagnosis.source_skill, diagnosis.target_skill))
        self.failure_trace_buffer.append(
            (diagnosis.failure_type, frozenset(involved), pair)
        )

    def _third_skill_factor(self, skill_i: str, skill_j: str) -> float:
        """Attenuation factor for a negative-edge update on pair (i, j).

        The control fires when some third skill k (k != i, k != j):
          (a) appears in >= ``_THIRD_SKILL_RATIO`` of the buffered failure
              traces in which BOTH i and j appear (min ``_THIRD_SKILL_MIN_CO``
              such traces), AND
          (b) k's marginal failure-involvement rate (fraction of all buffered
              failure traces containing k) exceeds both i's and j's.
        If so the edge update weight is multiplied by
        ``_THIRD_SKILL_ATTENUATION`` (attenuated, never blocked) and the
        event is counted in ``third_skill_attenuations``.

        Design note (honest expectation, do not force): with a perfect oracle
        diagnoser the diagnosed pairs are the true causes, so this control
        should be nearly inert; its value is expected under *noisy*
        diagnosers, where spurious (i, j) pairs are reported while the true
        culprit k keeps co-occurring in the involved-skill sets.  The check
        is purely evidence-driven — no ground-truth metadata is read.
        """
        if not self.third_skill_control:
            return 1.0
        buffer = self.failure_trace_buffer
        total = len(buffer)
        if total == 0:
            return 1.0
        co_traces = [t for t in buffer if skill_i in t[1] and skill_j in t[1]]
        n_co = len(co_traces)
        if n_co < _THIRD_SKILL_MIN_CO:
            return 1.0
        third_counts: dict[str, int] = defaultdict(int)
        for _ftype, involved, _pair in co_traces:
            for k in involved:
                if k != skill_i and k != skill_j:
                    third_counts[k] += 1
        if not third_counts:
            return 1.0
        marginal_i = sum(1 for t in buffer if skill_i in t[1]) / total
        marginal_j = sum(1 for t in buffer if skill_j in t[1]) / total
        # Sorted iteration for determinism (same buffer -> same result)
        for k in sorted(third_counts):
            if third_counts[k] / n_co < _THIRD_SKILL_RATIO:
                continue
            marginal_k = sum(1 for t in buffer if k in t[1]) / total
            if marginal_k > marginal_i and marginal_k > marginal_j:
                self.third_skill_attenuations += 1
                return _THIRD_SKILL_ATTENUATION
        return 1.0

    # ------------------------------------------------------------------
    # Executor Structural Affinity (review Q6)
    # ------------------------------------------------------------------

    def executor_struct_match(self, skill_id: str, executor_id: str) -> float:
        """Learned success EMA of *executor_id* on *skill_id*'s op token(s).

        Returns 0.0 when the skill has no op tokens or the executor has no
        executed history on them (unseen -> no prior).  Averaged across the
        skill's op tokens when there are several.
        """
        skill = self.skills.get(skill_id)
        if skill is None:
            return 0.0
        ops = _skill_op_tokens(skill)
        if not ops:
            return 0.0
        return sum(
            self.executor_op_success.get((executor_id, op), 0.0) for op in ops
        ) / len(ops)

    # ------------------------------------------------------------------
    # Edge Primitives
    # ------------------------------------------------------------------

    def add_edge(self, src: str, dst: str, edge_type: str, weight: float, reason: str) -> None:
        if src == dst or src not in self.skills or dst not in self.skills:
            return
        if edge_type in POSITIVE_EDGES and self.has_edge(src, dst, "conflicts_with"):
            return
        if edge_type == "conflicts_with" and self.has_positive_edge(src, dst):
            self.remove_edges_between(src, dst, POSITIVE_EDGES)
        old_weight = self.get_edge_weight(src, dst, edge_type)
        new_weight = min(5.0, old_weight + weight)
        self.remove_edges_between(src, dst, {edge_type})
        self.graph.add_edge(src, dst, key=edge_type, type=edge_type, weight=new_weight)
        self.edge_history.append(
            {"src": src, "dst": dst, "type": edge_type, "weight": new_weight, "reason": reason}
        )

    def remove_edges_between(self, src: str, dst: str, edge_types: set[str]) -> None:
        if not self.graph.has_edge(src, dst):
            return
        for key, data in list(self.graph[src][dst].items()):
            if data.get("type") in edge_types:
                self.graph.remove_edge(src, dst, key=key)

    def has_edge(self, src: str, dst: str, edge_type: str) -> bool:
        return self.get_edge_weight(src, dst, edge_type) > 0

    def has_positive_edge(self, src: str, dst: str) -> bool:
        return any(
            self.has_edge(src, dst, et) or self.has_edge(dst, src, et) for et in POSITIVE_EDGES
        )

    def get_edge_weight(self, src: str, dst: str, edge_type: str) -> float:
        if not self.graph.has_edge(src, dst):
            return 0.0
        return sum(
            data.get("weight", 0.0)
            for data in self.graph[src][dst].values()
            if data.get("type") == edge_type
        )

    def predecessors_by_type(self, node: str, edge_type: str) -> list[str]:
        out = []
        for pred in self.graph.predecessors(node):
            if self.has_edge(pred, node, edge_type):
                out.append(pred)
        return out

    def neighbors_by_type(self, node: str, edge_type: str) -> list[str]:
        out = []
        for succ in self.graph.successors(node):
            if self.has_edge(node, succ, edge_type):
                out.append(succ)
        for pred in self.graph.predecessors(node):
            if self.has_edge(pred, node, edge_type):
                out.append(pred)
        return list(dict.fromkeys(out))

    def _update_calibrated_negative_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        reason: str,
    ) -> None:
        """Activate one directed culprit-to-protected relation when earned."""
        evidence_key = (edge_type, source, target)
        self.negative_pair_evidence[evidence_key] += 1
        evidence_count = self.negative_pair_evidence[evidence_key]
        attribution_factor = self._third_skill_factor(source, target)
        if (
            evidence_count * attribution_factor
            < self.negative_evidence_threshold
        ):
            return
        # Repeated noisy labels cannot overwrite declared or
        # success-supported positive structure.
        if self.has_positive_edge(source, target):
            return
        # Calibrated edges are confidence gates, not unbounded counters.
        if not self.has_edge(source, target, edge_type):
            self.add_edge(
                source,
                target,
                edge_type,
                1.0,
                f"{reason}; evidence={evidence_count}",
            )

    def _update_contextual_negative_evidence(
        self,
        source: str,
        target: str,
        edge_type: str,
        context: tuple[str, ...] | None,
        reason: str,
    ) -> None:
        """Store culprit-to-protected evidence at its observable context."""
        if not context:
            return
        # A declared/learned prerequisite is structural. A ``follows`` edge
        # is only an empirical co-success in one task and must not globally
        # veto context-specific negative evidence.
        if (
            self.has_edge(source, target, "requires")
            or self.has_edge(target, source, "requires")
        ):
            return
        key = (edge_type, source, target, tuple(context))
        self._ensure_context_index(positive=False)
        increment = self._third_skill_factor(source, target)
        self.contextual_negative_evidence[key] += increment
        self._contextual_negative_index[
            (edge_type, source, target)
        ].add(tuple(context))
        self._contextual_negative_index_size = len(
            self.contextual_negative_evidence
        )
        self.edge_history.append(
            {
                "src": source,
                "dst": target,
                "type": f"contextual_{edge_type}",
                "weight": self.contextual_negative_evidence[key],
                "reason": reason,
                "context": list(context),
            }
        )

    @staticmethod
    def _context_similarity(
        left: tuple[str, ...], right: tuple[str, ...]
    ) -> float:
        left_set = set(left)
        right_set = set(right)
        union = left_set | right_set
        if not union:
            return 1.0
        return len(left_set & right_set) / len(union)

    def _ensure_context_index(self, *, positive: bool) -> None:
        if positive:
            store = self.contextual_positive_evidence
            if self._contextual_positive_index_size == len(store):
                return
            index: defaultdict[
                tuple[str, str, str], set[tuple[str, ...]]
            ] = defaultdict(set)
            for edge_type, source, target, context in store:
                index[(edge_type, source, target)].add(context)
            self._contextual_positive_index = index
            self._contextual_positive_index_size = len(store)
            return
        store = self.contextual_negative_evidence
        if self._contextual_negative_index_size == len(store):
            return
        index = defaultdict(set)
        for edge_type, source, target, context in store:
            index[(edge_type, source, target)].add(context)
        self._contextual_negative_index = index
        self._contextual_negative_index_size = len(store)

    def _relation_contexts(
        self,
        source: str,
        target: str,
        edge_type: str,
        *,
        positive: bool,
    ) -> tuple[tuple[str, ...], ...]:
        self._ensure_context_index(positive=positive)
        index = (
            self._contextual_positive_index
            if positive
            else self._contextual_negative_index
        )
        return tuple(sorted(index.get((edge_type, source, target), set())))

    def contextual_relation_weight(
        self,
        source: str,
        target: str,
        edge_type: str,
        context: tuple[str, ...],
    ) -> float:
        """Pool negative evidence under the graph's frozen read policy."""
        self._validate_context_policy()
        relation_contexts = self._relation_contexts(
            source, target, edge_type, positive=False
        )
        if self.context_pooling_mode == "max":
            # Same ordered computation as Phase 6/7, indexed by relation.
            best = 0.0
            for stored_context in relation_contexts:
                evidence = self.contextual_negative_evidence[
                    (edge_type, source, target, stored_context)
                ]
                similarity = self._context_similarity(
                    context, stored_context
                )
                if similarity < self.context_similarity_threshold:
                    continue
                best = max(best, evidence * similarity)
            return best

        if self.context_pooling_mode == "global_sum":
            return sum(
                self.contextual_negative_evidence[
                    (edge_type, source, target, stored_context)
                ]
                for stored_context in relation_contexts
            )

        contributions: list[tuple[float, tuple[str, ...], float]] = []
        for stored_context in relation_contexts:
            evidence = self.contextual_negative_evidence[
                (edge_type, source, target, stored_context)
            ]
            similarity = self._context_similarity(
                context, stored_context
            )
            if similarity < self.context_similarity_threshold:
                continue
            contributions.append(
                (similarity, stored_context, similarity * evidence)
            )
        contributions.sort(key=lambda row: (-row[0], row[1]))
        return sum(
            contribution
            for _similarity, _stored_context, contribution
            in contributions[: self.context_top_k]
        )

    def _validate_context_policy(self) -> None:
        if self.context_pooling_mode not in {
            "max",
            "topk_sum",
            "global_sum",
        }:
            raise ValueError(
                f"unknown context pooling mode: {self.context_pooling_mode}"
            )
        if self.context_top_k < 1:
            raise ValueError("context_top_k must be at least one")
        if self.context_activation_mode not in {"threshold", "bayes"}:
            raise ValueError(
                "context_activation_mode must be 'threshold' or 'bayes'"
            )
        if self.context_prior_strength < 0:
            raise ValueError("context_prior_strength must be nonnegative")
        if self.context_min_negative_evidence < 0:
            raise ValueError(
                "context_min_negative_evidence must be nonnegative"
            )
        if self.false_allow_cost <= 0 or self.false_block_cost <= 0:
            raise ValueError("relation decision costs must be positive")

    def contextual_relation_belief(
        self,
        source: str,
        target: str,
        edge_type: str,
        context: tuple[str, ...],
    ) -> dict[str, float | bool]:
        """Auditable cost-sensitive empirical-Bayes relation belief."""
        self._validate_context_policy()
        negative_contexts = self._relation_contexts(
            source, target, edge_type, positive=False
        )
        positive_contexts = self._relation_contexts(
            source, target, edge_type, positive=True
        )
        negative_by_context = {
            stored_context: self.contextual_negative_evidence[
                (edge_type, source, target, stored_context)
            ]
            for stored_context in negative_contexts
        }
        positive_by_context = {
            stored_context: self.contextual_positive_evidence[
                (edge_type, source, target, stored_context)
            ]
            for stored_context in positive_contexts
        }

        local_rows: list[
            tuple[float, tuple[str, ...], float, float]
        ] = []
        for stored_context in sorted(
            set(negative_by_context) | set(positive_by_context)
        ):
            similarity = self._context_similarity(
                context, stored_context
            )
            if similarity < self.context_similarity_threshold:
                continue
            local_rows.append(
                (
                    similarity,
                    stored_context,
                    similarity
                    * negative_by_context.get(stored_context, 0.0),
                    similarity
                    * positive_by_context.get(stored_context, 0.0),
                )
            )
        local_rows.sort(key=lambda row: (-row[0], row[1]))
        local_rows = local_rows[: self.context_top_k]
        local_negative = sum(row[2] for row in local_rows)
        local_positive = sum(row[3] for row in local_rows)
        global_negative = sum(negative_by_context.values())
        global_positive = sum(positive_by_context.values())

        global_rate = (1.0 + global_negative) / (
            2.0 + global_negative + global_positive
        )
        alpha_prior = 1.0 + (
            self.context_prior_strength * global_rate
        )
        beta_prior = 1.0 + (
            self.context_prior_strength * (1.0 - global_rate)
        )
        alpha_post = alpha_prior + local_negative
        beta_post = beta_prior + local_positive
        posterior_mean = alpha_post / (alpha_post + beta_post)
        posterior_variance = (
            alpha_post
            * beta_post
            / (
                (alpha_post + beta_post) ** 2
                * (alpha_post + beta_post + 1.0)
            )
        )
        decision_threshold = self.false_block_cost / (
            self.false_allow_cost + self.false_block_cost
        )
        active = bool(
            local_negative >= self.context_min_negative_evidence
            and posterior_mean >= decision_threshold
        )
        return {
            "local_negative": local_negative,
            "local_positive": local_positive,
            "global_negative": global_negative,
            "global_positive": global_positive,
            "global_rate": global_rate,
            "alpha": alpha_post,
            "beta": beta_post,
            "posterior_mean": posterior_mean,
            "posterior_variance": posterior_variance,
            "decision_threshold": decision_threshold,
            "active": active,
        }

    def contextual_relation_active(
        self,
        source: str,
        target: str,
        edge_type: str,
        context: tuple[str, ...],
    ) -> bool:
        # Every activation mode requires negative evidence. Candidate
        # assembly queries many unseen pairs, so avoid constructing a belief
        # or similarity pool when the relation has never been observed.
        self._ensure_context_index(positive=False)
        if (
            edge_type,
            source,
            target,
        ) not in self._contextual_negative_index:
            return False
        if self.context_activation_mode == "bayes":
            return bool(
                self.contextual_relation_belief(
                    source, target, edge_type, context
                )["active"]
            )
        return (
            self.contextual_relation_weight(
                source, target, edge_type, context
            )
            >= self.negative_evidence_threshold
        )

    # ------------------------------------------------------------------
    # Primary Update API  (signatures preserved)
    # ------------------------------------------------------------------

    def update_from_success(
        self,
        selected: list[str],
        assignments: dict[str, str],
        reward: float,
        context: tuple[str, ...] | None = None,
    ) -> None:
        # 1) Temporal decay — fade old evidence for the involved skills
        self._decay(set(selected))
        self._update_tick += 1

        for sid in selected:
            # 2) Confidence-weighted utility update
            self.skill_sample_count[sid] += 1
            self._confidence_update(sid, reward)

            # Op-skill affinity (standard additive — bounded by 5.0 in aggregate)
            self._update_op_affinity(sid, reward)

            # 3) Executor affinity via EMA instead of simple addition
            executor_id = assignments.get(sid)
            if executor_id:
                self._ema_update(
                    self.executor_affinity, (sid, executor_id), reward, alpha=self.ema_alpha
                )
                # struct_match evidence (review Q6): per-executor success EMA
                # on this skill's op tokens — learned only from actually
                # executed assignments (observation 1.0 on success).
                for op in _skill_op_tokens(self.skills[sid]):
                    self._ema_update(
                        self.executor_op_success, (executor_id, op), 1.0, alpha=self.ema_alpha
                    )

            # Record executor success in edge history for traceability
            if executor_id:
                self.edge_history.append(
                    {
                        "src": sid,
                        "dst": executor_id,
                        "type": "executor_success",
                        "weight": self.executor_affinity[(sid, executor_id)],
                        "reason": "success_assignment",
                    }
                )

        # Sequential follows edges (temporal transitions)
        for src, dst in zip(selected, selected[1:]):
            self.add_edge(src, dst, "follows", 0.1 * reward, "success_transition")

        # Successful co-composition is relation-specific counterevidence for
        # Phase-10 Bayesian policies. It is deliberately not a positive graph
        # edge and is never written for legacy/max/top-k policies.
        if self.context_activation_mode == "bayes" and context:
            self._ensure_context_index(positive=True)
            unique_selected = list(dict.fromkeys(selected))
            for source in sorted(unique_selected):
                for target in sorted(unique_selected):
                    if source == target:
                        continue
                    if (
                        self.has_edge(source, target, "requires")
                        or self.has_edge(target, source, "requires")
                    ):
                        continue
                    for edge_type in sorted(NEGATIVE_EDGES):
                        key = (
                            edge_type,
                            source,
                            target,
                            tuple(context),
                        )
                        self.contextual_positive_evidence[key] += 1.0
                        self._contextual_positive_index[
                            (edge_type, source, target)
                        ].add(tuple(context))
            self._contextual_positive_index_size = len(
                self.contextual_positive_evidence
            )

    def update_from_diagnosis(
        self,
        diagnosis: Diagnosis,
        selected: list[str] | None = None,
        context: tuple[str, ...] | None = None,
    ) -> None:
        # 1) Temporal decay for involved skills
        involved: set[str] = set()
        if diagnosis.source_skill:
            involved.add(diagnosis.source_skill)
        if (
            diagnosis.target_skill
            and not self.source_target_attribution
        ):
            involved.add(diagnosis.target_skill)
        self._decay(involved)
        self._update_tick += 1

        # Record failure pattern globally
        self.failure_patterns[diagnosis.failure_type] += 1

        # Third-skill control evidence (review Q5): record EVERY diagnosis
        # update in the recent-failure buffer.  ``selected`` (the skills
        # chosen in the failing execution) is optional for backward
        # compatibility — without it, only the diagnosed pair is recorded
        # and the control is effectively inert.
        self._record_failure_trace(diagnosis, selected)

        if (
            diagnosis.failure_type == "missing_prerequisite"
            and diagnosis.source_skill
            and diagnosis.target_skill
        ):
            self.skill_sample_count[diagnosis.source_skill] += 1
            if not self.source_target_attribution:
                self.skill_sample_count[diagnosis.target_skill] += 1
            self._confidence_update(diagnosis.source_skill, 0.5)
            self._update_op_affinity(diagnosis.source_skill, 0.5)
            self.add_edge(
                diagnosis.source_skill,
                diagnosis.target_skill,
                "requires",
                1.0,
                diagnosis.reason,
            )
            if not self.source_target_attribution:
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1

        elif diagnosis.failure_type == "missing_required" and diagnosis.source_skill:
            self.skill_sample_count[diagnosis.source_skill] += 1
            self._confidence_update(diagnosis.source_skill, 2.0)
            self._update_op_affinity(diagnosis.source_skill, 2.0)
            # LEAKAGE FIX (review Q6, docs/audit/code_truth.md): an earlier
            # version EMA-boosted executor_affinity toward this skill's
            # ground-truth ``preferred_executor`` here.  That copied benchmark
            # metadata into the learned state instead of learning from
            # executed outcomes, and has been removed.  Executor affinity is
            # now learned exclusively from actually executed assignments
            # (update_from_success and the executor_mismatch branch below).
            if not self.source_target_attribution:
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1

        elif (
            diagnosis.failure_type == "skill_conflict"
            and diagnosis.source_skill
            and diagnosis.target_skill
        ):
            self.skill_sample_count[diagnosis.source_skill] += 1
            if self.negative_update_mode == "contextual_gated":
                self._confidence_update(diagnosis.source_skill, -1.0)
                self._update_contextual_negative_evidence(
                    diagnosis.source_skill,
                    diagnosis.target_skill,
                    "conflicts_with",
                    context,
                    diagnosis.reason,
                )
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1
            elif self.negative_update_mode == "directed_gated":
                self._confidence_update(diagnosis.source_skill, -1.0)
                self._update_calibrated_negative_edge(
                    diagnosis.source_skill,
                    diagnosis.target_skill,
                    "conflicts_with",
                    diagnosis.reason,
                )
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1
            else:
                self.skill_sample_count[diagnosis.target_skill] += 1
                # Failure severity: conflicts weighted by severity rather
                # than flat 1.0.
                severity = _FAILURE_SEVERITY.get(
                    diagnosis.failure_type, 1.0
                )
                self._confidence_update(diagnosis.source_skill, -3.0)
                self._confidence_update(diagnosis.target_skill, 1.5)
                # Third-skill control: attenuate, never block, a legacy edge
                # update when a third skill better explains co-failures.
                edge_weight = severity * self._third_skill_factor(
                    diagnosis.source_skill, diagnosis.target_skill
                )
                self.add_edge(
                    diagnosis.source_skill,
                    diagnosis.target_skill,
                    "conflicts_with",
                    edge_weight,
                    diagnosis.reason,
                )
                self.add_edge(
                    diagnosis.target_skill,
                    diagnosis.source_skill,
                    "conflicts_with",
                    edge_weight,
                    diagnosis.reason,
                )
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1
                self.skill_failure_counts[
                    diagnosis.target_skill
                ][diagnosis.failure_type] += 1
            pair = tuple(sorted([diagnosis.source_skill, diagnosis.target_skill]))
            self.skill_pair_failures[pair] += 1

        elif (
            diagnosis.failure_type == "redundant_substitute"
            and diagnosis.source_skill
            and diagnosis.target_skill
        ):
            self.skill_sample_count[diagnosis.source_skill] += 1
            if self.negative_update_mode == "contextual_gated":
                self._confidence_update(diagnosis.source_skill, -1.0)
                self._update_contextual_negative_evidence(
                    diagnosis.source_skill,
                    diagnosis.target_skill,
                    "substitutes",
                    context,
                    diagnosis.reason,
                )
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1
            elif self.negative_update_mode == "directed_gated":
                self._confidence_update(diagnosis.source_skill, -1.0)
                self._update_calibrated_negative_edge(
                    diagnosis.source_skill,
                    diagnosis.target_skill,
                    "substitutes",
                    diagnosis.reason,
                )
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1
            else:
                self.skill_sample_count[diagnosis.target_skill] += 1
                # Quality-weighted substitute update: higher-quality target
                # makes the substitute edge stronger.
                target_quality = self.skills[
                    diagnosis.target_skill
                ].quality
                substitute_weight = max(0.3, target_quality)
                substitute_weight *= self._third_skill_factor(
                    diagnosis.source_skill, diagnosis.target_skill
                )
                self._confidence_update(diagnosis.source_skill, -2.0)
                self._confidence_update(diagnosis.target_skill, 1.2)
                self.add_edge(
                    diagnosis.source_skill,
                    diagnosis.target_skill,
                    "substitutes",
                    substitute_weight,
                    diagnosis.reason,
                )
                self.add_edge(
                    diagnosis.target_skill,
                    diagnosis.source_skill,
                    "substitutes",
                    substitute_weight,
                    diagnosis.reason,
                )
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1
            pair = tuple(sorted([diagnosis.source_skill, diagnosis.target_skill]))
            self.skill_pair_failures[pair] += 1

        elif (
            diagnosis.failure_type == "executor_mismatch"
            and diagnosis.source_skill
            and diagnosis.executor_id
        ):
            if not self.source_target_attribution:
                self.skill_sample_count[diagnosis.source_skill] += 1
                self._confidence_update(diagnosis.source_skill, -0.3)
            # Negative EMA: push affinity toward zero (not below, to keep
            # the EMA bounded).  alpha matches the positive EMA rate.
            key = (diagnosis.source_skill, diagnosis.executor_id)
            self.executor_affinity[key] = (1.0 - self.ema_alpha) * self.executor_affinity[key]
            # struct_match evidence (review Q6): the executed assignment
            # failed, so push the (executor, op-token) success EMA toward 0.
            mismatch_skill = self.skills.get(diagnosis.source_skill)
            if mismatch_skill is not None:
                for op in _skill_op_tokens(mismatch_skill):
                    self._ema_update(
                        self.executor_op_success,
                        (diagnosis.executor_id, op),
                        0.0,
                        alpha=self.ema_alpha,
                    )
            if not self.source_target_attribution:
                self.skill_failure_counts[
                    diagnosis.source_skill
                ][diagnosis.failure_type] += 1

    # ------------------------------------------------------------------
    # Penalty Methods (signatures preserved)
    # ------------------------------------------------------------------

    def conflict_penalty(self, selected: list[str]) -> float:
        penalty = 0.0
        for i, src in enumerate(selected):
            for dst in selected[i + 1 :]:
                penalty += self.get_edge_weight(src, dst, "conflicts_with")
                penalty += self.get_edge_weight(dst, src, "conflicts_with")
        return penalty

    def substitute_penalty(self, candidate: str, selected: list[str]) -> float:
        return sum(self.get_edge_weight(candidate, sid, "substitutes") for sid in selected)

    def negative_neighbors(self, candidate: str) -> dict[str, float]:
        """Return negative neighbor weights, including 2-hop indirect conflicts.

        1-hop neighbors contribute full weight; 2-hop neighbors contribute at
        0.5x attenuation.  Direct neighbors are excluded from the 2-hop pass
        to avoid double-counting.
        """
        neighbors: dict[str, float] = {}

        # Collect direct (1-hop) neighbors
        adjacent: set[str] = set(self.graph.successors(candidate)) | set(
            self.graph.predecessors(candidate)
        )
        for other in sorted(adjacent):
            weight = 0.0
            weight += self.get_edge_weight(candidate, other, "conflicts_with")
            weight += self.get_edge_weight(other, candidate, "conflicts_with")
            weight += 0.7 * self.get_edge_weight(candidate, other, "substitutes")
            weight += 0.7 * self.get_edge_weight(other, candidate, "substitutes")
            if weight > 0:
                neighbors[other] = weight

        # 2-hop indirect negative neighbors (weight attenuated by 0.5)
        for mid in sorted(adjacent):
            if not self.graph.has_node(mid):
                continue
            mid_adjacent: set[str] = set(self.graph.successors(mid)) | set(
                self.graph.predecessors(mid)
            )
            for other in sorted(mid_adjacent):
                if other == candidate or other in neighbors:
                    # Skip self, already-counted direct neighbors
                    continue
                hop2_weight = 0.0
                hop2_weight += self.get_edge_weight(mid, other, "conflicts_with")
                hop2_weight += self.get_edge_weight(other, mid, "conflicts_with")
                hop2_weight += 0.7 * self.get_edge_weight(mid, other, "substitutes")
                hop2_weight += 0.7 * self.get_edge_weight(other, mid, "substitutes")
                if hop2_weight > 0:
                    neighbors[other] = neighbors.get(other, 0.0) + 0.5 * hop2_weight

        # Prune zero-weight entries
        return {
            key: neighbors[key]
            for key in sorted(neighbors)
            if neighbors[key] > 0
        }

    # ------------------------------------------------------------------
    # Failure Pattern API  (new methods — no existing signatures changed)
    # ------------------------------------------------------------------

    def failure_risk(self, skill_id: str) -> float:
        """Aggregate failure-risk score for a skill based on its history.

        Uses a log-saturation curve so that a handful of failures already
        produces a meaningful penalty, while very frequent failures grow
        sub-linearly (preventing a single bad skill from dominating all
        retrieval decisions).
        """
        total = sum(self.skill_failure_counts.get(skill_id, {}).values())
        if total == 0:
            return 0.0
        return math.log1p(total) * 0.5

    def co_failure_risk(self, skill_a: str, skill_b: str) -> float:
        """Risk score for a *pair* of skills based on co-failure history.

        If two skills frequently fail together (e.g. they conflict in a
        specific domain context), this returns a higher value than the sum
        of their individual risks.
        """
        pair = tuple(sorted([skill_a, skill_b]))
        count = self.skill_pair_failures.get(pair, 0)
        if count == 0:
            return 0.0
        return math.log1p(count) * 0.8

    # ------------------------------------------------------------------
    # Graph Health Metrics  (new — for paper analysis)
    # ------------------------------------------------------------------

    def graph_health(self) -> dict:
        """Return a snapshot of the graph's overall state.

        Metrics are designed for paper analysis and ablation studies:
        - avg_utility: mean skill utility (higher = more confident)
        - negative_edge_density: fraction of edges that are negative
        - conflict_coverage: fraction of skill-pairs with known conflicts
        - executor_match_rate: fraction of skills with a positive executor match
        - avg_confidence: mean sample count (how much evidence has been gathered)
        - failure_pattern_count: total distinct failure observations
        - edge_count: total number of directed edges in the graph
        - negative_edge_count: number of negative edges
        """
        n_skills = len(self.skills)

        # Average utility
        utilities = [self.skill_utility[sid] for sid in self.skills]
        avg_utility = sum(utilities) / n_skills if n_skills else 0.0

        # Edge counts
        all_edges = list(self.graph.edges(data=True))
        edge_count = len(all_edges)
        neg_count = sum(
            1 for _, _, d in all_edges if d.get("type") in NEGATIVE_EDGES
        )
        neg_density = neg_count / edge_count if edge_count else 0.0

        # Conflict coverage: fraction of all skill-pairs that have any conflict
        possible_pairs = n_skills * (n_skills - 1) // 2 if n_skills > 1 else 1
        conflict_pairs: set[frozenset[str]] = set()
        for u, v, d in all_edges:
            if d.get("type") == "conflicts_with":
                conflict_pairs.add(frozenset([u, v]))
        conflict_coverage = len(conflict_pairs) / possible_pairs

        # Executor match rate
        matched = 0
        for sid in self.skills:
            for key, val in self.executor_affinity.items():
                if key[0] == sid and val > 0:
                    matched += 1
                    break
        executor_match_rate = matched / n_skills if n_skills else 0.0

        # Average confidence (mean sample count)
        counts = [self.skill_sample_count.get(sid, 0) for sid in self.skills]
        avg_confidence = sum(counts) / n_skills if n_skills else 0.0

        # Total failure observations
        failure_total = sum(self.failure_patterns.values())

        return {
            "avg_utility": round(avg_utility, 6),
            "negative_edge_density": round(neg_density, 6),
            "conflict_coverage": round(conflict_coverage, 6),
            "executor_match_rate": round(executor_match_rate, 6),
            "avg_confidence": round(avg_confidence, 4),
            "failure_pattern_count": failure_total,
            "edge_count": edge_count,
            "negative_edge_count": neg_count,
        }

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _update_op_affinity(self, skill_id: str, delta: float) -> None:
        # Uses _skill_op_tokens so BOTH op-token formats count (old ``op3`` and
        # new ``op{domain}_{idx}``).  The previous old-format-only parse meant
        # op_skill_affinity never populated on the synthetic benchmark, leaving
        # the affinity term dead for its readers (FCSG and SkillDAG alike).
        skill = self.skills[skill_id]
        for keyword in _skill_op_tokens(skill):
            self.op_skill_affinity[(skill.domain, keyword, skill_id)] += delta
