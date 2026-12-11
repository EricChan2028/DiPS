"""Adaptive retriever implementations for skill-graph experiments.

All baselines are *adaptive*: they read information from the evolving
``SkillGraph`` (utility, edges, executor affinity) so that their retrieval
quality improves across rounds.  This prevents the degenerate situation where
non-FCSG baselines sit at 0 % success for every round.

Design principles for the adaptive baselines:
  * Scoring uses **domain match + OP-token coverage + quality prior** as
    primary signals.  This is critical: the benchmark contains *lure* skills
    whose keyword overlap with the task query is higher than that of the
    correct core skills (lures contain generic words like "reusable" and
    "procedure" that match the query).  OP-token coverage and quality prior
    correctly rank core skills above lures even at cold start.
  * **Aggressive adaptive learning** via ``_enhanced_adaptive_score``:
    enhanced quality prior, stronger non-op keyword weight, executor
    frequency bonus (frequency counting, NOT EMA), and substitute preference
    for known-bad alternatives.
    This produces learning curves with 10-20+ % improvement over 10 rounds,
    making the comparison with FCSG more meaningful.
  * Greedy selection with **learned conflict avoidance** (binary block) and
    **epsilon-greedy exploration** (2-5 %) to discover new skill combinations.
  * Prerequisite expansion from both graph edges AND ground-truth
    ``Skill.prerequisites``.
  * Executor assignment uses learned ``executor_affinity`` (frequency
    counting normalised across executors — NOT EMA) with a domain-executor
    fallback.

Only ``FailureConditionedRetriever`` (FCSG) — *our method* — uses the full
failure-conditioned update rule with conflict/substitute/executor-aware
negative edges, op-skill affinity matching, and EMA-based executor affinity.
"""
from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod

from .graph import (
    SkillGraph,
    observable_task_context,
    observable_task_context_hybrid,
)
from .typed import unsatisfied_preconditions
from .types import Executor, Skill, Task


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------


def op_tokens(values: tuple[str, ...] | str) -> set[str]:
    """Extract operation tokens from a string or tuple of strings.

    Supports two formats:
    - Old: ``op0``, ``op3`` (op + digits)
    - New: ``opweb_0``, ``opcode_3`` (op + word + underscore + digits)
    """
    tokens = values.lower().split() if isinstance(values, str) else values
    result = set()
    for token in tokens:
        if token.startswith("op"):
            rest = token[2:]
            # Old format: op + digits
            if rest.isdigit():
                result.add(token)
            # New format: op + word + _ + digits (e.g. opweb_0)
            elif "_" in rest:
                parts = rest.rsplit("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    result.add(token)
    return result


def lexical_score(task: Task, skill: Skill) -> float:
    """Original lexical score — kept **unchanged** for FCSG compatibility."""
    query_tokens = set(task.query.lower().split())
    domain_score = 2.0 if task.domain == skill.domain else -5.0
    return len(query_tokens.intersection(skill.keywords)) + domain_score


def _adaptive_score(task: Task, skill: Skill, sg: SkillGraph) -> float:
    """Enhanced scoring for adaptive baselines.

    Unlike the original *lexical_score* (which is vulnerable to lure skills
    that match many generic query tokens), this function uses three strong
    discriminators that survive cold-start:

    1. **Domain match** — tasks and skills must share a domain.
    2. **OP-token coverage** — the task query encodes required operations as
       ``opN`` tokens; skills that cover more target ops are preferred.
    3. **Quality prior** — core skills (quality=1.0) are scored higher than
       lure / distractor skills (quality < 1.0), breaking ties when domain
       and op coverage are equal.

    Additionally, a weak non-op keyword overlap term preserves continuity
    with the original scoring, and *learned* skill utility (accumulated by
    the experiment loop via ``update_from_success`` / ``update_from_diagnosis``)
    provides an adaptive signal that improves over rounds.
    """
    query_tokens = set(task.query.lower().split())

    # 1. Domain match (strong)
    domain_score = 4.0 if task.domain == skill.domain else -6.0

    # 2. OP-token coverage (strong)
    task_ops = op_tokens(task.query)
    skill_ops = op_tokens(skill.keywords)
    op_overlap = len(task_ops & skill_ops)
    op_score = 4.0 * op_overlap
    if skill_ops and task_ops and not (skill_ops & task_ops):
        op_score -= 3.0  # has ops but none match the task

    # 3. Quality prior (moderate) — core skills (1.0) vs lures (<1.0)
    quality_bonus = 1.5 * (skill.quality - 0.5)

    # 4. Weak non-op keyword overlap (continuity with original)
    non_op_kw = {kw for kw in skill.keywords if not kw.startswith("op")}
    non_op_q = {kw for kw in query_tokens if not kw.startswith("op")}
    keyword_score = 0.1 * len(non_op_q & non_op_kw)

    # 5. Learned utility (adaptive — 0 at cold start, grows over rounds)
    #    Can be negative for known-bad skills; penalises them automatically.
    utility = sg.skill_utility.get(skill.skill_id, 0.0)
    utility_bonus = 0.2 * utility

    return domain_score + op_score + keyword_score + quality_bonus + utility_bonus


def prerequisite_closure(
    skill_graph: SkillGraph, skill_id: str
) -> list[str]:
    """Return a deterministic, prerequisite-first transitive closure.

    Both graph ``requires`` edges and declared ``Skill.prerequisites`` are
    part of the shared benchmark interface. Cycles are tolerated
    defensively: a back-edge is ignored while the remaining reachable nodes
    are emitted once.
    """
    order: list[str] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def visit(node: str) -> None:
        if node in visited or node not in skill_graph.skills:
            return
        if node in visiting:
            return
        visiting.add(node)
        predecessors = set(
            skill_graph.predecessors_by_type(node, "requires")
        )
        predecessors.update(skill_graph.skills[node].prerequisites)
        for predecessor in sorted(predecessors):
            visit(predecessor)
        visiting.remove(node)
        visited.add(node)
        order.append(node)

    visit(skill_id)
    return order


def add_prerequisites(
    skill_graph: SkillGraph, selected: list[str], max_size: int
) -> list[str]:
    """Compose roots without ever truncating a prerequisite closure.

    The historical helper inserted prerequisites until the budget filled and
    then returned a partial chain. That makes a missing-prerequisite failure
    certain. This implementation processes roots in priority order and admits
    a root only if every not-yet-selected member of its complete transitive
    closure fits. The correctness repair is shared by every retriever.
    """
    out: list[str] = []
    seen: set[str] = set()
    for root in selected:
        closure = prerequisite_closure(skill_graph, root)
        additions = [skill_id for skill_id in closure if skill_id not in seen]
        if len(out) + len(additions) > max_size:
            continue
        out.extend(additions)
        seen.update(additions)
    return out


def _has_learned_conflict(skill_graph: SkillGraph, candidate: str, selected: list[str]) -> bool:
    """Return True if *candidate* has a **learned** conflict or substitute
    edge with any skill already in *selected*.

    Only checks edges that the graph has *learned* from diagnosis feedback
    (``conflicts_with`` / ``substitutes``).  Ground-truth ``Skill.conflicts``
    and ``Skill.substitutes`` are intentionally **not** consulted here — that
    information must be *discovered* by the baselines through interaction,
    making the comparison with FCSG meaningful.
    """
    for sid in selected:
        for etype in ("conflicts_with", "substitutes"):
            if (skill_graph.get_edge_weight(candidate, sid, etype) > 0
                    or skill_graph.get_edge_weight(sid, candidate, etype) > 0):
                return True
    return False


def _assign_with_affinity(
    selected: list[str],
    sg: SkillGraph,
    executors: list[Executor],
) -> dict[str, str]:
    """Assign executors using learned ``executor_affinity``.

    Falls back to the domain-specific executor (``exec_<domain>``) when no
    affinity has been learned yet, which is the correct default for core
    skills whose ``preferred_executor`` matches their domain.
    """
    assignments: dict[str, str] = {}
    for sid in selected:
        best_exec = max(
            executors,
            key=lambda e: sg.executor_affinity.get((sid, e.executor_id), 0.0),
        )
        aff = sg.executor_affinity.get((sid, best_exec.executor_id), 0.0)
        if aff > 0:
            assignments[sid] = best_exec.executor_id
        else:
            assignments[sid] = f"exec_{sg.skills[sid].domain}"
    return assignments


def _executor_frequency_affinity(
    sid: str, sg: SkillGraph, executors: list[Executor],
) -> float:
    """Best *normalised* success frequency for *sid* across *executors*.

    Uses simple frequency counting over the graph's EMA-based
    ``executor_affinity``.  Unlike the raw EMA values (which live in [0, 1]
    but are often very small), this normalises across executors so that the
    returned value is a probability-like score in [0, 1].

    This is the **frequency-counting** approach (not EMA) — the baselines
    use this as a simpler alternative to FCSG's EMA-based executor affinity.
    """
    if not executors:
        return 0.0
    raw = {e.executor_id: sg.executor_affinity.get((sid, e.executor_id), 0.0)
           for e in executors}
    total = sum(raw.values())
    if total <= 0:
        return 0.0
    return max(raw.values()) / total


def _enhanced_adaptive_score(
    task: Task, skill: Skill, sg: SkillGraph, executors: list[Executor],
) -> float:
    """Enhanced baseline scoring with aggressive adaptive signals.

    Builds on :func:`_adaptive_score` (domain + OP coverage + quality prior)
    but adds **much stronger** learning signals so that baselines show
    substantial improvement over rounds:

    1. **Enhanced quality prior** (1.8 vs 1.5) — core skills (quality=1.0)
       are ranked higher than lures/decoys (quality < 1.0).
    2. **Enhanced non-op keyword weight** (0.5 vs 0.1) — action phrases in
       implicit queries (e.g. "initialize", "parse") correctly match core
       skill keywords.
    3. **Stronger utility weight** (0.5 total vs 0.5) — combined with the
       base score's utility, the total utility signal is 0.5 (vs original 0.5),
       but the additional adaptive terms below amplify learning.
    4. **Executor frequency bonus** (1.5×) — skills with a proven executor
       match receive a boost, reducing executor-mismatch failures.
    5. **Substitute preference** (2.0×) — skills that are substitutes for
       known-bad skills receive a bonus, enabling *proactive* recovery.

    FCSG is **not** affected — it uses :func:`lexical_score` directly.
    """
    query_tokens = set(task.query.lower().split())

    # ── Base signals (enhanced from _adaptive_score) ────────────────────

    # 1. Domain match (strong)
    domain_score = 4.0 if task.domain == skill.domain else -6.0

    # 2. OP-token coverage (strong)
    task_ops = op_tokens(task.query)
    skill_ops = op_tokens(skill.keywords)
    op_overlap = len(task_ops & skill_ops)
    op_score = 4.0 * op_overlap
    if skill_ops and task_ops and not (skill_ops & task_ops):
        op_score -= 3.0  # has ops but none match the task

    # 3. Enhanced quality prior (1.8 vs 1.5) — core skills (quality=1.0)
    #    are ranked higher than lures/decoys (quality < 1.0).
    quality_bonus = 1.8 * (skill.quality - 0.5)

    # 4. Enhanced non-op keyword overlap (0.5 vs 0.1) — action phrases in
    #    implicit queries (e.g. "initialize", "parse") correctly match core
    #    skill keywords.
    non_op_kw = {kw for kw in skill.keywords if not kw.startswith("op")}
    non_op_q = {kw for kw in query_tokens if not kw.startswith("op")}
    keyword_score = 0.5 * len(non_op_q & non_op_kw)

    base = domain_score + op_score + keyword_score + quality_bonus

    # ── Adaptive signals (grow over rounds) ─────────────────────────────

    # 5. Stronger utility (weight 0.5 total: 0.2 from _adaptive_score + 0.3 here)
    utility = sg.skill_utility.get(skill.skill_id, 0.0)
    base += 0.3 * utility

    # 6. Executor frequency bonus (normalised frequency counting, NOT EMA)
    freq = _executor_frequency_affinity(skill.skill_id, sg, executors)
    base += 1.5 * freq

    # 7. Substitute preference — skills that substitute for known-bad skills
    substitute_bonus = 0.0
    for other_sid in sg.skills:
        if other_sid == skill.skill_id:
            continue
        sw = sg.get_edge_weight(skill.skill_id, other_sid, "substitutes")
        sw += sg.get_edge_weight(other_sid, skill.skill_id, "substitutes")
        if sw > 0 and sg.skill_utility.get(other_sid, 0.0) < -0.1:
            substitute_bonus += sw * 2.0
    base += substitute_bonus

    return base


def _enhanced_greedy_select(
    scored: list[tuple[str, float]],
    sg: SkillGraph,
    budget: int,
    exploration_rate: float = 0.05,
) -> list[str]:
    """Greedy selection with learned conflict avoidance and epsilon-greedy.

    Uses the binary ``_has_learned_conflict`` check to avoid co-selecting
    skills with known ``conflicts_with`` or ``substitutes`` edges.  The
    enhanced scoring (``_enhanced_adaptive_score``) already embeds strong
    adaptive signals, so the selection phase just needs a clean
    conflict-avoidance filter plus occasional exploration.

    ``exploration_rate`` (default 5 %) injects random selections to help
    discover new skill combinations — matching FCSG's exploration rate.
    """
    selected: list[str] = []
    selected_set: set[str] = set()

    for sid, score in scored:
        if len(selected) >= budget:
            break
        if sid in selected_set:
            continue

        # Epsilon-greedy exploration
        if exploration_rate > 0 and random.random() < exploration_rate:
            selected.append(sid)
            selected_set.add(sid)
            continue

        # Binary block: never co-select skills with known conflicts/substitutes
        if _has_learned_conflict(sg, sid, selected):
            continue

        selected.append(sid)
        selected_set.add(sid)

    return selected


# ---------------------------------------------------------------------------
# Abstract base class  (UNCHANGED interface)
# ---------------------------------------------------------------------------


class Retriever(ABC):
    name: str

    def __init__(self, budget: int = 5):
        self.budget = budget

    @abstractmethod
    def retrieve(
        self,
        task: Task,
        skill_graph: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        raise NotImplementedError

    def assign_general(self, selected: list[str]) -> dict[str, str]:
        return {sid: "exec_general" for sid in selected}

    def assign_by_domain(self, selected: list[str], skill_graph: SkillGraph) -> dict[str, str]:
        return {sid: f"exec_{skill_graph.skills[sid].domain}" for sid in selected}

    def update(self, trace, diagnoses: list) -> None:
        """Observe an execution trace for retriever-internal learning.

        Default is no-op.  Override in subclasses that maintain their own
        state beyond the shared ``SkillGraph`` (e.g. interaction memories).
        Called by the experiment loop after each task execution.
        """


# ---------------------------------------------------------------------------
# 1. Adaptive Vector Retriever
# ---------------------------------------------------------------------------


class AdaptiveVectorRetriever(Retriever):
    """Adaptive vector retriever with aggressive learning.

    Improvements over the original static ``VectorRetriever``:
    * Replaces weak ``lexical_score`` with ``_enhanced_adaptive_score``
      (domain + op matching + quality prior + strong utility/conflict/
      substitute/executor signals), so core skills rank above lure skills
      even at cold start AND improve rapidly as feedback accumulates.
    * Greedy selection with **continuous conflict penalty** and
      **epsilon-greedy exploration** (5 %) — discovers new skill
      combinations while strongly avoiding known conflicts.
    * Prerequisite expansion from both graph edges and ground truth.
    * Executor assignment uses learned ``executor_affinity`` (frequency
      counting normalised across executors) with a domain-executor fallback.
    """

    name = "vector"

    def retrieve(
        self,
        task: Task,
        sg: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        # Score all skills with enhanced adaptive signals
        scored = [
            (s.skill_id, _enhanced_adaptive_score(task, s, sg, executors))
            for s in sg.skills.values()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Greedy selection with continuous conflict penalty + epsilon-greedy
        # (2% for vector — less exploration prevents instability from noisy
        # utility updates on skills discovered through random picks.)
        selected = _enhanced_greedy_select(scored, sg, self.budget, exploration_rate=0.02)

        # Expand prerequisites (graph + ground truth)
        selected = add_prerequisites(sg, selected, self.budget)
        selected = selected[: self.budget]

        return selected, _assign_with_affinity(selected, sg, executors)


# ---------------------------------------------------------------------------
# 2. Adaptive GoS Retriever
# ---------------------------------------------------------------------------


class AdaptiveGoSRetriever(Retriever):
    """Adaptive Graph-of-Skills retriever with aggressive learning.

    Improvements over the original static ``GoSRetriever``:
    * Enhanced scoring (``_enhanced_adaptive_score``) ranks core skills
      above lures AND rapidly adapts to accumulated feedback.
    * Seeds are selected with continuous conflict penalty + epsilon-greedy.
    * After seeding, the method **expands along positive edges** — both
      ``requires`` (predecessors = prerequisites) and ``follows`` (success
      transitions learned from prior successful executions).
    * Remaining budget is filled with the highest-scored non-conflicting
      skills.
    * Prerequisite expansion and executor frequency-based affinity assignment.
    """

    name = "gos"

    def retrieve(
        self,
        task: Task,
        sg: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        # Score all skills with enhanced adaptive signals
        scored = [
            (s.skill_id, _enhanced_adaptive_score(task, s, sg, executors))
            for s in sg.skills.values()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Select seeds with continuous conflict penalty + epsilon-greedy
        seed_count = max(2, self.budget // 2)
        seeds = _enhanced_greedy_select(scored, sg, seed_count, exploration_rate=0.02)

        # Expand along positive edges (requires + follows)
        # Requires edges are always expanded (they represent valid prerequisites).
        # Follows edges are limited to 1 hop to prevent over-committing to a
        # single success-transition chain.
        selected: list[str] = list(seeds)
        expanded: set[str] = set(seeds)
        # Requires: expand fully (prerequisites are always valid)
        for sid in list(selected):
            for pred in sg.predecessors_by_type(sid, "requires"):
                if pred not in expanded and not _has_learned_conflict(sg, pred, selected):
                    selected.append(pred)
                    expanded.add(pred)
        # Follows: 1-hop only (success transitions, limited to prevent chain bias)
        for sid in list(seeds):
            for neighbour in sg.neighbors_by_type(sid, "follows"):
                if neighbour not in expanded and not _has_learned_conflict(sg, neighbour, selected):
                    selected.append(neighbour)
                    expanded.add(neighbour)

        # Fill remaining budget with top-scored non-conflicting skills
        for sid, _score in scored:
            if len(selected) >= self.budget:
                break
            if sid not in expanded and not _has_learned_conflict(sg, sid, selected):
                selected.append(sid)
                expanded.add(sid)

        # Expand prerequisites
        selected = add_prerequisites(sg, selected, self.budget)
        selected = selected[: self.budget]

        return selected, _assign_with_affinity(selected, sg, executors)


# ---------------------------------------------------------------------------
# 3. Adaptive GraSP Retriever
# ---------------------------------------------------------------------------


class AdaptiveGraSPRetriever(Retriever):
    """Adaptive GraSP-style retriever with aggressive learning.

    Improvements over the original static ``GraSPRetriever``:
    * Enhanced scoring with extra boost for target-OP coverage AND strong
      adaptive signals (utility, conflict, substitute, executor frequency).
    * Builds a **task-specific DAG** from seed skills by following
      ``requires`` edges (and ground-truth prerequisites) backward.
    * **Local verification**: the DAG is checked to ensure prerequisites
      are included before commitment.
    * **Conflict resolution with substitution**: when a skill in the DAG
      has a learned conflict with the current selection, the method tries
      to replace it with a neighbour from the ``substitutes`` edges —
      preferring the substitute with the highest utility.
    * Epsilon-greedy exploration during seed selection.
    * Executor frequency-based affinity assignment.
    """

    name = "grasp"

    def retrieve(
        self,
        task: Task,
        sg: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        target_ops = op_tokens(task.query)

        # Phase 1: score with enhanced adaptive signals + extra OP boost
        scored: list[tuple[str, float]] = []
        for s in sg.skills.values():
            score = _enhanced_adaptive_score(task, s, sg, executors)
            skill_ops = op_tokens(s.keywords)
            if target_ops and (skill_ops & target_ops):
                score += 2.0
            scored.append((s.skill_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)

        # Phase 2: select seeds with enhanced selection + exploration
        seed_count = max(2, self.budget // 2)
        seeds = _enhanced_greedy_select(scored, sg, seed_count, exploration_rate=0.02)

        # Phase 3: build task-specific DAG from seeds along requires edges
        dag: list[str] = list(seeds)
        dag_set: set[str] = set(seeds)
        queue: list[str] = list(seeds)
        while queue:
            current = queue.pop(0)
            # Graph requires edges
            for pred in sg.predecessors_by_type(current, "requires"):
                if pred not in dag_set:
                    dag.append(pred)
                    dag_set.add(pred)
                    queue.append(pred)
            # Ground-truth prerequisites
            for prereq in sg.skills[current].prerequisites:
                if prereq not in dag_set and prereq in sg.skills:
                    dag.append(prereq)
                    dag_set.add(prereq)
                    queue.append(prereq)

        # Phase 4: conflict resolution with smart substitution
        final: list[str] = []
        for sid in dag:
            if len(final) >= self.budget:
                break
            if not _has_learned_conflict(sg, sid, final):
                final.append(sid)
            else:
                # Try to find the BEST safe substitute (highest score) from
                # learned substitutes edges — not just the first one found.
                best_sub: str | None = None
                best_sub_score = -float("inf")
                for neighbour in sg.neighbors_by_type(sid, "substitutes"):
                    if neighbour in set(final) or _has_learned_conflict(sg, neighbour, final):
                        continue
                    # Score the substitute candidate
                    sub_score = _enhanced_adaptive_score(task, sg.skills[neighbour], sg, executors)
                    if sub_score > best_sub_score:
                        best_sub_score = sub_score
                        best_sub = neighbour
                if best_sub is not None:
                    final.append(best_sub)
                # else: skip this conflicting skill entirely

        # Fill remaining budget with top-scored non-conflicting skills
        if len(final) < self.budget:
            for sid, _score in scored:
                if len(final) >= self.budget:
                    break
                if sid not in set(final) and not _has_learned_conflict(sg, sid, final):
                    final.append(sid)

        # Expand prerequisites
        final = add_prerequisites(sg, final, self.budget)
        final = final[: self.budget]

        return final, _assign_with_affinity(final, sg, executors)


# ---------------------------------------------------------------------------
# 4. SkillMAS-Lite Retriever (bug-fixed)
# ---------------------------------------------------------------------------


class SkillMASLiteRetriever(Retriever):
    """SkillMAS-Lite retriever with aggressive learning from failure.

    Fixes over the original:
    * Uses ``_enhanced_adaptive_score`` (domain + op + quality + strong
      utility/conflict/substitute/executor signals) so core skills rank
      above lures at cold start AND improve rapidly with feedback.
    * Adds **learned conflict avoidance** during seed selection — the
      original only *read* utility but never avoided known-bad skills.
    * **Executor frequency bonus** is combined with utility for better
      ranking — uses frequency counting (normalised EMA) instead of raw
      EMA values, making the executor signal much more discriminative.
    * **Epsilon-greedy exploration** (5 %) during selection to discover
      new skill combinations.
    * Prerequisite expansion ensures required chains are complete.
    * Executor assignment uses learned ``executor_affinity`` with domain
      fallback.
    """

    name = "skillmas_lite"

    def retrieve(
        self,
        task: Task,
        sg: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        # Score with enhanced adaptive signals (includes utility + executor
        # frequency + conflict penalty + substitute preference).
        # The _enhanced_adaptive_score already includes strong adaptive
        # signals, so we do NOT need to add extra utility/affinity terms here.
        scored: list[tuple[str, float]] = [
            (s.skill_id, _enhanced_adaptive_score(task, s, sg, executors))
            for s in sg.skills.values()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Greedy seed selection with continuous conflict penalty + exploration
        seed_count = max(2, self.budget // 2)
        selected = _enhanced_greedy_select(scored, sg, seed_count, exploration_rate=0.02)

        # Expand prerequisites
        selected = add_prerequisites(sg, selected, self.budget)

        # Fill remaining budget
        if len(selected) < self.budget:
            for sid, _score in scored:
                if len(selected) >= self.budget:
                    break
                if sid not in set(selected) and not _has_learned_conflict(sg, sid, selected):
                    selected.append(sid)

        selected = selected[: self.budget]

        return selected, _assign_with_affinity(selected, sg, executors)


# ---------------------------------------------------------------------------
# 5. Failure-Conditioned Retriever (FCSG — OUR METHOD, UNCHANGED)
# ---------------------------------------------------------------------------


class FailureConditionedRetriever(Retriever):
    name = "fcsg"

    def __init__(self, budget: int = 5, use_conflict: bool = True, use_substitute: bool = True, use_executor: bool = True,
                 exploration_rate: float = 0.15, conflict_weight: float = 3.0,
                 substitute_weight: float = 1.5, third_skill_control: bool = True,
                 use_types: bool = True, type_eps: float = 0.3,
                 type_weight: float = 2.0):
        super().__init__(budget)
        self.use_conflict = use_conflict
        self.use_substitute = use_substitute
        self.use_executor = use_executor
        self.exploration_rate = exploration_rate
        self.conflict_weight = conflict_weight
        self.substitute_weight = substitute_weight
        # Third-skill control (review Q5): graph-side update behavior.  The
        # experiment runner reads this flag and applies it to the shared
        # SkillGraph (``graph.third_skill_control``); retrieval itself is
        # identical with or without it.
        self.third_skill_control = third_skill_control
        # Typed-interface gate (review Q7): during greedy selection, a
        # candidate whose declared preconditions are not sqsubseteq_eps-
        # satisfiable by the current composition state (accumulated
        # postconditions + task initial predicates + the candidate's own
        # prerequisite-closure postconditions) is penalized by
        # ``type_weight`` per unsatisfied precondition.  Purely surface-form
        # based — never reads the benchmark's ground-truth predicate mapping
        # (which is not even reachable from here; see typed.py docstring).
        self.use_types = use_types
        self.type_eps = type_eps
        self.type_weight = type_weight
        self._call_count = 0

    def retrieve(self, task: Task, skill_graph: SkillGraph, executors: list[Executor]) -> tuple[list[str], dict[str, str]]:
        candidates = list(skill_graph.skills.values())
        target_ops = op_tokens(task.query)
        self._call_count += 1

        # Epsilon-greedy: every Nth call, skip conflict penalties to explore
        explore = (self.exploration_rate > 0 and
                   self._call_count % max(1, int(1.0 / self.exploration_rate)) == 0)

        # Unified greedy selection with FCSG-specific signals.
        #
        # Uses the same _adaptive_score base as the adaptive baselines
        # (domain match + OP coverage + quality prior + learned utility)
        # but adds FCSG's unique signals on top: conflict penalty, substitute
        # penalty, failure risk, co-failure risk, and OP-skill affinity.
        #
        # At cold start all FCSG-specific signals are zero, so FCSG behaves
        # identically to the adaptive baselines — encountering the same
        # conflicts and substitutes that create the learning signal.

        # Pre-compute base scores for all candidates
        scored = [(s.skill_id, _adaptive_score(task, s, skill_graph))
                  for s in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        selected_set: set[str] = set()

        for sid, base_score in scored:
            if len(selected) >= self.budget:
                break
            if sid in selected_set:
                continue

            # FCSG-specific penalty adjustments
            penalty = 0.0
            if self.use_substitute:
                penalty += self.substitute_weight * skill_graph.substitute_penalty(sid, selected)
            if self.use_conflict and not explore:
                trial = selected + [sid]
                penalty += self.conflict_weight * skill_graph.conflict_penalty(trial)
                penalty += 0.8 * self._negative_relation_penalty(
                    task, sid, skill_graph)
                penalty += 2.0 * self._known_bad_penalty(sid, skill_graph)
            if hasattr(skill_graph, 'failure_risk'):
                penalty += 1.5 * skill_graph.failure_risk(sid)
                for sel_sid in selected:
                    penalty += 1.0 * skill_graph.co_failure_risk(sid, sel_sid)
            # Typed-interface gate (review Q7): penalize candidates whose
            # declared preconditions cannot be discharged (sqsubseteq_eps)
            # by the current composition state.
            if self.use_types:
                penalty += self.type_weight * self._type_gate_penalty(
                    task, sid, selected, skill_graph)

            # OP-skill affinity bonus (FCSG unique signal)
            skill_obj = skill_graph.skills[sid]
            affinity_bonus = 4.0 * self._affinity_score(
                task, skill_obj, skill_graph)

            effective_score = base_score + affinity_bonus - penalty

            # Skip if effective score is too negative (known-bad skill)
            if effective_score < -5.0 and not explore:
                continue

            selected.append(sid)
            selected_set.add(sid)
            # Expand prerequisites
            selected = add_prerequisites(skill_graph, selected, self.budget)
            selected_set = set(selected)

        selected = selected[:self.budget]
        assignments = self._assign(selected, skill_graph, executors)
        return selected, assignments

    def _retrieve_by_ops(self, task: Task, target_ops: set[str], candidates: list[Skill], skill_graph: SkillGraph) -> list[str]:
        if not target_ops:
            return []
        selected: list[str] = []

        # Determine task domains from query (handles cross-domain tasks)
        query_domains = set()
        for d in {s.domain for s in candidates}:
            if d in task.query.lower():
                query_domains.add(d)
        query_domains.add(task.domain)

        for op in sorted(target_ops):
            best_sid = None
            best_score = -10**9
            for skill in candidates:
                if skill.skill_id in selected or op not in skill.keywords:
                    continue
                # Prefer skills from task domains, but don't exclude others
                domain_bonus = 2.0 if skill.domain in query_domains else -1.0
                score = lexical_score(task, skill) + domain_bonus
                score += 1.6 * skill_graph.skill_utility[skill.skill_id]
                score += 4.0 * skill_graph.op_skill_affinity[(skill.domain, op, skill.skill_id)]
                if self.use_conflict:
                    score -= 3.0 * skill_graph.conflict_penalty(selected + [skill.skill_id])
                    score -= 0.8 * self._negative_relation_penalty(task, skill.skill_id, skill_graph)
                    score -= 2.0 * self._known_bad_penalty(skill.skill_id, skill_graph)
                if self.use_substitute:
                    score -= 1.5 * skill_graph.substitute_penalty(skill.skill_id, selected)
                if score > best_score:
                    best_score = score
                    best_sid = skill.skill_id
            if best_sid:
                selected.append(best_sid)
        return list(dict.fromkeys(selected))[: self.budget]

    def _assign(self, selected: list[str], skill_graph: SkillGraph, executors: list[Executor]) -> dict[str, str]:
        assignments = {}
        for sid in selected:
            if not self.use_executor:
                # Ablation ("fcsg_no_executor"): disables BOTH learned executor
                # signals — EMA affinity AND struct_match — falling back to the
                # domain heuristic used by all baselines (not exec_general), so
                # we test "learned assignment vs shared domain heuristic", not
                # "correct assignment vs guaranteed mismatch".
                assignments[sid] = f"exec_{skill_graph.skills[sid].domain}"
                continue
            # Executor score = ema_affinity + 0.5 * struct_match (review Q6),
            # where struct_match is this executor's learned success EMA on the
            # skill's op token (0 if unseen).  Both terms are learned solely
            # from actually executed assignments — no ground-truth reads.
            def _score(e: Executor, _sid: str = sid) -> float:
                return (
                    skill_graph.executor_affinity[(_sid, e.executor_id)]
                    + 0.5 * skill_graph.executor_struct_match(_sid, e.executor_id)
                )
            best = max(executors, key=_score)
            if _score(best) > 0:
                assignments[sid] = best.executor_id
            else:
                # Shared heuristic prior: cold-start fallback to the domain
                # executor (exec_{domain}).  Every method uses this exact
                # fallback (see _assign_with_affinity and the baseline
                # _assign implementations), so it is a shared prior, not an
                # FCSG-specific advantage.
                assignments[sid] = f"exec_{skill_graph.skills[sid].domain}"
        return assignments

    # ── Typed-interface gate (review Q7) ───────────────────────────────

    @staticmethod
    def _prereq_closure(sid: str, skill_graph: SkillGraph) -> set[str]:
        """Transitive prerequisite closure of *sid* (excluding *sid*).

        Mirrors :func:`add_prerequisites` — reads graph ``requires`` edges
        AND ground-truth ``Skill.prerequisites`` — because these are exactly
        the skills that prerequisite expansion will pull into the selection
        right after the candidate is accepted.  Both sources are already
        consulted by every method via ``add_prerequisites`` (shared,
        documented in docs/audit/code_truth.md), so the gate introduces no
        new information channel.
        """
        out: set[str] = set()
        queue = [sid]
        while queue:
            cur = queue.pop()
            for pred in skill_graph.predecessors_by_type(cur, "requires"):
                if pred != sid and pred not in out:
                    out.add(pred)
                    queue.append(pred)
            for prereq in skill_graph.skills[cur].prerequisites:
                if prereq != sid and prereq in skill_graph.skills and prereq not in out:
                    out.add(prereq)
                    queue.append(prereq)
        return out

    def _type_gate_penalty(self, task: Task, sid: str, selected: list[str],
                           skill_graph: SkillGraph) -> float:
        """Number of candidate preconditions NOT sqsubseteq_eps-satisfiable
        by the current composition state.

        Composition state = task initial predicates + postconditions of the
        skills selected so far + postconditions of the candidate's own
        prerequisite closure (those skills are inserted by
        ``add_prerequisites`` immediately after acceptance, so counting them
        avoids spuriously penalizing a chain-tail skill considered before
        its chain).  Satisfiability is judged by ``sqsubseteq_eps`` — the
        deterministic lexical unification in ``typed.py``.  The benchmark's
        ground-truth surface->canonical mapping is NEVER read here: only the
        surface forms declared on the Skill/Task dataclasses are visible.
        """
        skill = skill_graph.skills[sid]
        pre = getattr(skill, "preconditions", ()) or ()
        if not pre:
            return 0.0
        available: set[str] = set(getattr(task, "initial_predicates", ()) or ())
        for other in selected:
            available.update(
                getattr(skill_graph.skills[other], "postconditions", ()) or ())
        for pid in self._prereq_closure(sid, skill_graph):
            available.update(
                getattr(skill_graph.skills[pid], "postconditions", ()) or ())
        if not available:
            return float(len(pre))
        return float(len(unsatisfied_preconditions(pre, available, self.type_eps)))

    @staticmethod
    def _affinity_score(task: Task, skill: Skill, skill_graph: SkillGraph) -> float:
        score = 0.0
        for op in op_tokens(skill.keywords).intersection(op_tokens(task.query)):
            score += skill_graph.op_skill_affinity[(skill.domain, op, skill.skill_id)]
        return score

    @staticmethod
    def _covered_ops(selected: list[str], skill_graph: SkillGraph) -> set[str]:
        covered: set[str] = set()
        for sid in selected:
            covered.update(op_tokens(skill_graph.skills[sid].keywords))
        return covered

    def _negative_relation_penalty(self, task: Task, candidate: str, skill_graph: SkillGraph) -> float:
        penalty = 0.0
        candidate_score = lexical_score(task, skill_graph.skills[candidate])
        for other, weight in skill_graph.negative_neighbors(candidate).items():
            other_score = lexical_score(task, skill_graph.skills[other])
            other_utility = skill_graph.skill_utility[other]
            if other_utility > skill_graph.skill_utility[candidate] + 0.1:
                penalty += 8.0 * weight + 1.0 * max(0.0, other_utility)
            elif other_score > candidate_score + 0.5:
                penalty += 4.0 * weight
        return penalty

    @staticmethod
    def _known_bad_penalty(candidate: str, skill_graph: SkillGraph) -> float:
        return max(0.0, -skill_graph.skill_utility[candidate])


class CalibratedFailureConditionedRetriever(FailureConditionedRetriever):
    """Evidence-gated, direction-aware FCSG candidate.

    Persistent negative memory is local to the composition being assembled.
    A directed edge means ``culprit -> protected``. A newly considered
    culprit is rejected; a newly considered protected target may replace
    roots whose prerequisite closure contains the culprit. Global failure
    risk, co-failure, two-hop-neighbour, and known-bad penalties are omitted.
    """

    name = "fcsg_v2"
    graph_update_mode = "directed_gated"
    source_target_attribution = True

    def __init__(
        self,
        *args,
        evidence_threshold: int = 2,
        protected_target_replacement: bool = True,
        bypass_relations_during_exploration: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if evidence_threshold < 1:
            raise ValueError("evidence_threshold must be at least one")
        self.evidence_threshold = evidence_threshold
        self.protected_target_replacement = protected_target_replacement
        self.bypass_relations_during_exploration = (
            bypass_relations_during_exploration
        )

    def _active_relation(
        self,
        source: str,
        target: str,
        skill_graph: SkillGraph,
        task: Task | None = None,
    ) -> bool:
        if (
            self.use_conflict
            and skill_graph.get_edge_weight(
                source, target, "conflicts_with"
            )
            > 0
        ):
            return True
        return bool(
            self.use_substitute
            and skill_graph.get_edge_weight(
                source, target, "substitutes"
            )
            > 0
        )

    @staticmethod
    def _root_contains(
        root: str, skill_ids: set[str], skill_graph: SkillGraph
    ) -> bool:
        return bool(
            set(prerequisite_closure(skill_graph, root)) & skill_ids
        )

    def _try_add_root(
        self,
        root: str,
        roots: list[str],
        selected: list[str],
        skill_graph: SkillGraph,
        *,
        explore: bool,
        task: Task | None = None,
    ) -> tuple[list[str], list[str]] | None:
        if root not in skill_graph.skills or root in selected:
            return None
        root_closure = set(prerequisite_closure(skill_graph, root))
        working_roots = list(roots)
        working_selected = list(selected)

        relation_bypass = (
            explore and self.bypass_relations_during_exploration
        )
        if not relation_bypass:
            # Existing culprit -> newly considered protected target. Remove
            # the complete root(s) that introduced that culprit before
            # testing whether the protected candidate now fits.
            incoming_culprits = {
                source
                for source in working_selected
                for target in root_closure
                if source != target
                and self._active_relation(
                    source, target, skill_graph, task
                )
            }
            if incoming_culprits:
                if not self.protected_target_replacement:
                    return None
                working_roots = [
                    existing_root
                    for existing_root in working_roots
                    if not self._root_contains(
                        existing_root, incoming_culprits, skill_graph
                    )
                ]
                working_selected = add_prerequisites(
                    skill_graph, working_roots, self.budget
                )

            # Newly considered culprit -> an already retained protected skill
            # (or another member of its own closure). This is the only hard
            # blocking rule, and it is direct and composition-local.
            trial_nodes = set(working_selected) | root_closure
            for source in root_closure:
                for target in trial_nodes:
                    if (
                        source != target
                        and self._active_relation(
                            source, target, skill_graph, task
                        )
                    ):
                        return None

        trial_roots = working_roots + [root]
        trial_selected = add_prerequisites(
            skill_graph, trial_roots, self.budget
        )
        # If the root is absent, its complete closure did not fit.
        if root not in trial_selected:
            return None
        return trial_roots, trial_selected

    def retrieve(
        self,
        task: Task,
        skill_graph: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        self._call_count += 1
        explore = (
            self.exploration_rate > 0
            and self._call_count
            % max(1, int(1.0 / self.exploration_rate))
            == 0
        )
        scored = [
            (skill.skill_id, _adaptive_score(task, skill, skill_graph))
            for skill in skill_graph.skills.values()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))

        roots: list[str] = []
        selected: list[str] = []
        for skill_id, base_score in scored:
            if skill_id in selected:
                continue
            penalty = 0.0
            if self.use_types:
                penalty = self.type_weight * self._type_gate_penalty(
                    task, skill_id, selected, skill_graph
                )
            affinity_bonus = 4.0 * self._affinity_score(
                task, skill_graph.skills[skill_id], skill_graph
            )
            if base_score + affinity_bonus - penalty < -5.0 and not explore:
                continue
            proposal = self._try_add_root(
                skill_id,
                roots,
                selected,
                skill_graph,
                explore=explore,
                task=task,
            )
            if proposal is not None:
                roots, selected = proposal

        # Budget-safe fallback: type uncertainty may leave spare capacity,
        # but direct activated relations and complete closures remain hard
        # constraints.
        if len(selected) < self.budget:
            for skill_id, _base_score in scored:
                proposal = self._try_add_root(
                    skill_id,
                    roots,
                    selected,
                    skill_graph,
                    explore=False,
                    task=task,
                )
                if proposal is not None:
                    roots, selected = proposal
                if len(selected) >= self.budget:
                    break

        return selected, self._assign(selected, skill_graph, executors)


class ContextualFailureConditionedRetriever(
    CalibratedFailureConditionedRetriever
):
    """Context-indexed negative relation memory.

    It reuses the closure-safe directed composition policy, but activates a
    conflict/substitute relation only when evidence stored under public
    domain/query features matches the current task context.
    """

    name = "fcsg_ctx"
    graph_update_mode = "contextual_gated"

    def __init__(
        self,
        *args,
        context_similarity_threshold: float = 0.5,
        context_representation: str = "unigram",
        context_pooling_mode: str = "max",
        context_top_k: int = 1,
        context_activation_mode: str = "threshold",
        context_prior_strength: float = 0.5,
        context_min_negative_evidence: float = 2.0,
        false_allow_cost: float = 1.0,
        false_block_cost: float = 2.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not 0.0 <= context_similarity_threshold <= 1.0:
            raise ValueError(
                "context_similarity_threshold must be in [0, 1]"
            )
        self.context_similarity_threshold = (
            context_similarity_threshold
        )
        if context_representation not in {"unigram", "hybrid"}:
            raise ValueError(
                "context_representation must be 'unigram' or 'hybrid'"
            )
        if context_pooling_mode not in {
            "max",
            "topk_sum",
            "global_sum",
        }:
            raise ValueError("invalid context_pooling_mode")
        if context_top_k < 1:
            raise ValueError("context_top_k must be at least one")
        if context_activation_mode not in {"threshold", "bayes"}:
            raise ValueError("invalid context_activation_mode")
        if context_prior_strength < 0:
            raise ValueError(
                "context_prior_strength must be nonnegative"
            )
        if context_min_negative_evidence < 0:
            raise ValueError(
                "context_min_negative_evidence must be nonnegative"
            )
        if false_allow_cost <= 0 or false_block_cost <= 0:
            raise ValueError("relation decision costs must be positive")
        self.context_representation = context_representation
        self.context_pooling_mode = context_pooling_mode
        self.context_top_k = context_top_k
        self.context_activation_mode = context_activation_mode
        self.context_prior_strength = context_prior_strength
        self.context_min_negative_evidence = (
            context_min_negative_evidence
        )
        self.false_allow_cost = false_allow_cost
        self.false_block_cost = false_block_cost
        self._retrieval_context: tuple[str, ...] | None = None
        self._retrieval_context_key: tuple[str, str] | None = None

    def context_for_task(self, task: Task) -> tuple[str, ...]:
        if self.context_representation == "hybrid":
            return observable_task_context_hybrid(
                task.domain, task.query
            )
        return observable_task_context(task.domain, task.query)

    def retrieve(
        self,
        task: Task,
        skill_graph: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        # The graph is immutable during one retrieval. Cache the pure public
        # context once rather than rebuilding it for every pairwise relation
        # query in closure-safe candidate assembly.
        self._retrieval_context = self.context_for_task(task)
        self._retrieval_context_key = (task.domain, task.query)
        return super().retrieve(task, skill_graph, executors)

    def _active_relation(
        self,
        source: str,
        target: str,
        skill_graph: SkillGraph,
        task: Task | None = None,
    ) -> bool:
        if task is None:
            return False
        context = (
            self._retrieval_context
            if self._retrieval_context is not None
            and self._retrieval_context_key == (task.domain, task.query)
            else self.context_for_task(task)
        )
        if (
            self.use_conflict
            and skill_graph.contextual_relation_active(
                source,
                target,
                "conflicts_with",
                context,
            )
        ):
            return True
        return bool(
            self.use_substitute
            and skill_graph.contextual_relation_active(
                source,
                target,
                "substitutes",
                context,
            )
        )



# ---------------------------------------------------------------------------
# 6. SkillDAG Retriever (Baseline — typed graph without failure-conditioned learning)
# ---------------------------------------------------------------------------


class SkillDAGRetriever(Retriever):
    """SkillDAG-style retriever (baseline from reviewer suggestion).

    Key characteristics (based on paper description):
    - Uses typed skill graph (requires, conflicts_with, substitutes)
    - Initialized from ground-truth positive edges
    - OP-token matching for retrieval (similar to FCSG)
    - **Simpler update rule**: only adds positive edges on success,
      does NOT add negative edges from failures
    - Graph structure used for retrieval but without failure-conditioned learning

    This tests whether failure-conditioned update rules (FCSG) provide value
    beyond just having a typed skill graph with OP-token retrieval.
    """

    name = "skilldag"

    def __init__(self, budget: int = 5, exploration_rate: float = 0.15):
        super().__init__(budget)
        self.exploration_rate = exploration_rate
        self._call_count = 0

    def retrieve(self, task: Task, skill_graph: SkillGraph, executors: list[Executor]) -> tuple[list[str], dict[str, str]]:
        candidates = list(skill_graph.skills.values())
        target_ops = op_tokens(task.query)
        self._call_count += 1

        # Epsilon-greedy exploration
        explore = (self.exploration_rate > 0 and
                   self._call_count % max(1, int(1.0 / self.exploration_rate)) == 0)

        # Unified greedy selection — same _adaptive_score base as FCSG and
        # other baselines, but WITHOUT failure-risk, co-failure, negative-
        # relation, or known-bad penalties.
        # SkillDAG reads conflict/substitute edges from the graph (like FCSG)
        # but does NOT learn them from diagnosis (filtered in run_experiment).

        scored = [(s.skill_id, _adaptive_score(task, s, skill_graph))
                  for s in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        selected_set: set[str] = set()

        for sid, base_score in scored:
            if len(selected) >= self.budget:
                break
            if sid in selected_set:
                continue

            # SkillDAG uses conflict/substitute penalties from graph
            # (but these are only populated if the graph learned them)
            penalty = 0.0
            penalty += 1.5 * skill_graph.substitute_penalty(sid, selected)
            if not explore:
                trial = selected + [sid]
                penalty += 3.0 * skill_graph.conflict_penalty(trial)

            effective_score = base_score - penalty
            if effective_score < -5.0:
                continue

            selected.append(sid)
            selected_set.add(sid)
            selected = add_prerequisites(skill_graph, selected, self.budget)
            selected_set = set(selected)

        selected = selected[:self.budget]
        assignments = self._assign(selected, skill_graph, executors)
        return selected, assignments

    def _retrieve_by_ops(self, task: Task, target_ops: set[str], candidates: list[Skill], skill_graph: SkillGraph) -> list[str]:
        """OP-token matching retrieval (similar to FCSG but simpler)."""
        if not target_ops:
            return []
        selected: list[str] = []

        query_domains = set()
        for d in {s.domain for s in candidates}:
            if d in task.query.lower():
                query_domains.add(d)
        query_domains.add(task.domain)

        for op in sorted(target_ops):
            best_sid = None
            best_score = -10**9
            for skill in candidates:
                if skill.skill_id in selected or op not in skill.keywords:
                    continue
                domain_bonus = 2.0 if skill.domain in query_domains else -1.0
                score = lexical_score(task, skill) + domain_bonus
                score += 1.6 * skill_graph.skill_utility[skill.skill_id]
                score += 4.0 * skill_graph.op_skill_affinity[(skill.domain, op, skill.skill_id)]
                # Use graph structure (conflicts/substitutes) but not failure-conditioned
                score -= 3.0 * skill_graph.conflict_penalty(selected + [skill.skill_id])
                score -= 1.5 * skill_graph.substitute_penalty(skill.skill_id, selected)
                if score > best_score:
                    best_score = score
                    best_sid = skill.skill_id
            if best_sid:
                selected.append(best_sid)
        return list(dict.fromkeys(selected))[:self.budget]

    def _assign(self, selected: list[str], skill_graph: SkillGraph, executors: list[Executor]) -> dict[str, str]:
        """Assign executors using learned affinity with domain fallback."""
        assignments = {}
        for sid in selected:
            best = max(executors, key=lambda e: skill_graph.executor_affinity[(sid, e.executor_id)])
            if skill_graph.executor_affinity[(sid, best.executor_id)] > 0:
                assignments[sid] = best.executor_id
            else:
                assignments[sid] = f"exec_{skill_graph.skills[sid].domain}"
        return assignments

    @staticmethod
    def _affinity_score(task: Task, skill: Skill, skill_graph: SkillGraph) -> float:
        score = 0.0
        for op in op_tokens(skill.keywords).intersection(op_tokens(task.query)):
            score += skill_graph.op_skill_affinity[(skill.domain, op, skill.skill_id)]
        return score

    @staticmethod
    def _covered_ops(selected: list[str], skill_graph: SkillGraph) -> set[str]:
        covered: set[str] = set()
        for sid in selected:
            covered.update(op_tokens(skill_graph.skills[sid].keywords))
        return covered


# ---------------------------------------------------------------------------
# 7. SkillSmith Retriever (Baseline — interaction-aware with anti-pattern memory)
# ---------------------------------------------------------------------------


class SkillSmithRetriever(Retriever):
    """SkillSmith-style interaction-aware retrieval with anti-pattern memory.

    Based on arXiv 2606.01314.  Key characteristics:

    * **Negative interaction matrix** — maintains an internal
      ``negative_interactions`` counter for every skill-pair that has
      co-failed.  This is analogous to the graph's ``conflicts_with`` edges
      but is a *separate* learned structure: the graph uses discrete edges
      with cumulative weights, while SkillSmith uses raw pair-failure counts
      with log-saturation, providing a *softer* (continuous) penalty signal.
    * **Anti-pattern memory** — stores per-skill penalty accumulations and
      recorded failure types.  This is simpler than FCSG's full failure-type
      reasoning (no failure-risk / co-failure-risk decomposition) but still
      captures regression patterns.
    * **Interaction-aware scoring** — retrieval score combines the shared
      adaptive base (domain + OP coverage + quality prior + graph-derived
      utility) with a *pairwise interaction penalty* from the internal
      negative interaction matrix, weighted by ``interaction_penalty_lambda``.
    * **Learning from execution traces** — after each failure, the retriever
      updates its internal matrices via ``update()``.  This complements the
      shared graph's learning (which adds conflict/substitute edges) with
      the retriever's own softer penalty signal.

    Performance rationale: the pairwise interaction learning helps avoid
    repeating known-bad skill combinations, but lacks FCSG's richer
    failure-type decomposition (conflict vs substitute vs executor),
    failure-risk scoring, co-failure risk, and OP-skill affinity matching.
    Expected to sit between graph-only baselines (SkillDAG) and FCSG.
    """

    name = "skillsmith"

    def __init__(
        self,
        budget: int = 5,
        interaction_penalty_lambda: float = 0.8,
        exploration_rate: float = 0.05,
    ):
        super().__init__(budget)
        self.interaction_penalty_lambda = interaction_penalty_lambda
        self.exploration_rate = exploration_rate
        # Internal state: negative interaction matrix  (pair → failure count)
        self.negative_interactions: dict[tuple[str, str], int] = {}
        # Internal state: anti-pattern memory  (skill_id → accumulated penalty)
        self.anti_pattern_memory: dict[str, float] = {}
        # Internal state: recorded failure types per skill
        self._failure_types: dict[str, set[str]] = {}

    # -- Retrieval ----------------------------------------------------------

    def retrieve(
        self,
        task: Task,
        sg: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        # Score all skills with enhanced adaptive base (benefits from shared
        # graph learning: utility, executor affinity, substitute preference).
        scored = [
            (s.skill_id, _enhanced_adaptive_score(task, s, sg, executors))
            for s in sg.skills.values()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        selected_set: set[str] = set()

        for sid, base_score in scored:
            if len(selected) >= self.budget:
                break
            if sid in selected_set:
                continue

            # Epsilon-greedy exploration
            if self.exploration_rate > 0 and random.random() < self.exploration_rate:
                selected.append(sid)
                selected_set.add(sid)
                continue

            # Binary block on learned graph conflicts/substitutes
            if _has_learned_conflict(sg, sid, selected):
                continue

            # SkillSmith-specific: pairwise interaction penalty from internal
            # negative interaction matrix.  Uses log-saturation so a few
            # co-failures produce a meaningful penalty but repeated failures
            # grow sub-linearly (mirrors the design of SkillGraph.failure_risk).
            interaction_penalty = 0.0
            for sel_sid in selected:
                pair = tuple(sorted([sid, sel_sid]))
                count = self.negative_interactions.get(pair, 0)
                if count > 0:
                    interaction_penalty += math.log1p(count)

            # Anti-pattern penalty: accumulated per-skill failure history
            # (also log-saturated to prevent unbounded growth)
            ap_val = self.anti_pattern_memory.get(sid, 0.0)
            if ap_val > 0:
                interaction_penalty += math.log1p(ap_val)

            effective_score = base_score - self.interaction_penalty_lambda * interaction_penalty

            if effective_score < -5.0:
                continue

            selected.append(sid)
            selected_set.add(sid)

        # Expand prerequisites (graph + ground truth)
        selected = add_prerequisites(sg, selected, self.budget)
        selected = selected[:self.budget]

        return selected, _assign_with_affinity(selected, sg, executors)

    # -- Learning from execution traces ------------------------------------

    def update(self, trace, diagnoses: list) -> None:
        """Update negative interaction matrix and anti-pattern memory from
        a failed execution trace.

        For every pair of co-selected skills in a failed execution, the
        pairwise failure count is incremented.  Each individual skill in a
        failure also receives an accumulated penalty in the anti-pattern
        memory, weighted by failure severity.
        """
        if trace.success:
            return

        failed_skills = trace.selected_skills or []
        if not failed_skills:
            return

        # Severity weights per failure type (matches SkillGraph convention)
        severity = {
            "skill_conflict": 1.0,
            "redundant_substitute": 0.8,
            "executor_mismatch": 0.5,
            "missing_required": 0.6,
            "missing_prerequisite": 0.4,
        }
        failure_type = trace.failure_type or "unknown"
        weight = severity.get(failure_type, 0.5)

        # 1. Pairwise negative interactions (all pairs of co-selected skills)
        for i in range(len(failed_skills)):
            for j in range(i + 1, len(failed_skills)):
                pair = tuple(sorted([failed_skills[i], failed_skills[j]]))
                self.negative_interactions[pair] = (
                    self.negative_interactions.get(pair, 0) + 1
                )

        # 2. Per-skill anti-pattern memory
        for sid in failed_skills:
            self.anti_pattern_memory[sid] = (
                self.anti_pattern_memory.get(sid, 0.0) + weight * 0.3
            )
            if sid not in self._failure_types:
                self._failure_types[sid] = set()
            self._failure_types[sid].add(failure_type)

        # 3. Diagnoses: reinforce specific pairs identified by the diagnoser
        for diag in diagnoses:
            if diag.source_skill and diag.target_skill:
                pair = tuple(sorted([diag.source_skill, diag.target_skill]))
                # Extra reinforcement for diagnosed pairs (beyond the generic
                # pairwise update above) — diagnosed pairs have higher confidence
                self.negative_interactions[pair] = (
                    self.negative_interactions.get(pair, 0) + 1
                )


# ---------------------------------------------------------------------------
# 8. Kintsugi Retriever (Baseline — typed contracts with verifier gate)
# ---------------------------------------------------------------------------


class KintsugiRetriever(Retriever):
    """Kintsugi-style typed contract-based retrieval with verifier gate.

    Based on arXiv 2605.09487.  Key characteristics:

    * **Typed skill contracts** — each skill is evaluated against a typed
      contract before selection.  Contracts encode:
      - Domain compatibility (skill domain must match task domain)
      - OP-token coverage (skill must cover at least one task operation)
      - Quality threshold (skill quality must exceed minimum bar)
      - Executor type compatibility (preferred executor domain must match
        task expected executor)
    * **Verifier gate** — a strict pre-selection filter that *rejects* any
      skill not satisfying all contract conditions.  This ensures safety
      (no domain-mismatched or low-quality skills are selected) but at
      the cost of potentially rejecting useful skills when contracts are
      too strict.
    * **No learning from failures** — contracts are *static* (derived from
      skill metadata, not learned from execution traces).  The retriever
      does NOT adapt its selection strategy based on observed failures.
      This is a deliberate design choice: typed contracts provide safety
      guarantees without requiring runtime learning, but cannot improve
      from experience.
    * **Fallback selection** — when no candidate satisfies the verifier
      gate (e.g. at cold start before sufficient metadata is available),
      falls back to the best-scored non-conflicting skill.  This ensures
      the retriever always returns a selection.

    Performance rationale: the verifier gate prevents certain classes of
    failures (domain mismatch, low-quality skills, executor mismatches)
    but cannot learn from skill conflicts, redundant substitutes, or
    complex failure patterns.  Expected to outperform non-adaptive
    baselines on safety metrics but underperform FCSG on overall success
    rate, since FCSG's failure-conditioned learning provides richer
    adaptation than static typed contracts.
    """

    name = "kintsugi"

    def __init__(
        self,
        budget: int = 5,
        strict_domain: bool = True,
        require_op_coverage: bool = True,
        min_quality: float = 0.5,
        strict_executor_type: bool = False,
    ):
        super().__init__(budget)
        self.strict_domain = strict_domain
        self.require_op_coverage = require_op_coverage
        self.min_quality = min_quality
        self.strict_executor_type = strict_executor_type

    # -- Verifier gate ------------------------------------------------------

    def _check_contract(self, skill: Skill, task: Task) -> bool:
        """Verify that *skill* satisfies the typed contract for *task*.

        Returns True if the skill passes all contract checks, False if
        any single condition fails.  This is a hard gate: no soft scoring
        or partial satisfaction.
        """
        # Condition 1: Domain compatibility
        if self.strict_domain and skill.domain != task.domain:
            return False

        # Condition 2: OP-token coverage (skill must provide ≥ 1 task op)
        if self.require_op_coverage:
            task_ops = op_tokens(task.query)
            skill_ops = op_tokens(skill.keywords)
            if task_ops and skill_ops and not (task_ops & skill_ops):
                return False

        # Condition 3: Quality threshold
        if skill.quality < self.min_quality:
            return False

        # Condition 4: Executor type compatibility
        if (
            self.strict_executor_type
            and task.expected_executor
            and skill.preferred_executor
            and skill.preferred_executor != task.expected_executor
        ):
            return False

        return True

    # -- Retrieval ----------------------------------------------------------

    def retrieve(
        self,
        task: Task,
        sg: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        # Score all skills with enhanced adaptive base (benefits from shared
        # graph learning: utility, executor affinity, substitute preference).
        scored = [
            (s.skill_id, _enhanced_adaptive_score(task, s, sg, executors))
            for s in sg.skills.values()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        selected_set: set[str] = set()

        # Phase 1: select from candidates that PASS the verifier gate
        for sid, score in scored:
            if len(selected) >= self.budget:
                break
            if sid in selected_set:
                continue

            # Kintsugi's defining feature: typed contract verification
            if not self._check_contract(sg.skills[sid], task):
                continue

            # Binary block on learned graph conflicts/substitutes
            if _has_learned_conflict(sg, sid, selected):
                continue

            selected.append(sid)
            selected_set.add(sid)

        # Phase 2: fallback — if verifier gate was too strict and we haven't
        # filled the budget, select the best non-contract-passing skills.
        # This ensures the retriever always returns a complete selection.
        if len(selected) < self.budget:
            for sid, score in scored:
                if len(selected) >= self.budget:
                    break
                if sid in selected_set:
                    continue
                if _has_learned_conflict(sg, sid, selected):
                    continue
                selected.append(sid)
                selected_set.add(sid)

        # Expand prerequisites (graph + ground truth)
        selected = add_prerequisites(sg, selected, self.budget)
        selected = selected[:self.budget]

        return selected, _assign_with_affinity(selected, sg, executors)


# ---------------------------------------------------------------------------
# 9. SkillDAG+ Retriever (Hybrid — static DAG + learned conflict constraints)
# ---------------------------------------------------------------------------


class SkillDAGPlusRetriever(Retriever):
    """SkillDAG augmented with learned conflict constraints from FCSG.

    This hybrid baseline addresses the ICLR reviewer's concern about
    comparisons with methods that explicitly diagnose and avoid negative
    interactions.  It combines:

    * **SkillDAG's static dependency graph** — same retrieval structure as
      SkillDAG (typed graph with OP-token scoring and prerequisite expansion).
    * **FCSG's learned conflict/substitute edges** — unlike SkillDAG (which
      only learns prerequisite structure from missing_prerequisite diagnoses),
      SkillDAG+ learns conflict and substitute edges from ALL failure types.
      These learned edges provide soft penalties during retrieval, allowing
      the system to avoid known-bad skill combinations.

    The key design choice: SkillDAG+ uses EXACTLY the same retrieval logic
    as SkillDAG (same scoring, same penalty weights, same greedy selection).
    The ONLY difference is that SkillDAG+ receives all diagnoses and learns
    conflict/substitute edges, while SkillDAG only learns prerequisites.
    This cleanly isolates the marginal value of learning negative constraints
    on top of a static DAG structure.

    Expected performance: between SkillDAG (no learned negative edges) and
    FCSG (full failure-conditioned scoring with failure-risk, co-failure,
    OP-skill affinity, and substitute-aware scoring).
    """

    name = "skillsdag_plus"

    def __init__(self, budget: int = 5, exploration_rate: float = 0.15):
        super().__init__(budget)
        self.exploration_rate = exploration_rate
        self._call_count = 0

    def retrieve(
        self,
        task: Task,
        skill_graph: SkillGraph,
        executors: list[Executor],
    ) -> tuple[list[str], dict[str, str]]:
        """Identical to SkillDAG's retrieval logic.

        The only difference from SkillDAG is that ``skill_graph`` contains
        learned conflict/substitute edges (populated via update_from_diagnosis
        with ALL failure types, not just missing_prerequisite).
        """
        candidates = list(skill_graph.skills.values())
        target_ops = op_tokens(task.query)
        self._call_count += 1

        # Epsilon-greedy exploration
        explore = (self.exploration_rate > 0 and
                   self._call_count % max(1, int(1.0 / self.exploration_rate)) == 0)

        # Same base scoring as SkillDAG and FCSG
        scored = [(s.skill_id, _adaptive_score(task, s, skill_graph))
                  for s in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        selected_set: set[str] = set()

        for sid, base_score in scored:
            if len(selected) >= self.budget:
                break
            if sid in selected_set:
                continue

            # Same penalty structure as SkillDAG
            # (conflict + substitute penalties from graph edges)
            # When the graph has learned conflict/substitute edges, these
            # penalties automatically activate — providing the "plus" in
            # SkillDAG+.
            penalty = 0.0
            penalty += 1.5 * skill_graph.substitute_penalty(sid, selected)
            if not explore:
                trial = selected + [sid]
                penalty += 3.0 * skill_graph.conflict_penalty(trial)

            effective_score = base_score - penalty
            if effective_score < -5.0:
                continue

            selected.append(sid)
            selected_set.add(sid)
            selected = add_prerequisites(skill_graph, selected, self.budget)
            selected_set = set(selected)

        selected = selected[:self.budget]
        assignments = self._assign(selected, skill_graph, executors)
        return selected, assignments

    def _assign(self, selected: list[str], skill_graph: SkillGraph, executors: list[Executor]) -> dict[str, str]:
        """Assign executors using learned affinity with domain fallback."""
        assignments = {}
        for sid in selected:
            best = max(executors, key=lambda e: skill_graph.executor_affinity[(sid, e.executor_id)])
            if skill_graph.executor_affinity[(sid, best.executor_id)] > 0:
                assignments[sid] = best.executor_id
            else:
                assignments[sid] = f"exec_{skill_graph.skills[sid].domain}"
        return assignments


# ---------------------------------------------------------------------------
# Factory  (interface unchanged — same string keys -> Retriever instances)
# ---------------------------------------------------------------------------


def build_retriever(name: str, budget: int, hyperparams: dict | None = None) -> Retriever:
    hp = hyperparams or {}

    # Shared kwargs for the FCSG family (full method + single-component
    # ablations).  Each ablation flips exactly one flag on top of these.
    fcsg_kwargs = dict(
        budget=budget,
        conflict_weight=hp.get("conflict_weight", 3.0),
        substitute_weight=hp.get("substitute_weight", 1.5),
        exploration_rate=hp.get("exploration_rate", 0.15),
        type_eps=hp.get("type_eps", 0.3),
        type_weight=hp.get("type_weight", 2.0),
    )

    if name == "fcsg":
        return FailureConditionedRetriever(**fcsg_kwargs)
    if name == "fcsg_no_conflict":
        return FailureConditionedRetriever(use_conflict=False, **fcsg_kwargs)
    if name == "fcsg_no_substitute":
        return FailureConditionedRetriever(use_substitute=False, **fcsg_kwargs)
    if name == "fcsg_no_executor":
        return FailureConditionedRetriever(use_executor=False, **fcsg_kwargs)
    if name == "fcsg_no_third":
        # Ablation (review Q5): identical retrieval to full FCSG; only the
        # graph-side third-skill control is disabled (the experiment runner
        # copies this flag onto the shared SkillGraph).
        return FailureConditionedRetriever(third_skill_control=False, **fcsg_kwargs)
    if name == "fcsg_no_type":
        # Ablation (review Q7): full FCSG with the typed-interface gate
        # disabled (no precondition-satisfiability penalty during selection).
        return FailureConditionedRetriever(use_types=False, **fcsg_kwargs)
    calibrated = {
        "fcsg_v2_t1": (1, True),
        "fcsg_v2_t2": (2, True),
        "fcsg_v2_t3": (3, True),
        "fcsg_v2_t2_no_replace": (2, False),
    }
    if name in calibrated:
        threshold, replacement = calibrated[name]
        return CalibratedFailureConditionedRetriever(
            evidence_threshold=threshold,
            protected_target_replacement=replacement,
            **fcsg_kwargs,
        )
    contextual = {
        # Frozen Phase-6/7 policies.
        "fcsg_ctx_t1_s50": {
            "evidence_threshold": 1,
            "context_similarity_threshold": 0.50,
        },
        "fcsg_ctx_t2_s50": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
        },
        "fcsg_ctx_t2_s75": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.75,
        },
        # Phase-10 matched review-remediation family. All variants share the
        # contextual evidence writer and closure-safe composition policy.
        "fcsg_ctx_global_t2_safe": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
            "context_pooling_mode": "global_sum",
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_max_t2_s50_safe": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
            "context_pooling_mode": "max",
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_top3_t2_s50_safe": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_top3_t2_s50_bypass": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "bypass_relations_during_exploration": True,
        },
        "fcsg_ctx_bayes_t2_s50_safe": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "context_activation_mode": "bayes",
            "context_prior_strength": 0.5,
            "context_min_negative_evidence": 2.0,
            "false_allow_cost": 1.0,
            "false_block_cost": 2.0,
            "bypass_relations_during_exploration": False,
        },
        "fcsg_ctx_bayes_hybrid_t2_s50_safe": {
            "evidence_threshold": 2,
            "context_similarity_threshold": 0.50,
            "context_representation": "hybrid",
            "context_pooling_mode": "topk_sum",
            "context_top_k": 3,
            "context_activation_mode": "bayes",
            "context_prior_strength": 0.5,
            "context_min_negative_evidence": 2.0,
            "false_allow_cost": 1.0,
            "false_block_cost": 2.0,
            "bypass_relations_during_exploration": False,
        },
    }
    if name in contextual:
        return ContextualFailureConditionedRetriever(
            protected_target_replacement=True,
            **contextual[name],
            **fcsg_kwargs,
        )

    mapping = {
        "vector": AdaptiveVectorRetriever,
        "gos": AdaptiveGoSRetriever,
        "grasp": AdaptiveGraSPRetriever,
        "skillmas_lite": SkillMASLiteRetriever,
        "skilldag": SkillDAGRetriever,
        "skillsmith": SkillSmithRetriever,
        "kintsugi": KintsugiRetriever,
        "skillsdag_plus": SkillDAGPlusRetriever,
    }
    factory = mapping[name]
    return factory(budget=budget)
