"""Synthetic benchmark generator for skill-composition experiments.

Generates a complex skill library and task suite designed to exercise
**failure-conditioned skill-graph learning** (FCSG).  The benchmark is
structured so that five distinct failure modes — *missing_prerequisite*,
*skill_conflict*, *redundant_substitute*, *executor_mismatch*, and
*missing_required* — all occur at meaningful frequencies, giving
FCSG rich learning signal from diagnostic feedback.

Key design decisions (revision for failure-conditioned learning)
----------------------------------------------------------------
* **High-frequency conflict/substitute failures.**  Two new task
  profiles — ``conflict_trap`` (18 %) and ``substitute_ambiguity``
  (18 %) — force the retriever to choose between skills that share
  operation tokens but carry conflict or substitute edges.  Together
  these *conflict-heavy* profiles account for ~41 % of tasks.
* **Focused target pool.**  Conflict/substitute tasks sample targets
  from a focused pool of ~110 core skills (2 deep chains per domain)
  instead of all 231 core skills.  This ensures FCSG encounters the
  same conflict edges multiple times, enabling robust edge learning.
* **Near-irrelevant quality gap.**  Decoy skills (conflict/substitute)
  have quality 0.99-1.00, virtually matching core skills (1.0).  This
  prevents retrieval baselines from trivially distinguishing core from
  decoy via quality prior alone, ensuring genuine ambiguity.
* **High implicit-query rate for conflict-heavy tasks.**  85 % of
  conflict_trap tasks and 80 % of substitute_ambiguity tasks use
  implicit queries (action phrases only, no op tokens), maximising
  retrieval confusion between core and decoy skills.
* **~15 % cross-domain tasks.**  Cross-domain profiles (easy_cross,
  medium_cross, hard_cross) account for ~15 % of tasks, close to the
  original benchmark rate.
* **conflict_rate = substitute_rate = 0.50.**  Every decoy carries both
  conflict and substitute edges, maximising the negative-edge signal
  available for FCSG to learn.

Task profiles and expected failure-mode contributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
= ==================  ======  ===========================================
% Profile             Weight  Primary failure modes
= ==================  ======  ===========================================
20  easy              0.20    missing_prerequisite
 3  easy_cross        0.03    missing_prerequisite, executor_mismatch
10  medium_same       0.10    missing_prerequisite
 7  medium_cross      0.07    missing_prerequisite, executor_mismatch
 6  hard_same         0.06    missing_prerequisite
 5  hard_cross        0.05    missing_prerequisite, executor_mismatch
20  conflict_trap     0.20    skill_conflict ★
20  substitute_ambig  0.20    redundant_substitute ★
 4  hard_mixed        0.04    skill_conflict, redundant_substitute
 5  exec_challenge    0.05    executor_mismatch ★
= ==================  ======  ===========================================

★ = primary failure mode the profile is designed to exercise.

Backward compatibility
----------------------
* ``SyntheticBenchmark`` dataclass interface unchanged (positional).
* ``Skill``, ``Task``, ``Executor`` dataclass fields from ``types.py``
  are unchanged.
* ``build_synthetic_benchmark()`` keeps the original five parameters
  (``library_size``, ``tasks_per_split``, ``seed``, ``conflict_rate``,
  ``substitute_rate``) and adds optional keyword-only parameters with
  sensible defaults.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .types import Executor, Skill, Task


# ── domain / chain topology ────────────────────────────────────────────

DOMAINS: list[str] = [
    "web", "code", "data", "shell", "shopping",
    "household", "cloud", "ml", "security", "mobile", "network",
]

# (chain_id, chain_length)
# 21 core skills per domain = 3x5 + 1x4 + 1x2
CHAIN_STRUCTURE: list[tuple[int, int]] = [
    (0, 5),   # deep-0:  indices 0-4   (chain length 5)
    (1, 5),   # deep-1:  indices 5-9   (chain length 5)
    (2, 5),   # deep-2:  indices 10-14 (chain length 5)
    (3, 4),   # medium:  indices 15-18 (chain length 4)
    (4, 2),   # shallow: indices 19-20 (chain length 2)
]

# action phrases for natural-language query generation
# indices 0-19 each map to a distinct semantic action
_ACTION_PHRASES: dict[int, tuple[str, str]] = {
    0:  ("initialize", "bootstrap"),
    1:  ("parse input", "read data"),
    2:  ("transform", "convert"),
    3:  ("validate", "check integrity"),
    4:  ("filter", "select"),
    5:  ("aggregate", "summarise"),
    6:  ("serialize", "format output"),
    7:  ("authenticate", "verify identity"),
    8:  ("encrypt", "secure data"),
    9:  ("deploy", "release service"),
    10: ("monitor", "observe"),
    11: ("debug", "diagnose"),
    12: ("cache", "store result"),
    13: ("optimize", "tune performance"),
    14: ("migrate", "transfer"),
    15: ("configure", "set up"),
    16: ("provision", "allocate resource"),
    17: ("orchestrate", "coordinate"),
    18: ("audit", "inspect"),
    19: ("replicate", "duplicate"),
}


# ── typed-interface layer (review Q7) ──────────────────────────────────
#
# Canonical predicates: the effect of executing op token ``op{domain}_{idx}``
# is the canonical predicate ``pred::{domain}::{idx}``.  Skill interfaces are
# derived deterministically from EXISTING generator structure:
#   * the skill's own op token        -> one postcondition predicate;
#   * each entry of Skill.prerequisites -> one precondition predicate
#     (the prerequisite skill's op effect).
# Noise skills (decoys / near-miss / polyglot / generic) have empty
# ``prerequisites`` in this generator, so they honestly receive EMPTY
# precondition sets — no structure is invented for them.
#
# Surface variation: each skill declares predicates in the idiolect of its
# NAMESPACE (the declaring agent; we treat domain = agent namespace).  The
# same canonical predicate therefore appears under different surface forms
# in different namespaces (e.g. a near-miss skill in namespace ``src``
# declaring the effect of a ``domain`` op), and — controlled by
# ``predicate_noise`` — the consumer-side (precondition) rendering inside a
# namespace can deviate from the producer-side (postcondition) rendering.
# This makes cross-agent predicate unification (sqsubseteq_eps, see
# ``typed.py``) a real, non-trivial, measurable task.
#
# Determinism / non-interference: rendering draws ONLY from private
# ``random.Random`` instances seeded by string keys — it never consumes the
# benchmark's main RNG stream, so skill libraries and task suites are
# bit-identical to pre-typed-layer generation (verified by fingerprint,
# see docs/impl/typed_layer.md).
#
# GROUND TRUTH ISOLATION: ``_PredicateNamer.ground_truth`` maps every
# emitted surface form to its canonical predicate id.  It is stored on
# ``SyntheticBenchmark.predicate_ground_truth`` for EVALUATION ONLY
# (scripts/run_predicate_unification.py).  Retrievers receive only
# (Task, SkillGraph, executors) and can never read it.

# Every template embeds the verb, the domain token, and the index token.
# Injectivity across canonicals: domain full names and their 3-letter
# prefixes are pairwise distinct across the 11 domains, index digit strings
# are distinct across indices (up to zero-padding of the SAME index), and no
# verb collides with a domain token or a decoration ("is"/"state"/"done"/
# "ok"), so two different canonical predicates can never render to the same
# surface form (defensively asserted in ``_PredicateNamer.render``).
_PREDICATE_TEMPLATES: list[str] = [
    "{verb}_{dom}_{idx}",
    "{dom}_{idx}_{verb}",
    "is_{verb}_{dom}_{idx}",
    "{verb}_{dom}_{idx}_done",
    "state_{dom}_{idx}_{verb}",
    "{dom}_{verb}_{idx}_ok",
]

_STYLE_DIMENSIONS = ("template", "dom_abbrev", "zero_pad", "verb_alt")


def _canonical_predicate(domain: str, idx: int) -> str:
    """Canonical (evaluation-side) id of the effect of op{domain}_{idx}."""
    return f"pred::{domain}::{idx}"


class _PredicateNamer:
    """Deterministic per-namespace surface renderer for canonical predicates.

    The base style of a (canonical predicate, namespace) pair is fixed by a
    private RNG seeded with ``pred|{seed}|{canonical}|{namespace}`` — stable
    across calls and across runs.  For ``role="pre"`` (consumer side), with
    probability ``noise_level`` exactly ONE style dimension is re-rolled,
    modelling agents that reference a predicate slightly differently from
    how its producer declares it.
    """

    def __init__(self, seed: int, noise_level: float):
        self.seed = seed
        self.noise_level = noise_level
        # EVALUATION-ONLY ground truth: surface form -> canonical id.
        self.ground_truth: dict[str, str] = {}

    @staticmethod
    def _base_style(rng: random.Random) -> dict:
        return {
            "template": rng.randrange(len(_PREDICATE_TEMPLATES)),
            "dom_abbrev": rng.random() < 0.35,
            "zero_pad": rng.random() < 0.25,
            "verb_alt": rng.random() < 0.30,
        }

    def render(self, domain: str, idx: int, namespace: str, role: str) -> str:
        canonical = _canonical_predicate(domain, idx)
        base_key = f"pred|{self.seed}|{canonical}|{namespace}"
        rng = random.Random(base_key)
        style = self._base_style(rng)
        if role == "pre":
            rng_pre = random.Random(base_key + "|pre")
            if rng_pre.random() < self.noise_level:
                dim = rng_pre.choice(_STYLE_DIMENSIONS)
                if dim == "template":
                    choices = [t for t in range(len(_PREDICATE_TEMPLATES))
                               if t != style["template"]]
                    style["template"] = rng_pre.choice(choices)
                else:
                    style[dim] = not style[dim]
        verbs = _ACTION_PHRASES.get(idx % 20, ("act", "proc"))
        verb = (verbs[1] if style["verb_alt"] else verbs[0]).replace(" ", "_")
        dom = domain[:3] if style["dom_abbrev"] else domain
        idx_tok = f"{idx:02d}" if style["zero_pad"] else str(idx)
        surface = _PREDICATE_TEMPLATES[style["template"]].format(
            verb=verb, dom=dom, idx=idx_tok,
        )
        prev = self.ground_truth.get(surface)
        assert prev is None or prev == canonical, (
            f"surface collision: {surface!r} maps to both {prev} and {canonical}"
        )
        self.ground_truth[surface] = canonical
        return surface


# ── data classes ────────────────────────────────────────────────────────

@dataclass
class SyntheticBenchmark:
    skills: list[Skill]
    executors: list[Executor]
    train_tasks: list[Task]
    test_tasks: list[Task]
    # EVALUATION-ONLY (review Q7): surface predicate form -> canonical
    # predicate id.  Consumed exclusively by
    # scripts/run_predicate_unification.py; the method side (retrievers,
    # SkillGraph) never receives this object.
    predicate_ground_truth: dict[str, str] = field(default_factory=dict)


# ── internal helpers ────────────────────────────────────────────────────

def _op(domain: str, idx: int) -> str:
    """Unique op token for a given domain and chain index."""
    return f"op{domain}_{idx}"


def _chain_start(chain_id: int) -> int:
    """Starting index for *chain_id* within a domain's skill block."""
    offset = 0
    for cid, length in CHAIN_STRUCTURE:
        if cid == chain_id:
            return offset
        offset += length
    return offset  # pragma: no cover


def _compute_closure(
    target_ids: list[str],
    prereq_map: dict[str, tuple[str, ...]],
) -> list[str]:
    """Transitive prerequisite closure of *target_ids* (includes targets)."""
    closure: set[str] = set(target_ids)
    queue = list(target_ids)
    while queue:
        sid = queue.pop()
        for prereq in prereq_map.get(sid, ()):
            if prereq not in closure:
                closure.add(prereq)
                queue.append(prereq)
    return sorted(closure)


def _build_conflicts_map(
    skills: list[Skill],
) -> dict[str, tuple[list[str], list[str]]]:
    """Map each skill_id to ``(conflict_ids, substitute_ids)``.

    The library declares negative relations on decoy skills, pointing to
    their canonical core targets.  The specialised task generators sample a
    core target and therefore need the reverse index: core -> decoys.  Keep
    both orientations when a core skill is an endpoint so future libraries
    with core-originating declarations remain valid.
    """

    def is_core(skill_id: str) -> bool:
        parts = skill_id.split("_")
        return (
            len(parts) >= 2
            and len(parts[1]) > 1
            and parts[1][0] == "c"
            and parts[1][1:].isdigit()
        )

    core_ids = {skill.skill_id for skill in skills if is_core(skill.skill_id)}
    mutable: dict[str, tuple[set[str], set[str]]] = {}

    def add(core: str, neighbour: str, relation_index: int) -> None:
        conflicts, substitutes = mutable.setdefault(core, (set(), set()))
        if relation_index == 0:
            conflicts.add(neighbour)
        else:
            substitutes.add(neighbour)

    for skill in skills:
        for target in skill.conflicts:
            if target in core_ids:
                add(target, skill.skill_id, 0)
            if skill.skill_id in core_ids:
                add(skill.skill_id, target, 0)
        for target in skill.substitutes:
            if target in core_ids:
                add(target, skill.skill_id, 1)
            if skill.skill_id in core_ids:
                add(skill.skill_id, target, 1)

    return {
        core: (sorted(conflicts), sorted(substitutes))
        for core, (conflicts, substitutes) in mutable.items()
    }


# ── skill generation ────────────────────────────────────────────────────

def _build_skill_library(
    rng: random.Random,
    library_size: int,
    conflict_rate: float,
    substitute_rate: float,
    namer: _PredicateNamer,
) -> tuple[list[Skill], dict[str, list[str]], dict[str, tuple[str, ...]], dict[str, str]]:
    """Return ``(skills, core_by_domain, prereq_map, predicate_ground_truth)``.

    The total number of skills is capped at *library_size*.  Core skills
    (231 = 11 domains x 21 skills) are generated first; the remaining
    budget is allocated across noise categories.

    Allocation (of noise budget = ``library_size - 231``):

    * **55 %** — Decoys (conflict / substitute): near-identical quality
      to core skills (0.96-1.00) to ensure retrieval ambiguity.
    * **10 %** — Same-domain distractors.
    * **25 %** — Near-miss cross-domain op clones.
    * **10 %** — Polyglot bridge skills.
    * Remainder — Generic filler distractors.
    """
    skills: list[Skill] = []
    core_by_domain: dict[str, list[str]] = {d: [] for d in DOMAINS}
    prereq_map: dict[str, tuple[str, ...]] = {}

    def _ok() -> bool:
        return len(skills) < library_size

    def _remaining() -> int:
        return library_size - len(skills)

    # ==================================================================
    # 1. Core skills  (231 total = 11 x 21)
    # ==================================================================
    for domain in DOMAINS:
        for chain_id, length in CHAIN_STRUCTURE:
            start = _chain_start(chain_id)
            for pos in range(length):
                idx = start + pos
                sid = f"{domain}_c{chain_id}_{idx}"
                prereqs: tuple[str, ...] = ()
                if pos > 0:
                    prereqs = (f"{domain}_c{chain_id}_{start + pos - 1}",)
                prereq_map[sid] = prereqs
                op = _op(domain, idx)
                action = _ACTION_PHRASES.get(idx % 20, ("act", "proc"))[0]
                kw = (domain, op, action, "core")
                # Typed interface (review Q7): preconditions keyed by the
                # prerequisite's op effect; postcondition = own op effect.
                pre_preds: tuple[str, ...] = ()
                if pos > 0:
                    prev_idx = start + pos - 1
                    pre_preds = (namer.render(domain, prev_idx, domain, "pre"),)
                post_preds = (namer.render(domain, idx, domain, "post"),)
                skills.append(Skill(
                    skill_id=sid,
                    name=f"{domain} {action} skill {idx}",
                    domain=domain,
                    keywords=kw,
                    prerequisites=prereqs,
                    preferred_executor=f"exec_{domain}",
                    quality=1.0,
                    preconditions=pre_preds,
                    postconditions=post_preds,
                ))
                core_by_domain[domain].append(sid)

    noise_budget = _remaining()  # library_size - 231

    # ==================================================================
    # 2. Decoy skills: share the op AND domain of a core skill but carry
    #    conflict / substitute edges that cause retrieval failures.
    #
    #    KEY DESIGN CHANGE: quality is 0.96-1.00 (was 0.40-0.85).
    #    This makes decoys nearly indistinguishable from core skills by
    #    quality prior alone, ensuring that the retriever genuinely
    #    struggles to pick the right skill — creating the failures that
    #    FCSG needs for failure-conditioned learning.
    #
    #    Budget: 55 % of noise (increased from 45 %).
    # ==================================================================
    decoy_budget = max(0, int(noise_budget * 0.55))
    decoy_added = 0
    for domain in DOMAINS:
        if decoy_added >= decoy_budget:
            break
        for base_sid in core_by_domain[domain]:
            if decoy_added >= decoy_budget:
                break
            parts = base_sid.split("_")          # [domain, cN, idx]
            chain_id = int(parts[1][1:])
            idx = int(parts[2])
            op = _op(domain, idx)
            action = _ACTION_PHRASES.get(idx % 20, ("act", "proc"))[0]
            roll = rng.random()
            if roll < conflict_rate:
                conflicts, substitutes = (base_sid,), ()
                tag = "conflict"
                quality = rng.uniform(0.99, 1.00)
            elif roll < conflict_rate + substitute_rate:
                conflicts, substitutes = (), (base_sid,)
                tag = "substitute"
                quality = rng.uniform(0.99, 1.00)
            else:
                # "both" — conflicts AND substitutes the base skill,
                # plus a random same-domain cross-conflict for richness
                others = [
                    s for s in core_by_domain[domain] if s != base_sid
                ]
                extra = (rng.choice(others),) if others else ()
                conflicts = (base_sid,) + extra
                substitutes = (base_sid,)
                tag = "both"
                quality = rng.uniform(0.99, 1.00)
            sid = f"{domain}_decoy_{chain_id}_{idx}"
            kw = (domain, op, action, tag, "decoy")
            skills.append(Skill(
                skill_id=sid,
                name=f"{domain} {tag} decoy for {base_sid}",
                domain=domain,
                keywords=kw,
                conflicts=conflicts,
                substitutes=substitutes,
                preferred_executor=f"exec_{domain}",
                quality=quality,
                # Typed interface: decoys clone the base skill's op, so
                # they declare the same op-effect postcondition (same
                # namespace -> same surface form as the base).  They have
                # NO prerequisites in the generator, so their precondition
                # set is honestly empty.
                postconditions=(namer.render(domain, idx, domain, "post"),),
            ))
            decoy_added += 1

    # ==================================================================
    # 3. Same-domain noise: same domain, different op-tokens.
    #    Budget: 10 % of noise.
    # ==================================================================
    sdom_budget = max(0, int(noise_budget * 0.10))
    sdom_added = 0
    for domain in DOMAINS:
        if sdom_added >= sdom_budget:
            break
        for k in range(4):   # up to 4 per domain
            if sdom_added >= sdom_budget:
                break
            sid = f"{domain}_sdom_{k}"
            foreign_idx = rng.randint(0, 20)
            op = _op(domain, foreign_idx)
            kw = (domain, op, "distractor", "same_domain_noise")
            skills.append(Skill(
                skill_id=sid,
                name=f"{domain} same-domain distractor {k}",
                domain=domain,
                keywords=kw,
                preferred_executor="exec_general",
                quality=rng.uniform(0.35, 0.55),
                postconditions=(namer.render(domain, foreign_idx, domain, "post"),),
            ))
            sdom_added += 1

    # ==================================================================
    # 4. Near-miss noise: carries the core op but belongs to a DIFFERENT
    #    domain so that op-based retrieval is misled.
    #    Budget: 25 % of noise (reduced from 35 % to fund decoys).
    # ==================================================================
    nm_budget = max(0, int(noise_budget * 0.25))
    nm_added = 0
    for domain in DOMAINS:
        if nm_added >= nm_budget:
            break
        for chain_id, length in CHAIN_STRUCTURE:
            if nm_added >= nm_budget:
                break
            start = _chain_start(chain_id)
            for pos in range(length):
                if nm_added >= nm_budget:
                    break
                idx = start + pos
                shared_action = _ACTION_PHRASES.get(
                    idx % 20, ("act", "proc"),
                )[0]
                others = sorted(d for d in DOMAINS if d != domain)
                for k in range(min(2, len(others))):
                    if nm_added >= nm_budget:
                        break
                    src = others[k]
                    sid = f"nm_{src}_{domain}_{chain_id}_{idx}"
                    op = _op(domain, idx)
                    kw = (src, op, shared_action, "near_miss")
                    skills.append(Skill(
                        skill_id=sid,
                        name=f"{src} near-miss for {domain} {idx}",
                        domain=src,
                        keywords=kw,
                        preferred_executor=f"exec_{src}",
                        quality=rng.uniform(0.60, 0.85),
                        # CROSS-AGENT case: a skill in namespace ``src``
                        # declares the effect of a ``domain`` op — the same
                        # canonical predicate rendered by a different agent.
                        postconditions=(namer.render(domain, idx, src, "post"),),
                    ))
                    nm_added += 1

    # ==================================================================
    # 5. Polyglot skills: cross-domain bridges.
    #    Budget: 10 % of noise.
    # ==================================================================
    poly_budget = max(0, int(noise_budget * 0.10))
    poly_added = 0
    for i, d1 in enumerate(DOMAINS):
        if poly_added >= poly_budget:
            break
        for d2 in DOMAINS[i + 1:]:
            if poly_added >= poly_budget:
                break
            idx = rng.randint(0, 20)
            op = _op(d1, idx)
            action = _ACTION_PHRASES.get(idx % 20, ("act", "proc"))[0]
            sid = f"poly_{d1}_{d2}_{idx}"
            kw = (d1, d2, op, action, "polyglot")
            skills.append(Skill(
                skill_id=sid,
                name=f"{d1}-{d2} bridge skill {idx}",
                domain=d1,
                keywords=kw,
                preferred_executor="exec_general",
                quality=rng.uniform(0.50, 0.75),
                # Bridge skill: declares the d1-op effect in the PARTNER
                # namespace d2 (second cross-agent surface-variation source).
                postconditions=(namer.render(d1, idx, d2, "post"),),
            ))
            poly_added += 1

    # ==================================================================
    # 6. Generic distractors to fill remaining budget.
    # ==================================================================
    next_id = 0
    while _ok():
        domain = rng.choice(DOMAINS)
        idx = rng.randint(0, 20)
        op = _op(domain, idx)
        sid = f"gen_{domain}_{next_id}"
        next_id += 1
        skills.append(Skill(
            skill_id=sid,
            name=f"{domain} generic skill {next_id}",
            domain=domain,
            keywords=(domain, op, "generic"),
            preferred_executor="exec_general",
            quality=rng.uniform(0.30, 0.60),
            postconditions=(namer.render(domain, idx, domain, "post"),),
        ))

    rng.shuffle(skills)
    return skills, core_by_domain, prereq_map, namer.ground_truth


# ── query / task construction ──────────────────────────────────────────

def _build_query(
    closure: list[str],
    task_domains: list[str],
    rng: random.Random,
    implicit_rate: float = 0.30,
) -> str:
    """Build a natural-language task query.

    With probability *implicit_rate* the query uses ONLY action phrases
    (no op tokens), making retrieval harder.  Otherwise, the query
    mentions all required op-tokens and domain names.
    """
    if rng.random() < implicit_rate:
        # IMPLICIT: action phrases only — no op tokens visible
        parts_text: list[str] = []
        for sid in closure:
            p = sid.split("_")
            cidx = int(p[2])
            phrase = _ACTION_PHRASES.get(
                cidx % 20, ("process", "handle"),
            )
            parts_text.append(phrase[0])
        domain_words = " and ".join(task_domains)
        return (
            f"task: {' -> '.join(parts_text)} "
            f"in {domain_words} environment"
        )
    else:
        # EXPLICIT: mention all ops + domain names
        closure_ops: list[str] = []
        for sid in closure:
            parts = sid.split("_")
            closure_ops.append(_op(parts[0], int(parts[2])))
        domain_words = " and ".join(task_domains)
        return (
            f"{domain_words} task requiring "
            + " ".join(closure_ops)
            + " with reusable core procedure"
        )


def _make_task(
    rng: random.Random,
    split: str,
    idx: int,
    skills: list[Skill],
    core_by_domain: dict[str, list[str]],
    prereq_map: dict[str, tuple[str, ...]],
    profile: str,
    budget: int = 5,
    force_general_executor: bool = False,
    include_forbidden_pairs: bool = True,
) -> Task:
    """Generate one task according to *profile*.

    Profiles:
        easy           -- 1 target pos 1-2, closure 2-3, single domain
        easy_cross     -- 2 targets from 2 domains at pos 1, closure 4
        medium_same    -- 1 target from medium chain, closure 3-4
        medium_cross   -- 2 targets from 2 domains at pos 1, closure 4
        hard_same      -- deep pos 2 + shallow pos 19-20, closure 4-5
        hard_cross     -- deep pos 2 + shallow pos 19-20, closure 4-5
    """
    MAX_ATTEMPTS = 120

    for _ in range(MAX_ATTEMPTS):
        targets: list[str] = []
        task_domains: list[str] = []

        if profile == "easy":
            d = rng.choice(DOMAINS)
            task_domains = [d]
            pos = rng.choice([1, 2])
            targets = [f"{d}_c0_{pos}"]

        elif profile == "easy_cross":
            ds = rng.sample(DOMAINS, 2)
            task_domains = ds
            targets = [f"{ds[0]}_c0_1", f"{ds[1]}_c0_1"]

        elif profile == "medium_same":
            d = rng.choice(DOMAINS)
            task_domains = [d]
            pos = rng.choice([2, 3])
            targets = [f"{d}_c3_{_chain_start(3) + pos}"]

        elif profile == "medium_cross":
            ds = rng.sample(DOMAINS, 2)
            task_domains = ds
            targets = [f"{ds[0]}_c0_1", f"{ds[1]}_c0_1"]

        elif profile == "hard_same":
            d = rng.choice(DOMAINS)
            task_domains = [d]
            shallow_pos = rng.choice([19, 20])
            targets = [f"{d}_c0_2", f"{d}_c4_{shallow_pos}"]

        elif profile == "hard_cross":
            ds = rng.sample(DOMAINS, 2)
            task_domains = ds
            shallow_pos = rng.choice([19, 20])
            targets = [f"{ds[0]}_c0_2", f"{ds[1]}_c4_{shallow_pos}"]

        else:
            raise ValueError(f"Unknown profile: {profile}")

        closure = _compute_closure(targets, prereq_map)
        if len(closure) > budget or len(closure) < 2:
            continue

        required_skills = tuple(targets)
        query = _build_query(closure, task_domains, rng)

        # Background forbidden pairs from the full skill list.  The
        # profile-only regime sweep disables these for prerequisite-oriented
        # tasks so its relational-share parameter has a literal zero point.
        forbidden_pairs: list[tuple[str, str]] = []
        if include_forbidden_pairs:
            req_set = set(required_skills)
            for s in skills:
                for c in s.conflicts:
                    if c in req_set:
                        forbidden_pairs.append((s.skill_id, c))
                for sub in s.substitutes:
                    if sub in req_set:
                        forbidden_pairs.append((s.skill_id, sub))

        # executor: cross-domain → exec_general; single domain → depends
        if len(task_domains) > 1:
            expected_exec = "exec_general"
        elif force_general_executor:
            expected_exec = "exec_general"
        else:
            expected_exec = f"exec_{task_domains[0]}"

        return Task(
            task_id=f"{split}_{idx}",
            domain=task_domains[0],
            query=query,
            required_skills=required_skills,
            forbidden_pairs=tuple(forbidden_pairs),
            expected_executor=expected_exec,
        )

    # Fallback: trivially easy task if all attempts exhausted
    d = rng.choice(DOMAINS)
    return Task(
        task_id=f"{split}_{idx}",
        domain=d,
        query=f"{d} task requiring {_op(d, 0)} {_op(d, 1)} with core procedure",
        required_skills=(f"{d}_c0_1",),
        forbidden_pairs=(),
        expected_executor=f"exec_{d}",
    )


# ── specialised task profiles ──────────────────────────────────────────

def _make_conflict_trap_task(
    rng: random.Random,
    split: str,
    idx: int,
    skills: list[Skill],
    core_by_domain: dict[str, list[str]],
    prereq_map: dict[str, tuple[str, ...]],
    conflicts_map: dict[str, tuple[list[str], list[str]]],
    budget: int = 5,
    trap_targets: list[str] | None = None,
) -> Task:
    """Generate a *conflict-trap* task.

    The task targets a core skill whose prerequisite closure is surrounded
    by decoy skills that **conflict** with it.  Both the core skill and
    the conflict decoys share the same operation tokens and domain, making
    them retrieval-indistinguishable at cold start (quality prior is
    near-zero: core 1.00 vs decoy ~0.98).

    The retriever must learn to avoid the conflict decoys via FCSG's
    ``conflicts_with`` edges.  At cold start, the retriever picks the
    conflict decoy with high probability (~35-50 %), producing a
    ``skill_conflict`` failure that FCSG can learn from.

    When *trap_targets* is provided, the target is sampled from that pool
    (a focused set of ~110 core skills from 2 deep chains per domain).
    This concentrates conflict trap tasks on a small number of skills,
    so FCSG encounters the same conflict edges multiple times and can
    learn them robustly.

    The query is implicit (action phrases only, no op tokens) 85 % of the
    time, removing the op-token coverage signal that would otherwise help
    the retriever distinguish core from decoy.
    """
    MAX_ATTEMPTS = 200

    for _ in range(MAX_ATTEMPTS):
        # Use focused pool if available, else all core skills
        if trap_targets:
            target = rng.choice(trap_targets)
            domain = target.split("_")[0]
        else:
            domain = rng.choice(DOMAINS)
            core_ids = core_by_domain[domain]
            target = rng.choice(core_ids)

        closure = _compute_closure([target], prereq_map)
        if len(closure) < 2 or len(closure) > budget:
            continue

        # Collect ALL conflict skills that clash with anything in closure
        all_conflicts: set[str] = set()
        for sid in closure:
            if sid in conflicts_map:
                all_conflicts.update(conflicts_map[sid][0])

        # Need at least 1 conflict to create a meaningful trap
        if not all_conflicts:
            continue

        task_domains = [domain]

        # 85 % implicit (no op tokens) → maximum retrieval ambiguity
        query = _build_query(closure, task_domains, rng, implicit_rate=0.85)

        required_skills = tuple([t for t in [target] if t in closure])

        # Forbidden pairs: ALL conflict/substitute relationships involving
        # closure skills — documents the full trap landscape
        forbidden_pairs: list[tuple[str, str]] = []
        closure_set = set(closure)
        for s in skills:
            if s.skill_id in closure_set:
                continue
            for c in s.conflicts:
                if c in closure_set:
                    forbidden_pairs.append((s.skill_id, c))
            for sub in s.substitutes:
                if sub in closure_set:
                    forbidden_pairs.append((s.skill_id, sub))

        return Task(
            task_id=f"{split}_{idx}",
            domain=domain,
            query=query,
            required_skills=required_skills,
            forbidden_pairs=tuple(forbidden_pairs),
            expected_executor=f"exec_{domain}",
        )

    # Fallback: standard easy task
    d = rng.choice(DOMAINS)
    return Task(
        task_id=f"{split}_{idx}",
        domain=d,
        query=f"{d} task requiring {_op(d, 0)} {_op(d, 1)} with core procedure",
        required_skills=(f"{d}_c0_1",),
        forbidden_pairs=(),
        expected_executor=f"exec_{d}",
    )


def _make_substitute_ambiguity_task(
    rng: random.Random,
    split: str,
    idx: int,
    skills: list[Skill],
    core_by_domain: dict[str, list[str]],
    prereq_map: dict[str, tuple[str, ...]],
    conflicts_map: dict[str, tuple[list[str], list[str]]],
    budget: int = 5,
    trap_targets: list[str] | None = None,
) -> Task:
    """Generate a *substitute-ambiguity* task.

    The task targets a core skill, but multiple **substitute** decoys
    exist that can fulfil the same operation.  Both the core skill and
    the substitutes share operation tokens and domain.  At cold start,
    the retriever picks the substitute instead of the core skill with
    high probability (~35-50 %), producing a ``redundant_substitute``
    failure.

    The retriever must learn to prefer the canonical core skill via
    FCSG's ``substitutes`` edges and quality signal.

    When *trap_targets* is provided, the target is sampled from that pool
    for concentrated learning signal.

    The query is implicit 80 % of the time.
    """
    MAX_ATTEMPTS = 200

    for _ in range(MAX_ATTEMPTS):
        if trap_targets:
            target = rng.choice(trap_targets)
            domain = target.split("_")[0]
        else:
            domain = rng.choice(DOMAINS)
            core_ids = core_by_domain[domain]
            target = rng.choice(core_ids)

        closure = _compute_closure([target], prereq_map)
        if len(closure) < 2 or len(closure) > budget:
            continue

        # Collect ALL substitute skills for anything in closure
        all_substitutes: set[str] = set()
        for sid in closure:
            if sid in conflicts_map:
                all_substitutes.update(conflicts_map[sid][1])

        # Remove any that are already in the closure (core prereqs)
        all_substitutes -= set(closure)

        if not all_substitutes:
            continue

        task_domains = [domain]

        # 80 % implicit (no op tokens) → high retrieval ambiguity
        query = _build_query(closure, task_domains, rng, implicit_rate=0.80)

        required_skills = tuple([t for t in [target] if t in closure])

        # Forbidden pairs: substitute relationships involving closure
        forbidden_pairs: list[tuple[str, str]] = []
        closure_set = set(closure)
        for s in skills:
            if s.skill_id in closure_set:
                continue
            for sub in s.substitutes:
                if sub in closure_set:
                    forbidden_pairs.append((s.skill_id, sub))
            for c in s.conflicts:
                if c in closure_set:
                    forbidden_pairs.append((s.skill_id, c))

        return Task(
            task_id=f"{split}_{idx}",
            domain=domain,
            query=query,
            required_skills=required_skills,
            forbidden_pairs=tuple(forbidden_pairs),
            expected_executor=f"exec_{domain}",
        )

    # Fallback
    d = rng.choice(DOMAINS)
    return Task(
        task_id=f"{split}_{idx}",
        domain=d,
        query=f"{d} task requiring {_op(d, 0)} {_op(d, 1)} with core procedure",
        required_skills=(f"{d}_c0_1",),
        forbidden_pairs=(),
        expected_executor=f"exec_{d}",
    )


def _make_hard_mixed_task(
    rng: random.Random,
    split: str,
    idx: int,
    skills: list[Skill],
    core_by_domain: dict[str, list[str]],
    prereq_map: dict[str, tuple[str, ...]],
    conflicts_map: dict[str, tuple[list[str], list[str]]],
    budget: int = 5,
    trap_targets: list[str] | None = None,
) -> Task:
    """Generate a *hard-mixed* task with both conflict AND substitute traps.

    Uses a deep chain position (pos 3-4) whose closure spans 4-5 skills.
    With a large closure, there are more opportunities for both conflict
    and substitute decoys to lurk near required skills.

    This tests whether FCSG can learn and apply BOTH conflict and
    substitute edges simultaneously.

    When *trap_targets* is provided, the target is sampled from that pool.
    """
    MAX_ATTEMPTS = 200

    for _ in range(MAX_ATTEMPTS):
        if trap_targets:
            target = rng.choice(trap_targets)
            domain = target.split("_")[0]
        else:
            domain = rng.choice(DOMAINS)
            pos = rng.choice([3, 4])
            target = f"{domain}_c0_{pos}"

        closure = _compute_closure([target], prereq_map)
        if len(closure) < 3 or len(closure) > budget:
            continue

        # Check for both conflicts and substitutes
        has_conflict = False
        has_substitute = False
        for sid in closure:
            if sid in conflicts_map:
                if conflicts_map[sid][0]:
                    has_conflict = True
                if conflicts_map[sid][1]:
                    has_substitute = True

        if not (has_conflict and has_substitute):
            continue

        task_domains = [domain]
        query = _build_query(closure, task_domains, rng, implicit_rate=0.75)

        required_skills = (target,)

        forbidden_pairs: list[tuple[str, str]] = []
        closure_set = set(closure)
        for s in skills:
            if s.skill_id in closure_set:
                continue
            for c in s.conflicts:
                if c in closure_set:
                    forbidden_pairs.append((s.skill_id, c))
            for sub in s.substitutes:
                if sub in closure_set:
                    forbidden_pairs.append((s.skill_id, sub))

        return Task(
            task_id=f"{split}_{idx}",
            domain=domain,
            query=query,
            required_skills=required_skills,
            forbidden_pairs=tuple(forbidden_pairs),
            expected_executor=f"exec_{domain}",
        )

    # Fallback
    d = rng.choice(DOMAINS)
    return Task(
        task_id=f"{split}_{idx}",
        domain=d,
        query=f"{d} task requiring {_op(d, 0)} {_op(d, 1)} with core procedure",
        required_skills=(f"{d}_c0_1",),
        forbidden_pairs=(),
        expected_executor=f"exec_{d}",
    )


def _make_exec_challenge_task(
    rng: random.Random,
    split: str,
    idx: int,
    skills: list[Skill],
    core_by_domain: dict[str, list[str]],
    prereq_map: dict[str, tuple[str, ...]],
    budget: int = 5,
    include_forbidden_pairs: bool = True,
) -> Task:
    """Generate an *executor-challenge* task.

    A single-domain task whose ``expected_executor`` is deliberately set
    to ``exec_general`` instead of the domain-specific executor.  This
    tests whether the retriever can learn the correct executor assignment
    via FCSG's executor-mismatch diagnosis.

    At cold start, the retriever defaults to ``exec_{domain}`` (the
    domain-specific executor), producing an ``executor_mismatch`` failure.
    """
    MAX_ATTEMPTS = 120

    for _ in range(MAX_ATTEMPTS):
        d = rng.choice(DOMAINS)
        pos = rng.choice([1, 2, 3])
        chain = rng.choice([0, 1, 3])
        if chain == 3:
            target_idx = _chain_start(3) + min(pos, 3)
        else:
            target_idx = min(pos, 4)
        target = f"{d}_c{chain}_{target_idx}"

        closure = _compute_closure([target], prereq_map)
        if len(closure) < 2 or len(closure) > budget:
            continue

        task_domains = [d]
        query = _build_query(closure, task_domains, rng, implicit_rate=0.40)

        forbidden_pairs: list[tuple[str, str]] = []
        if include_forbidden_pairs:
            req_set = {target}
            for s in skills:
                for c in s.conflicts:
                    if c in req_set:
                        forbidden_pairs.append((s.skill_id, c))
                for sub in s.substitutes:
                    if sub in req_set:
                        forbidden_pairs.append((s.skill_id, sub))

        return Task(
            task_id=f"{split}_{idx}",
            domain=d,
            query=query,
            required_skills=(target,),
            forbidden_pairs=tuple(forbidden_pairs),
            expected_executor="exec_general",   # KEY: deliberately wrong executor
        )

    d = rng.choice(DOMAINS)
    return Task(
        task_id=f"{split}_{idx}",
        domain=d,
        query=f"{d} task requiring {_op(d, 0)} {_op(d, 1)} with core procedure",
        required_skills=(f"{d}_c0_1",),
        forbidden_pairs=(),
        expected_executor=f"exec_{d}",
    )


# ── task generation orchestrator ───────────────────────────────────────

def _generate_tasks(
    rng: random.Random,
    split: str,
    n: int,
    skills: list[Skill],
    core_by_domain: dict[str, list[str]],
    prereq_map: dict[str, tuple[str, ...]],
    relational_task_share: float | None = None,
    generic_relational_hazards: str = "include",
) -> list[Task]:
    """Generate *n* tasks with a multi-profile distribution.

    The distribution is designed so that **all five failure modes** occur
    at meaningful frequencies:

    ==================  ======  ==========================================
    Profile             Weight  Primary failure mode(s)
    ==================  ======  ==========================================
    easy                0.20    missing_prerequisite
    easy_cross          0.03    missing_prerequisite, executor_mismatch
    medium_same         0.10    missing_prerequisite
    medium_cross        0.07    missing_prerequisite, executor_mismatch
    hard_same           0.06    missing_prerequisite
    hard_cross          0.05    missing_prerequisite, executor_mismatch
    conflict_trap       0.20    skill_conflict ★
    substitute_ambiguity 0.20   redundant_substitute ★
    hard_mixed          0.04    skill_conflict + redundant_substitute
    exec_challenge      0.05    executor_mismatch ★
    ==================  ======  ==========================================

    Cross-domain profiles (easy_cross + medium_cross + hard_cross)
    account for ~15 % of tasks, close to the original benchmark rate.
    Combined with exec_challenge tasks (5 %), the effective general-
    executor rate is ~20 %.

    Conflict-heavy profiles (conflict_trap + substitute_ambiguity +
    hard_mixed) account for ~44 % of tasks, ensuring rich learning signal
    for FCSG's failure-conditioned edges.  Targets for conflict-heavy
    profiles are drawn from a **focused pool** of ~110 core skills (from
    2 deep chains per domain) so that each target appears in multiple trap
    tasks, giving FCSG repeated failure signal on the same skill pairs.
    """
    conflicts_map = _build_conflicts_map(skills)
    if generic_relational_hazards not in {"include", "exclude"}:
        raise ValueError(
            "generic_relational_hazards must be 'include' or 'exclude'; "
            f"got {generic_relational_hazards!r}"
        )
    include_generic_pairs = generic_relational_hazards == "include"

    # ── Focused target pool for conflict/substitute tasks ──────────────
    # Select core skills from chains 0 and 1 (deep chains, 10 skills per
    # domain = 110 total) so each target is hit by ~5 conflict/substitute
    # tasks per split.  This ensures FCSG encounters the same conflict
    # edges multiple times and can learn them robustly.
    trap_targets: list[str] = []
    for domain in DOMAINS:
        for chain_id in [0, 1]:
            start = _chain_start(chain_id)
            length = dict(CHAIN_STRUCTURE)[chain_id]
            for pos in range(length):
                trap_targets.append(f"{domain}_c{chain_id}_{start + pos}")
    # trap_targets has ~110 skills; conflict_trap and substitute_ambiguity
    # sample from this pool instead of all 231 core skills.

    profiles: list[tuple[str, float]] = [
        ("easy",                 0.20),
        ("easy_cross",           0.03),
        ("medium_same",          0.10),
        ("medium_cross",         0.07),
        ("hard_same",            0.06),
        ("hard_cross",           0.05),
        ("conflict_trap",        0.20),
        ("substitute_ambiguity", 0.20),
        ("hard_mixed",           0.04),
        ("exec_challenge",       0.05),
    ]
    if relational_task_share is not None:
        if not 0.0 <= relational_task_share <= 0.95:
            raise ValueError(
                "relational_task_share must lie in [0.0, 0.95]; "
                f"got {relational_task_share}"
            )
        # Keep executor-challenge mass fixed at 0.05. Allocate the requested
        # relational mass in the historical conflict:substitute:mixed ratio
        # 20:20:4, and preserve the relative weights of the six
        # prerequisite-oriented profiles in the remaining mass. At r=0.44
        # this is numerically identical to the historical distribution.
        prerequisite_profiles = profiles[:6]
        prerequisite_total = sum(weight for _, weight in prerequisite_profiles)
        prerequisite_scale = (
            0.95 - relational_task_share
        ) / prerequisite_total
        profiles = [
            (name, weight * prerequisite_scale)
            for name, weight in prerequisite_profiles
        ] + [
            ("conflict_trap", relational_task_share * (20.0 / 44.0)),
            ("substitute_ambiguity", relational_task_share * (20.0 / 44.0)),
            ("hard_mixed", relational_task_share * (4.0 / 44.0)),
            ("exec_challenge", 0.05),
        ]

    # Sanity check: weights must sum to ~1.0
    total_weight = sum(w for _, w in profiles)
    assert abs(total_weight - 1.0) < 0.02, (
        f"Profile weights sum to {total_weight}, expected ~1.0"
    )

    tasks: list[Task] = []
    for i in range(n):
        roll = rng.random()
        cumulative = 0.0
        chosen = "easy"
        for prof, weight in profiles:
            cumulative += weight
            if roll < cumulative:
                chosen = prof
                break

        if chosen == "conflict_trap":
            tasks.append(_make_conflict_trap_task(
                rng, split, i, skills, core_by_domain, prereq_map,
                conflicts_map, trap_targets=trap_targets,
            ))
        elif chosen == "substitute_ambiguity":
            tasks.append(_make_substitute_ambiguity_task(
                rng, split, i, skills, core_by_domain, prereq_map,
                conflicts_map, trap_targets=trap_targets,
            ))
        elif chosen == "hard_mixed":
            tasks.append(_make_hard_mixed_task(
                rng, split, i, skills, core_by_domain, prereq_map,
                conflicts_map, trap_targets=trap_targets,
            ))
        elif chosen == "exec_challenge":
            tasks.append(_make_exec_challenge_task(
                rng, split, i, skills, core_by_domain, prereq_map,
                include_forbidden_pairs=include_generic_pairs,
            ))
        else:
            tasks.append(_make_task(
                rng, split, i, skills, core_by_domain, prereq_map, chosen,
                include_forbidden_pairs=include_generic_pairs,
            ))

    rng.shuffle(tasks)
    return tasks


# ── public API ──────────────────────────────────────────────────────────

def build_synthetic_benchmark(
    library_size: int = 500,
    tasks_per_split: int = 240,
    seed: int = 0,
    conflict_rate: float = 0.50,
    substitute_rate: float = 0.50,
    # --- optional parameters (backward-compatible) ---
    num_domains: int | None = None,
    cross_domain_task_rate: float | None = None,
    noise_multiplier: float = 1.0,
    max_chain_depth: int | None = None,
    implicit_query_rate: float = 0.30,
    predicate_noise: float = 0.30,
    relational_task_share: float | None = None,
    generic_relational_hazards: str = "include",
) -> SyntheticBenchmark:
    """Build a synthetic benchmark for failure-conditioned learning.

    Parameters
    ----------
    library_size : int
        Total number of skills in the library.  500 recommended for the
        11-domain default.  Smaller values (< 300) give weaker
        discrimination between methods.
    tasks_per_split : int
        Number of tasks in each of the train / test splits.
    seed : int
        Random seed for reproducibility.
    conflict_rate, substitute_rate : float
        Control the ratio of conflict vs. substitute edges per decoy.
        Defaults raised to 0.50 each (was 0.25/0.30) so that nearly all
        decoys carry conflict and substitute edges.  These parameters are
        also swept by ``run_sweep.py``; the new task profiles ensure the
        sweep produces meaningfully different results.
    num_domains, cross_domain_task_rate, noise_multiplier,
    max_chain_depth :
        Reserved for future extensions (currently unused / ignored).
    implicit_query_rate : float
        Fraction of STANDARD tasks whose query does NOT directly mention
        op-tokens (range 0-1, default 0.30).  Conflict-trap and
        substitute-ambiguity tasks use their own higher implicit rates
        (0.85 and 0.80 respectively).
    predicate_noise : float
        Typed-interface layer (review Q7): probability that a skill's
        consumer-side (precondition) surface rendering deviates from the
        producer-side rendering within the same namespace (one style
        dimension re-rolled).  Deterministic given ``seed``.  Does NOT
        affect library/task generation (private RNG streams only).
    relational_task_share : float or None
        Optional total probability mass for the conflict-trap,
        substitute-ambiguity, and hard-mixed task profiles. ``None`` keeps
        the exact historical weights (total 0.44). When specified,
        executor-challenge remains 0.05 and the prerequisite-oriented
        profiles preserve their historical relative proportions.
    generic_relational_hazards : {"include", "exclude"}
        ``include`` preserves the historical generator, in which ordinary
        prerequisite and executor tasks also list decoys of required skills
        as forbidden pairs. ``exclude`` reserves forbidden pairs for the
        dedicated conflict, substitute, and mixed profiles. The latter makes
        ``relational_task_share=0`` a literal no-relational-hazard condition.
    """
    rng = random.Random(seed)

    # -- executors (one per domain + generalist) ---------------------------
    executors = [
        Executor(f"exec_{d}", f"{d.title()} specialist", (d,))
        for d in DOMAINS
    ]
    executors.append(Executor("exec_general", "Generalist", tuple(DOMAINS)))

    # -- skill library -----------------------------------------------------
    namer = _PredicateNamer(seed=seed, noise_level=predicate_noise)
    skills, core_by_domain, prereq_map, predicate_gt = _build_skill_library(
        rng, library_size, conflict_rate, substitute_rate, namer,
    )

    # -- tasks -------------------------------------------------------------
    train_tasks = _generate_tasks(
        rng, "train", tasks_per_split, skills, core_by_domain, prereq_map,
        relational_task_share=relational_task_share,
        generic_relational_hazards=generic_relational_hazards,
    )
    test_tasks = _generate_tasks(
        rng, "test", tasks_per_split, skills, core_by_domain, prereq_map,
        relational_task_share=relational_task_share,
        generic_relational_hazards=generic_relational_hazards,
    )

    return SyntheticBenchmark(
        skills, executors, train_tasks, test_tasks, predicate_gt,
    )
