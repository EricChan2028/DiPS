from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Skill:
    skill_id: str
    name: str
    domain: str
    keywords: tuple[str, ...]
    prerequisites: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    substitutes: tuple[str, ...] = ()
    preferred_executor: str | None = None
    quality: float = 1.0
    # Typed interface (review Q7): surface-form predicate names as declared
    # by the skill's agent namespace.  Preconditions are derived from the
    # skill's prerequisites (one predicate per prerequisite's op effect),
    # the postcondition from the skill's own op effect.  Empty for
    # benchmarks that do not emit typed interfaces (e.g. ALFWorld).
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Executor:
    executor_id: str
    name: str
    domains: tuple[str, ...]


@dataclass(frozen=True)
class Task:
    task_id: str
    domain: str
    query: str
    required_skills: tuple[str, ...]
    forbidden_pairs: tuple[tuple[str, str], ...] = ()
    expected_executor: str | None = None
    template: str = ""          # ALFWorld task template (e.g., "simple_put")
    # Typed interface (review Q7): surface-form predicates that hold in the
    # task's initial state.  The synthetic generator currently emits none
    # (chain-root skills have empty precondition sets, so compositions can
    # bootstrap without initial predicates); the field gives the type gate a
    # well-defined "initial state" term.
    initial_predicates: tuple[str, ...] = ()


@dataclass
class ExecutionTrace:
    method: str
    round_idx: int
    task_id: str
    selected_skills: list[str]
    assignments: dict[str, str]
    success: bool
    failure_type: str | None
    failure_detail: dict[str, Any] = field(default_factory=dict)
    reward: float = 0.0
    token_cost: int = 0
    template: str = ""          # ALFWorld task template (populated for ALFWorld experiments)


@dataclass(frozen=True)
class Diagnosis:
    failure_type: str
    source_skill: str | None = None
    target_skill: str | None = None
    executor_id: str | None = None
    reason: str = ""