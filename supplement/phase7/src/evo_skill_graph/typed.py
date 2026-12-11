"""Typed-interface layer (review Q7): subtype check and epsilon-tolerant
cross-agent predicate unification.

Skills declare *surface-form* predicate names (``Skill.preconditions`` /
``Skill.postconditions``).  Different agents (namespaces) may render the same
underlying predicate with different surface forms, so an exact-match subtype
check is too brittle.  This module provides:

* ``subtype(required, available)`` — the exact subtype check, written
  ``sqsubseteq`` in the paper: an interface is a subtype of an available
  state iff its required predicate set is INCLUDED in the available set
  (predicate-set inclusion).
* ``subtype_eps(required, available, eps)`` — the epsilon-tolerant relaxation
  ``sqsubseteq_eps``: every required predicate must have SOME available
  predicate whose deterministic normalized lexical similarity is
  ``>= 1 - eps``.  With ``eps = 0`` this degenerates to exact inclusion
  (similarity 1.0 is only attained by identical normalized forms).

Everything here is a pure, deterministic function of its string arguments:
no randomness, no global state (besides a bounded memo cache), no access to
any benchmark ground truth.  The ground-truth surface->canonical mapping
lives on the benchmark object and is read ONLY by the evaluation script
``scripts/run_predicate_unification.py`` — never by this module or by any
retriever.

Similarity design (deterministic normalized lexical similarity)
---------------------------------------------------------------
``predicate_similarity(a, b)`` in [0, 1]:

1. Tokenize both names: split camelCase, lowercase, extract alphabetic and
   numeric token runs.  Numeric tokens are normalized by integer value
   ("03" -> "3") — a generic formatting normalization.
2. ``digit_j``   = Jaccard similarity of the numeric token sets
   (1.0 when both are empty).  Numeric tokens are treated as strong
   identity carriers (index/argument mismatches almost always denote
   different predicates), so the final score is GATED by ``digit_j``.
3. ``alpha_j``   = Jaccard similarity of the alphabetic token sets.
4. ``char_r``    = difflib.SequenceMatcher ratio over the sorted-token
   canonical strings (sorting makes the comparison order-invariant, so
   template reorderings like ``verb_dom_idx`` vs ``dom_idx_verb`` do not
   spuriously lower similarity).  Inputs are far below SequenceMatcher's
   200-char autojunk threshold, so the ratio is fully deterministic.
5. ``similarity = digit_j * (0.5 * alpha_j + 0.5 * char_r)``.

Identical strings score exactly 1.0; the function is symmetric.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")


def predicate_tokens(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(alpha_tokens, digit_tokens)``, both sorted.

    Alphabetic tokens are lowercased (camelCase boundaries become splits);
    numeric tokens are normalized by integer value ("03" -> "3", "" never
    occurs).  Sorting makes downstream comparisons order-invariant.
    """
    s = _CAMEL_BOUNDARY_RE.sub("_", name).lower()
    alphas: list[str] = []
    digits: list[str] = []
    for tok in _TOKEN_RE.findall(s):
        if tok.isdigit():
            digits.append(str(int(tok)))
        else:
            alphas.append(tok)
    return tuple(sorted(alphas)), tuple(sorted(digits))


def _jaccard(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@lru_cache(maxsize=1 << 16)
def _similarity_cached(a: str, b: str) -> float:
    alpha_a, dig_a = predicate_tokens(a)
    alpha_b, dig_b = predicate_tokens(b)
    digit_j = _jaccard(dig_a, dig_b)
    if digit_j == 0.0:
        return 0.0
    alpha_j = _jaccard(alpha_a, alpha_b)
    canon_a = "_".join(alpha_a + dig_a)
    canon_b = "_".join(alpha_b + dig_b)
    char_r = SequenceMatcher(None, canon_a, canon_b).ratio()
    return digit_j * (0.5 * alpha_j + 0.5 * char_r)


def predicate_similarity(a: str, b: str) -> float:
    """Deterministic normalized lexical similarity in [0, 1] (symmetric)."""
    if a == b:
        return 1.0
    # Canonical argument order -> one cache entry per unordered pair.
    if a > b:
        a, b = b, a
    return _similarity_cached(a, b)


def predicates_unify(a: str, b: str, eps: float) -> bool:
    """Atom-level sqsubseteq_eps: two surface predicates unify iff
    ``predicate_similarity(a, b) >= 1 - eps``."""
    return predicate_similarity(a, b) >= 1.0 - eps


def subtype(required, available) -> bool:
    """Exact subtype check (sqsubseteq): predicate-set inclusion.

    ``required sqsubseteq available`` iff every required predicate appears
    verbatim in the available set.
    """
    return set(required) <= set(available)


def unsatisfied_preconditions(required, available, eps: float) -> list[str]:
    """Required predicates with NO eps-unifiable partner in ``available``.

    Returns them in the input order of ``required`` (deterministic).
    An empty return value means ``required sqsubseteq_eps available``.
    """
    avail = list(available)
    out: list[str] = []
    for req in required:
        if not any(predicates_unify(req, a, eps) for a in avail):
            out.append(req)
    return out


def subtype_eps(required, available, eps: float) -> bool:
    """Epsilon-tolerant subtype check (sqsubseteq_eps): every required
    predicate has some available predicate within lexical distance eps."""
    return not unsatisfied_preconditions(required, available, eps)
