"""Run one Stage-II work item with three extra post hoc readers.

The frozen source in the extracted supplement is NOT modified. New readers are
added by wrapping SkillGraph.contextual_relation_weight at import time:

  eligible_raw_sum      gate on  (J >= .50), discount off: sum_h 1{J>=.5} n_h
  global_weighted_sum   gate off,            discount on : sum_h J(x,h) n_h
  eligible_weighted_sum gate on,             discount on, no top-k cap

Usage: python scope_factorial_item.py <supp_root> <run_experiment args...>
"""
from __future__ import annotations

import sys
from pathlib import Path

SUPP = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SUPP / "src"))

import evo_skill_graph.graph as G  # noqa: E402
import evo_skill_graph.retrievers as R  # noqa: E402
import evo_skill_graph.run_experiment as RE  # noqa: E402

NEW_METHODS = {
    "fcsg_ctx_eligraw_t2_s50_safe": "eligible_raw_sum",
    "fcsg_ctx_globalw_t2_safe": "global_weighted_sum",
    "fcsg_ctx_eligw_t2_s50_safe": "eligible_weighted_sum",
    "fcsg_ctx_nomem_safe": "zero",
}
NEW_MODES = set(NEW_METHODS.values())

_orig_weight = G.SkillGraph.contextual_relation_weight
_orig_validate = G.SkillGraph._validate_context_policy


def _weight(self, source, target, edge_type, context):
    mode = self.context_pooling_mode
    if mode not in NEW_MODES:
        return _orig_weight(self, source, target, edge_type, context)
    if mode == "zero":
        return 0.0
    total = 0.0
    for stored in self._relation_contexts(
        source, target, edge_type, positive=False
    ):
        evidence = self.contextual_negative_evidence[
            (edge_type, source, target, stored)
        ]
        sim = self._context_similarity(context, stored)
        eligible = sim >= self.context_similarity_threshold
        if mode == "eligible_raw_sum":
            if eligible:
                total += evidence
        elif mode == "global_weighted_sum":
            total += sim * evidence
        else:  # eligible_weighted_sum
            if eligible:
                total += sim * evidence
    return total


def _validate(self):
    mode = self.context_pooling_mode
    if mode in NEW_MODES:
        self.context_pooling_mode = "topk_sum"
        try:
            _orig_validate(self)
        finally:
            self.context_pooling_mode = mode
        return None
    return _orig_validate(self)


G.SkillGraph.contextual_relation_weight = _weight
G.SkillGraph._validate_context_policy = _validate

_orig_build = R.build_retriever


def _build(name, budget, hyperparams=None):
    if name in NEW_METHODS:
        retriever = _orig_build(
            "fcsg_ctx_top3_t2_s50_safe", budget, hyperparams=hyperparams
        )
        retriever.context_pooling_mode = NEW_METHODS[name]
        return retriever
    return _orig_build(name, budget, hyperparams=hyperparams)


R.build_retriever = _build
RE.build_retriever = _build
RE.ADAPTIVE_METHODS.update(NEW_METHODS)

if __name__ == "__main__":
    sys.argv = ["evo_skill_graph.run_experiment", *sys.argv[2:]]
    RE.main()

