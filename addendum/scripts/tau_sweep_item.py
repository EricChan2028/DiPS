"""Run one Stage-II work item for the post hoc threshold sweep (camera-ready).

The frozen source in the extracted supplement is NOT modified. Readers are added
by wrapping SkillGraph.contextual_relation_weight and build_retriever at import
time, exactly as in scope_factorial_item.py and scope_nomem_item.py:

  eligible_raw_sum      gate on  (J >= .50), discount off: sum_h 1{J>=.5} n_h
  global_weighted_sum   gate off,            discount on : sum_h J(x,h) n_h
  zero                  never activates a relation (no-memory reference)

The threshold variants only change retriever.evidence_threshold, which
run_experiment copies into graph.negative_evidence_threshold before the first
round. The contextual writer never reads that value (graph.py,
_update_contextual_negative_evidence), so the writer stays fixed and only the
reader's activation rule changes. The value used is logged per method in
context_policy_manifest.json.

Usage: python tau_sweep_item.py <supp_root> <run_experiment args...>
"""
from __future__ import annotations

import sys
from pathlib import Path

SUPP = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SUPP / "src"))

import evo_skill_graph.graph as G  # noqa: E402
import evo_skill_graph.retrievers as R  # noqa: E402
import evo_skill_graph.run_experiment as RE  # noqa: E402

# name -> (base frozen policy, pooling mode or None to keep the base mode, threshold)
NEW_METHODS = {
    "fcsg_ctx_global_t3_safe": ("fcsg_ctx_global_t2_safe", None, 3),
    "fcsg_ctx_global_t4_safe": ("fcsg_ctx_global_t2_safe", None, 4),
    "fcsg_ctx_eligraw_t2_s50_safe": ("fcsg_ctx_top3_t2_s50_safe", "eligible_raw_sum", 2),
    "fcsg_ctx_eligraw_t3_s50_safe": ("fcsg_ctx_top3_t2_s50_safe", "eligible_raw_sum", 3),
    "fcsg_ctx_eligraw_t4_s50_safe": ("fcsg_ctx_top3_t2_s50_safe", "eligible_raw_sum", 4),
    "fcsg_ctx_globalw_t2_safe": ("fcsg_ctx_top3_t2_s50_safe", "global_weighted_sum", 2),
    "fcsg_ctx_nomem_safe": ("fcsg_ctx_top3_t2_s50_safe", "zero", 2),
}
NEW_MODES = {"eligible_raw_sum", "global_weighted_sum", "zero"}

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
        if mode == "eligible_raw_sum":
            if sim >= self.context_similarity_threshold:
                total += evidence
        else:  # global_weighted_sum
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
        base, mode, tau = NEW_METHODS[name]
        retriever = _orig_build(base, budget, hyperparams=hyperparams)
        if mode is not None:
            retriever.context_pooling_mode = mode
        retriever.evidence_threshold = tau
        return retriever
    return _orig_build(name, budget, hyperparams=hyperparams)


R.build_retriever = _build
RE.build_retriever = _build
RE.ADAPTIVE_METHODS.update(NEW_METHODS.keys())

if __name__ == "__main__":
    sys.argv = ["evo_skill_graph.run_experiment", *sys.argv[2:]]
    RE.main()
