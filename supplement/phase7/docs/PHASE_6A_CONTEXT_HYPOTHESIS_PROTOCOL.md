# Phase 6A — Context-Conditioned Relation Hypothesis

**Date:** 2026-07-26  
**Status:** preregistered before implementation or execution  
**Machine-readable authority:** `configs/phase6_context_candidates_v1.json`

## Why this is a new research iteration

Phase 5 is closed with no selected v2 candidate. Its failure is not being
reinterpreted. The evidence instead exposes a different hypothesis: the
benchmark relation is task-scoped while every tested memory represents it as
global. Phase 6 tests relation *scope*, not another weight or evidence
threshold for the rejected global model.

To separate iteration from confirmation, Phase 6 uses new development seeds
211, 223, 227, 229, 233, 239, and 241. The original final seeds 101–199
remain forbidden.

## Formal target

Consider one skill pair and two observable contexts. If composing the pair is
harmful in one context but necessary or benign in the other, a
context-agnostic binary avoidance decision must make at least one error: it
either permits the harmful composition or suppresses the benign/required
one. If the contexts are separable, a context-conditioned decision can avoid
both. Phase 6 will formalize this elementary lower bound and test whether the
observable query is sufficiently informative in practice.

## Public context only

The memory context is a deterministic token set built from `task.domain` and
`task.query`. Fixed boilerplate is removed, the domain is retained, and an
explicit/implicit operation marker is added. The method cannot inspect task
IDs, required skills, forbidden pairs, expected executors, canonical
predicate mappings, or held-out outcomes.

Each attributed conflict/substitute observation is stored with its exact
context signature. At retrieval, only stored signatures above the registered
Jaccard threshold contribute; the maximum similarity-weighted evidence must
reach the registered count threshold. Activated relations remain directed
and composition-local, with protected-target replacement and complete
prerequisite closures.

## Registered comparison

Three context candidates vary only evidence and similarity thresholds:

- H3: threshold 1, Jaccard .50;
- H4: threshold 2, Jaccard .50;
- H5: threshold 2, Jaccard .75.

They are compared with global legacy FCSG (H0), SkillDAG+ (H1), and the
source-directed global threshold-2 control (H2). The primary score is equal
weight over relational shares .20, .44, and .60 on seven new development
seeds.

Eligibility requires all of:

1. exact H3–H5 equality at the literal zero-hazard boundary;
2. share-.44 direct relational failure no more than 0.5 points above H0;
3. share-.44 missing-skill failure at least 1 point below H0;
4. higher three-share mean completion than both H0 and H1; and
5. complete information-boundary and matched-task audits.

Only eligible candidates may enter one robustness/noise tie-break pass. If
none is eligible, optimization stops and the manuscript becomes a negative
study.

## Pre-change snapshot

- `graph.py`: `007029A0145CF0EC7486261C7235FEB2586CA896E799B922FBD5658251B257FB`
- `retrievers.py`: `7D10FA7B05E08640C1600AEB21226D94D0C51ACB5067A64DFD44DE6272CF5847`
- `run_experiment.py`: `9CDFC67F343541B95676F90EB3F2EBB7AA560F7A317C3B050F06ABB445DA6207`
- `test_phase4_protocol.py`: `3658C307E7614A93512E6058C0B13BD758FF878081192074BFA77E027ABD2C76`

## Literature boundary

The full search record is
`docs/research/CONTEXTUAL_RELATION_MEMORY_2026.md`. SAMem, MCMA,
query-conditioned SkillGraph, and CADMAS-CTX prohibit a broad
“first context-aware memory” claim. The narrower relation-scope question is
not occupied by the sources found: none learns contextual
conflict/substitute edges between fixed reusable skills from attributed
execution failures.

