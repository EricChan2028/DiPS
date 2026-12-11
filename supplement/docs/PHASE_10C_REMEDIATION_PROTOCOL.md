# Phase 10C — Frozen Review-Remediation Protocol

**Date:** 2026-07-26  
**Status:** scientific design unchanged; runtime lock superseded by v2 before
registered-seed efficacy-outcome inspection  
**Machine-readable source:** `configs/phase10_remediation_v2.json`  
**Relock record:** `docs/PHASE_10D_RUNTIME_REPAIR_AND_RELOCK.md`

## Purpose

This is a new prospective extension prompted by the 5.8/10 mock review. It
does not modify the Phase-7 registered family. The target is an
8/10-quality evidentiary package, not a guaranteed external score.

## Run matrix

Twenty-one untouched seeds are crossed with five conditions:

- clean relational shares 0.20, 0.44, and 0.60;
- share 0.44 with 10% culprit-attribution corruption;
- share 0.44 with 20% culprit-attribution corruption.

Seeds:

```text
1009 1013 1019 1021 1031 1033 1039
1049 1051 1061 1063 1069 1087 1091
1093 1097 1103 1109 1117 1123 1129
```

No corresponding seed directory existed under `runs/` when the protocol was
locked. The complete matrix contains 105 work items. Each item runs all seven
registered methods on identical held-out task IDs with isolated method RNGs:

- H6 global-safe;
- H7 max-safe;
- H8 top-3-safe;
- H9 top-3-bypass;
- H10 empirical-Bayes-safe;
- H11 empirical-Bayes-hybrid-safe;
- unchanged H0 as a composite continuity reference.

The benchmark remains 300 skills, 240 tasks/split, ten rounds, 80 online plus
120 held-out calls per round, budget five, conflict 0.30, substitute 0.35,
profile-only relational hazards, and `PYTHONHASHSEED=0`.

## Primary decision

For each seed, final-round completion is averaged equally across the three
clean shares.

The H8 adaptive-rescue claim passes only when both are true:

1. H8 top-3-safe exceeds H7 max-safe by a one-sided paired test at 0.05 and
   the observed mean gain is at least 0.5 percentage points.
2. H8 top-3-safe is non-inferior to H6 global-safe under a -1 percentage
   point margin by a one-sided paired test at 0.05.

This is one prospectively selected candidate with an intersection-union
decision, not a winner chosen among variants after outcomes.

## Secondary evidence

The frozen analysis also reports:

- H7 vs H6 as the clean scope-only contrast;
- H8 vs H9 as the prospective relation-bypass contrast;
- relational-failure improvement jointly with a +0.5-point missing-failure
  safety margin;
- H10 vs H8, H11 vs H10, and H11 vs H7 with Holm correction;
- H8-vs-H7 robustness at 0%, 10%, and 20% attribution noise, including
  non-inferiority of advantage degradation to -1 point;
- completion, conflict-plus-substitute, and missing-skill Pareto tables.

Every contrast, confidence interval, bootstrap interval, paired effect size,
and Wilcoxon corroboration is reported whether favorable or not.

## Outcome-blind sequence

1. Execute all 105 work items without reading partial efficacy metrics.
2. Require `scripts/audit_phase10_remediation.py` to pass 105/105 work items,
   exact configs, shared task manifests, trace counts, credential scans,
   context-policy manifests, attribution counters, and frozen hashes.
3. Require `scripts/analyze_phase10_replay.py` to reconstruct every graph's
   raw active/pending context signature counts exactly.
4. Only then execute `scripts/analyze_phase10_remediation.py`.
5. Preserve and report failed gates, nulls, and adverse safety trade-offs.

No threshold, \(K\), similarity gate, prior, cost, representation, seed,
noise rate, endpoint, margin, or favorable subset may change after outcome
access.

## Interpretation boundary

The replay's max/top-3/global coverage values are memory-state diagnostics,
not counterfactual completion. “Bypass-exposed” is descriptive. Only the
prospective H8-vs-H9 trajectory contrast supports a claim about enforcing
relations during scheduled exploration.

Attribution noise preserves the true relation type and protected target and
changes only the alleged culprit when another selected skill is available.
It is controlled stress testing, not a model of every real diagnosis error.

The study is still synthetic. A standard interactive benchmark remains an
external-validity limitation and will not be claimed unless faithfully run.
