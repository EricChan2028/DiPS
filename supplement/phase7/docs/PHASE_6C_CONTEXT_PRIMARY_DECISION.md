# Phase 6C — Context Primary Results and Stop Decision

**Date:** 2026-07-26  
**Status:** closed; all context candidates rejected  
**Preregistered authority:** `configs/phase6_context_candidates_v1.json`  
**Machine-readable decision:** `configs/phase6_decision_v1.json`

## Outcome first

No context-conditioned candidate satisfies all five preregistered gates.
Phase 6 therefore ends without a selected mechanism. The conditional
six-share and diagnosis-noise passes will not be run, and no additional
threshold may be tuned on the Phase 6 development seeds.

The correct next step is the registered stop-rule outcome: redesign the paper
as a negative relation-scope study. The 21 final seeds remain sealed.

## Blind execution and audit workflow

The primary sweep used seven new development seeds
\(211,223,227,229,233,239,241\), three relational shares
\(.20,.44,.60\), six frozen methods, ten rounds, 80 online tasks per round,
and 120 shared held-out tasks per round. Generic relational hazards were
excluded, held-out items were shared within seed/round, method randomness was
isolated, and `PYTHONHASHSEED=0`.

The sequence was:

1. run all 21 share-seed work items without reading partial outcomes;
2. audit exact configuration, method and seed registries, 1,260 metric rows,
   151,200 held-out manifest rows, 100,800 training traces, shared held-out
   task IDs, and credential exclusion;
3. run a separate seven-seed zero-hazard boundary;
4. verify exact equality of online traces, held-out manifests, and online and
   held-out metric trajectories across H3–H5;
5. only then compute final-round outcomes and apply the locked gates.

The primary audit passed 21/21 items with zero errors. The zero boundary
passed all seven seeds with no trace or metric difference.

Authoritative artifacts:

- `runs/phase6_context_primary/context_audit.json`
- `runs/phase6_context_zero/zero_invariance.json`
- `runs/phase6_context_primary/primary_analysis.json`
- `runs/phase6_context_primary/primary_analysis.md`
- `runs/phase6_context_primary/regime_map.csv`
- `runs/phase6_context_primary/regime_diagnostics.csv`
- `runs/phase6_context_primary/regime_contrasts.csv`

## Primary results

Completion below is the equal-weight mean over shares .20, .44, and .60.
Relation and missing-skill gates are evaluated at share .44.

| Candidate | Mean completion | .20 | .44 | .60 | Relation rate at .44 | Missing rate at .44 | Eligible |
|---|---:|---:|---:|---:|---:|---:|:---:|
| H3: context t1/s.50 | 75.04% | 70.71% | 73.21% | 81.19% | 4.88% | 21.90% | no |
| H4: context t2/s.50 | 74.21% | 70.48% | 72.86% | 79.29% | 6.43% | 20.71% | no |
| H5: context t2/s.75 | 74.17% | 70.48% | 72.86% | 79.17% | 6.43% | 20.71% | no |
| H2: global directed t2 | 76.15% | 70.95% | 74.64% | 82.86% | 4.76% | 20.60% | control |
| H1: SkillDAG+ | 74.48% | 71.43% | 72.62% | 79.40% | 6.55% | 20.83% | control |
| H0: global legacy FCSG | **76.98%** | **72.02%** | 74.52% | **84.40%** | **2.74%** | 22.74% | reference |

At share .44:

- H3 versus H0 completion is \(-1.31\) points with a paired seven-seed
  bootstrap interval \([-3.21,+0.95]\);
- H4 versus H0 is \(-1.67\) points
  \([-4.29,+1.19]\);
- H5 versus H0 is \(-1.67\) points
  \([-4.29,+1.07]\).

These intervals are descriptive uncertainty summaries; gate decisions use the
registered point-estimate inequalities rather than significance.

## Gate-by-gate decision

The gates were:

1. exact zero-hazard invariance;
2. relation failure no more than 0.5 points above H0 at share .44;
3. missing-skill failure at least 1 point below H0 at share .44;
4. three-share completion strictly above H0 and H1;
5. public-information boundary.

| Candidate | Zero | Relation | Missing | >H0 | >H1 | Boundary |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| H3 | pass | **fail** | **fail** | **fail** | pass | pass |
| H4 | pass | **fail** | pass | **fail** | **fail** | pass |
| H5 | pass | **fail** | pass | **fail** | **fail** | pass |

H3 reduced missing-skill error by only 0.83 points, below the required
1-point reduction, while increasing relation failure by 2.14 points. H4 and
H5 reduced missing-skill error by 2.02 points but increased relation failure
by 3.69 points. Their stricter activation avoided more false blocks but
allowed substantially more harmful pairs. None exceeded global H0; only H3
exceeded H1.

## Scientific interpretation

The elementary information result remains correct: when a pair is harmful in
one context and benign or required in another, a context-free decision has
irreducible error, while a sufficiently accurate context classifier can
avoid it. The experiment shows that this information advantage does not
automatically translate into a useful finite-sample memory.

The implemented context estimator fragments evidence across query signatures.
Lower evidence threshold H3 activates roughly twice as many signatures as
H4/H5 and controls relational failures better, but it still lags global H0.
Higher-threshold H4/H5 reduce missing-skill failures more strongly, yet their
sparser activation permits more conflicts and substitutes. The sharper
similarity threshold (.75 versus .50) is nearly behaviorally identical,
showing that activation count, not this similarity tie-break, dominates in
the tested regime.

This is the central negative result:

> Correcting the scope of relational memory is not sufficient. A contextual
> relation must also pool evidence well enough to control false allows before
> its reduction in false blocks improves end-to-end composition.

The lower-bound derivation and its limitations are preserved in
`docs/research/CONTEXT_SCOPE_LOWER_BOUND.md`.

## Frozen code provenance

Primary mechanism hashes:

- `graph.py`:
  `F3F2E8F80D8A27B6D650E057D49B43B95C366F2D4D0E4EC2D946EC7CB5BA8443`
- `retrievers.py`:
  `B5938533C09B0C852279DB22E0A9641AE76973EE069BA31E16CC1B37E8F998E4`
- `run_experiment.py`:
  `344AFE9F37E53F1F10756E3238A5C9C1BA10DD3E19BD151E3BFEC47B700398AD`
- `test_phase4_protocol.py`:
  `C19C342B9AB8F6464C62F39FE28679E949BA9C3B4AA1AE7450B2C60C92489D30`

Decision tooling hashes:

- `audit_phase6_context.py`:
  `44011FA3FC0F2DBB0942E7B0873FBF3CC543E7B4C23EBC1A9EF445BD98DD4E74`
- `analyze_phase6_primary.py`:
  `B0C4AC8936073B66ADF6361259306ABCD32601DEDFF28C340EFAD0078673C9F4`
- `check_phase6_zero_invariance.py`:
  `CA16AC8AF4E9879EDE15547EEB4E2148C44E9D069C1BB2E4CA448D81FAA89850`

## Next phase

The next phase must not be another candidate search. It will:

1. define a prospective confirmatory negative-study protocol before touching
   the final seeds;
2. freeze all six mechanisms and identify a small family of directional,
   multiplicity-controlled claims derived from development;
3. add evaluator-only context separability and evidence-fragmentation
   diagnostics, without feeding privileged labels back into retrieval;
4. run the final seeds once;
5. rewrite the manuscript around the global-versus-contextual error trade-off,
   explicitly labeling development and confirmation.
