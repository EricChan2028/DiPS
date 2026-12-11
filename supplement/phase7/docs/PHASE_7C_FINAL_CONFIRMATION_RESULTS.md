# Phase 7C — Prospective Final Confirmation

Date: 2026-07-26  
Protocol: `configs/phase7_negative_confirmation_v1.json`  
Decision record: `configs/phase7_decision_v1.json`

## Decision

The registered primary negative claim is confirmed. Across 21 previously
sealed final seeds and three relational-task shares, every frozen contextual
candidate rules out a completion benefit of at least one percentage point
over the global FCSG reference after Holm correction.

The registered mechanism trade-off is **not** confirmed. H4 increased
relational failures by more than the registered margin, but did not establish
the required reduction in missing-skill failures. This failed conjunction is
retained as a null result and is not rescued by a post-hoc claim.

The secondary density interaction is confirmed: the H0–H3 completion gap is
larger at relational share .60 than at .20.

## Outcome-blind execution and audit

- Final seeds: 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
  157, 163, 167, 173, 179, 181, 191, 193, 197, 199.
- Shares: .20, .44, and .60.
- Six frozen methods, 10 rounds, 80 online tasks and 120 shared held-out
  tasks per round, 300 skills, budget 5, oracle diagnosis, isolated
  method RNG.
- All 63 share–seed work items completed before outcomes were analyzed.
- `final_audit.json`: 63/63 passed; frozen source hashes passed; no errors.
- `context_fragmentation_audit.json`: 189 method graphs and 8,649
  relational events reconstructed; final active/pending counts matched
  logs; no errors.
- Final inference used seed-level paired statistics at round 9 and the
  locked 50,000-resample bootstrap.

## Registered primary result

H0 global FCSG completed 75.000% of held-out tasks after equal weighting of
the three shares.

| Candidate | Completion | Candidate − H0 | Paired 95% t CI | Paired bootstrap 95% CI | \(d_z\) | Holm \(p\), benefit < +1 pp |
|---|---:|---:|---:|---:|---:|---:|
| H3: context, threshold 1, sim. .50 | 73.876% | −1.124 pp | [−1.925, −0.324] | [−1.852, −0.384] | −0.640 | \(1.01\times10^{-5}\) |
| H4: context, threshold 2, sim. .50 | 72.011% | −2.989 pp | [−4.102, −1.876] | [−4.034, −1.997] | −1.223 | \(4.74\times10^{-7}\) |
| H5: context, threshold 2, sim. .75 | 71.997% | −3.003 pp | [−4.117, −1.888] | [−4.061, −1.997] | −1.227 | \(4.74\times10^{-7}\) |

All three one-sided upper bounds are below zero, hence also below the
registered +1 pp practical-benefit margin. The paired Wilcoxon robustness
tests agree with the t tests.

## Completion across relational density

Values are mean ± standard deviation over 21 seeds.

| Method | Share .20 | Share .44 | Share .60 | Equal-share mean |
|---|---:|---:|---:|---:|
| H0: global FCSG | 67.46 ± 4.18 | 76.11 ± 5.68 | 81.43 ± 5.14 | 75.00 |
| H3: context t1/.50 | 67.30 ± 3.70 | 75.08 ± 5.11 | 79.25 ± 5.48 | 73.88 |
| H4: context t2/.50 | 66.94 ± 3.52 | 72.82 ± 5.97 | 76.27 ± 4.57 | 72.01 |
| H5: context t2/.75 | 66.94 ± 3.52 | 72.82 ± 5.97 | 76.23 ± 4.57 | 72.00 |
| H2: global directed t2 | 67.26 ± 3.39 | 74.05 ± 5.86 | 77.38 ± 4.24 | 72.90 |
| H1: SkillDAG-inspired | 67.02 ± 3.69 | 73.69 ± 6.03 | 76.15 ± 3.92 | 72.29 |

The registered density interaction,
\((H0-H3)_{.60}-(H0-H3)_{.20}\), is +2.024 pp
(95% t CI [+0.364, +3.684], one-sided \(p=.00969\)).

## Registered mechanism conjunction

At share .44, H4 versus H0:

- Missing-skill failures: −0.635 pp, 95% t CI [−2.970, +1.700];
  one-sided \(p=.626\) against the registered −1 pp margin — **fail**.
- Conflict-plus-substitute failures: +3.929 pp, 95% t CI
  [+2.746, +5.111]; one-sided \(p=3.25\times10^{-6}\) against the
  registered +0.5 pp margin — **pass**.

Because the claim was an intersection–union test, one failed component makes
the entire trade-off claim unconfirmed.

## Evidence-fragmentation diagnosis

The evaluator-only replay partitions each relational failure by memory state
immediately before the failure. At share .44:

| Candidate | Active relation | Similar but under-evidenced | No similar context | Context signatures | Active / pending | Singleton signatures |
|---|---:|---:|---:|---:|---:|---:|
| H3 | 12.74% | 35.05% | 52.20% | 30.52 | 28.19 / 2.33 | 70.62% |
| H4 | 4.83% | 55.89% | 39.28% | 28.19 | 11.76 / 16.43 | 44.55% |
| H5 | 4.81% | 53.77% | 41.42% | 28.29 | 11.81 / 16.48 | 44.70% |

The stricter evidence threshold does not merely reduce activation. It leaves
most observed relation failures either attached to a similar but inactive
signature or outside the similarity neighborhood. With threshold two, only
about 5% of relation failures occurred while a matching relation was active.
This supports an under-pooling diagnosis, not a universal indictment of
contextual memory.

## Descriptive scope-only contrast

H4 and H2 share directed threshold-two negative relations and differ mainly
in contextual versus global pooling, making this the cleanest implementation
contrast. It was not part of the registered confirmatory family, so the
statistics below are descriptive.

- Equal-share H4 − H2 completion: −0.886 pp, 95% t CI
  [−1.487, −0.286].
- Per share: −0.317 pp at .20, −1.230 pp at .44, and −1.111 pp at .60.
- At .44, missing failures differed by −0.040 pp, whereas relational
  failures differed by +1.270 pp (95% t CI [+0.147, +2.393]).

This comparison is consistent with evidence fragmentation harming relation
coverage, but causal language is avoided because it was not a registered
confirmatory contrast.

## Claim boundary for the paper

The paper may claim that, in this controlled synthetic benchmark with oracle
failure labels, the three frozen context-indexing rules did not produce a
practically useful completion gain over global FCSG, and the deficit widened
with relational density. It may use the exact replay to show where contextual
evidence was unavailable or inactive.

The paper must not claim:

1. that contextual negative memory is generally ineffective;
2. that the missing-versus-relation trade-off was confirmed;
3. that H0 comparisons isolate context as the only mechanism change;
4. external validity to canonical ALFWorld, WebArena, or real LLM agents;
5. a public preregistration—the protocol was locally prospective and
   hash-sealed before final-seed execution.

## Authoritative artifacts

- `runs/phase7_final_confirmation/final_audit.json`
- `runs/phase7_final_confirmation/context_fragmentation_audit.json`
- `runs/phase7_final_confirmation/final_confirmation.json`
- `runs/phase7_final_confirmation/primary_non_superiority.csv`
- `runs/phase7_final_confirmation/regime_map.csv`
- `runs/phase7_final_confirmation/regime_diagnostics.csv`
- `runs/phase7_final_confirmation/context_fragmentation_summary.csv`
- `configs/phase7_decision_v1.json`

