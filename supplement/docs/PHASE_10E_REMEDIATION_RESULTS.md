# Phase 10E: Registered Remediation Results

**Date:** 2026-07-27  
**Status:** complete; all registered outcomes unlocked only after structural,
hash, and replay audits passed  
**Protocol:** `configs/phase10_remediation_v2.json`  
**Results root:** `runs/phase10_remediation_v2`

## One-sentence argument

In the controlled negative-relation benchmark, bounded top-3 context pooling
recovered a statistically reliable 0.979 percentage points over max pooling,
but remained 2.249 points below a matched global-pooling control; therefore,
bounded pooling is a real remedy for evidence fragmentation, not a substitute
for global evidence pooling under the evaluated conditions.

## Decision

The preregistered adaptive-rescue claim was **not confirmed**.

- H8 top-3-safe exceeded H7 max-safe and passed both its statistical and
  practical-effect gates.
- H8 did not meet the preregistered -1 percentage-point non-inferiority margin
  against H6 global-safe.
- The registered mechanism conjunction was not confirmed because the
  relational-failure reduction was significant but the missing-prerequisite
  safety condition was not.
- At 20% culprit-attribution noise, the registered H8-over-H7 advantage was
  positive, and its change from the clean condition remained non-inferior to
  -1 percentage point.

The locked Phase 7 negative result remains unchanged. Phase 10 narrows its
mechanism and scope; it does not overwrite it.

## Prospective protocol

### Conditions and execution

- 21 untouched seeds:
  `1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069,
  1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123, 1129`.
- Five conditions: clean relational-hazard shares 0.20, 0.44, and 0.60, plus
  10% and 20% culprit-attribution corruption at share 0.44.
- 105 work items, each containing seven methods.
- Per work item: 10 rounds, 80 online tasks and 120 held-out tasks per round,
  240 tasks per split, 300 skills, and retrieval budget 5.
- Conflict and substitute rates were 0.30 and 0.35. Generic relational
  hazards were excluded, and predicate noise was 0.30.
- Held-out task IDs were shared across methods. Method random streams were
  isolated. Attribution corruption used task-keyed common random numbers,
  with the 10% corrupted set nested inside the 20% set.
- Failure type remained oracle-labelled. Only the attributed culprit skill
  was corrupted.
- The configured exploration rate was 0.15. Its deterministic implementation
  fired every sixth retrieval call (16.7% effective rate).
- The frozen analysis used final held-out round 9, with seed-paired tests,
  two-sided 95% confidence intervals, 50,000 paired-bootstrap replicates,
  paired \(d_z\), Wilcoxon corroboration, and the declared Holm families.

### Matched policy family

| Label | Policy | Read rule | Exploration treatment |
|---|---|---|---|
| H6 | `fcsg_ctx_global_t2_safe` | Sum all context-keyed negative evidence | Active relations remain binding |
| H7 | `fcsg_ctx_max_t2_s50_safe` | Maximum eligible Jaccard-weighted bucket | Active relations remain binding |
| H8 | `fcsg_ctx_top3_t2_s50_safe` | Sum the top three eligible Jaccard-weighted buckets | Active relations remain binding |
| H9 | `fcsg_ctx_top3_t2_s50_bypass` | Same top-3 reader as H8 | Scheduled exploration may bypass an active relation |
| H10 | `fcsg_ctx_bayes_t2_s50_safe` | Top-3 negative evidence, successful-composition counterevidence, and a weak global prior | Active relations remain binding |
| H11 | `fcsg_ctx_bayes_hybrid_t2_s50_safe` | H10 with unigram plus adjacent-bigram context keys | Active relations remain binding |
| H0 | `fcsg` | Composite global continuity reference | Historical policy |

H6-H11 use the same context-keyed writer. H6-H8 provide the cleanest
scope-and-pooling comparison. H0 is retained only as a continuity reference
and is not described as a pure scope ablation.

### Registered decision rules

The primary rescue required both conditions:

1. H8 minus H7 completion had one-sided paired \(p<0.05\) and an observed
   gain of at least +0.5 percentage points, averaged equally over the three
   clean shares.
2. H8 was non-inferior to H6 at a -1 percentage-point margin, with one-sided
   paired \(p<0.05\).

The protocol required every registered result to be reported regardless of
the primary decision. No policy, threshold, pooling width, representation,
prior, cost, seed, endpoint, or favorable subset was changed after outcome
access.

## Integrity and reconstruction audits

The analysis was unlocked only after both mandatory audits passed:

- Structural and source-hash audit: **105/105 work items passed**, with
  `source_hashes_passed=true` and zero errors.
- Replay audit: **630 policy-condition-seed items** and **29,166 relational
  failure events** reconstructed, with zero errors.

The 630 replay items are the six matched context policies H6-H11 across 105
work items; the composite H0 reference was not part of this replay family.
The replay exactly reconstructed the raw active and pending signature counts
used by the recorded trajectories.

Protocol v2 superseded an outcome-blind v1 launch solely because unindexed
Bayesian lookups made runtime unacceptable. The partial v1 output was moved
intact to `runs/phase10_remediation_aborted_v1_unread`; no efficacy metric,
trace, or summary from it was opened. The optimized implementation was checked
on excluded seed 701: all nine behavioral artifacts were byte-identical, while
runtime fell from 632.6 to 238.8 seconds.

## Registered results

All effects below are paired differences in held-out completion or failure
rates. Percentage-point conversions are shown for readability. Unless stated
otherwise, confidence intervals are two-sided 95% \(t\) intervals, and
\(p\)-values follow the preregistered one-sided alternative.

### Primary rescue tests

| Registered contrast | Mean effect | 95% CI | Paired \(d_z\) | \(p\) | Decision |
|---|---:|---:|---:|---:|---|
| H8 top-3-safe minus H7 max-safe completion | +0.979 pp | [+0.458, +1.500] pp | 0.856 | 0.000423 | Statistical and +0.5 pp practical gates passed |
| H8 top-3-safe minus H6 global-safe completion | -2.249 pp | [-2.896, -1.602] pp | -1.582 | 0.999668 against -1 pp margin | Non-inferiority failed |

For H8 minus H7, the paired-bootstrap 95% interval was
[+0.489, +1.455] points and Wilcoxon \(p=0.000608\). For H8 minus H6, the
paired-bootstrap interval was [-2.857, -1.667] points and Wilcoxon
\(p=0.999428\) against the non-inferiority margin.

The first component is a reproducible pooling gain. The second component
rules out the full adaptive-rescue claim under the frozen protocol.

### Clean equal-share operating points

These means average the three clean shares equally before averaging over
seeds.

| Policy | Completion | Relational failure | Missing-prerequisite failure |
|---|---:|---:|---:|
| H6 global-safe | 77.751% | 1.574% | 20.675% |
| H0 composite global reference | 76.574% | 1.905% | 21.521% |
| H8 top-3-safe | 75.503% | 3.664% | 20.833% |
| H9 top-3-bypass | 74.907% | 4.048% | 21.045% |
| H7 max-safe | 74.524% | 4.722% | 20.754% |
| H10 empirical-Bayes-safe | 74.431% | 4.669% | 20.899% |
| H11 empirical-Bayes-hybrid-safe | 74.365% | 4.683% | 20.952% |

H6 was the strongest clean matched policy. H8 improved substantially over H7
but did not close the H6 gap.

### Secondary tests at clean share 0.44

The four registered secondary tests form one Holm family.

| Registered contrast | Mean effect | 95% CI | Raw \(p\) | Holm \(p\) | Interpretation |
|---|---:|---:|---:|---:|---|
| H7 max-safe minus H6 global-safe completion | -3.532 pp | [-4.946, -2.118] pp | 0.0000212 | 0.0000848 | Clean scope gap confirmed |
| H8 top-3-safe minus H9 top-3-bypass completion | 0.000 pp | [-0.339, +0.339] pp | 0.500000 | 0.929852 | No registered exploration benefit |
| H8 minus H7 relational-failure rate | -0.952 pp | [-1.579, -0.326] pp | 0.002404 | 0.007213 | Top-3 reduced relational failures |
| H8 minus H7 missing-prerequisite rate | +0.476 pp | [-0.081, +1.033] pp | 0.464926 against +0.5 pp margin | 0.929852 | Safety margin not established |

The registered mechanism claim required both the relational reduction and the
missing-prerequisite safety test to pass. Only the former passed, so the
mechanism conjunction was **not confirmed**.

### Bayesian and hybrid sensitivity tests

The three sensitivity tests form a separate Holm family and use clean
equal-share completion.

| Registered improvement contrast | Mean effect | 95% CI | Raw \(p\) | Holm \(p\) |
|---|---:|---:|---:|---:|
| H10 empirical-Bayes-safe minus H8 top-3-safe | -1.071 pp | [-1.854, -0.289] pp | 0.995107 | 1.000 |
| H11 hybrid minus H10 empirical-Bayes-safe | -0.066 pp | [-0.179, +0.046] pp | 0.883002 | 1.000 |
| H11 hybrid minus H7 max-safe | -0.159 pp | [-0.698, +0.380] pp | 0.727105 | 1.000 |

Neither successful-composition counterevidence nor unigram-bigram context keys
improved completion under the frozen belief rule. H10 was observed 1.071
points below H8, so this particular uncertainty-aware construction did not
repair fragmentation.

### Attribution-noise robustness at share 0.44

| Culprit noise | H8 minus H7 completion | 95% CI | One-sided \(p\) | Signed change from clean advantage | Non-inferior to -1 pp |
|---:|---:|---:|---:|---:|---|
| 0% | +0.476 pp | [-0.334, +1.286] pp | 0.117098 | 0.000 pp | Baseline |
| 10% | +0.714 pp | [-0.170, +1.598] pp | 0.053682 | +0.238 pp | Yes, \(p=0.000362\) |
| 20% | +0.635 pp | [-0.032, +1.302] pp | 0.030451 | +0.159 pp | Yes, \(p=0.000305\) |

At 20% corruption, the paired-bootstrap interval for H8 minus H7 was
[+0.119, +1.310] points and Wilcoxon \(p=0.027805\). This supports the narrow
registered statement that the top-3 advantage over max pooling remained
positive at 20% controlled culprit corruption. It does not show robustness to
unknown failure types, non-nested noise, or realistic diagnostic models.

## Replay mechanism findings

Replay quantities are conditional on a relational failure that still occurred.
For safe policies, an actually active relation normally prevents the event,
so zero actual coverage among remaining failures is expected. Counterfactual
max, top-3, and global coverage are diagnostic memory-state summaries, not
standalone causal effects.

At clean share 0.44:

- H7 max-safe remaining failures had 0% actual max coverage, but 11.24%
  counterfactual top-3 coverage and 39.91% global coverage. Among these
  failures, 39.43% had no similar context, while 60.57% had at least one
  similar context whose maximum bucket was still inactive.
- H8 top-3-safe remaining failures had 0% actual top-3 coverage and 33.09%
  counterfactual global coverage. Of these failures, 43.12% had no similar
  context and 56.88% had similar but max-inactive evidence.
- H9 top-3-bypass retained 6.77% actual top-3 coverage among remaining
  failures. Every actually active case was scheduled and bypass-exposed:
  actual-active, scheduled-active, and bypass-exposed counts were each 3.381
  events per seed on average.
- H10 and H11 remaining failures had diagnostic top-3 coverage of 19.05% and
  18.76%, and diagnostic global coverage of 44.49% and 44.63%, respectively,
  but 0% actual Bayesian coverage. Their memories contained an average of
  2,760.8 and 2,764.8 positive signatures. Thus, under this frozen cost and
  prior specification, counterevidence and abstention prevented those
  diagnostic negative-evidence states from becoming active blocks.
- H6 global-safe had 0% global coverage among remaining failures, consistent
  with active global relations preventing those events. Its no-similar-context
  rate among failures was 58.29%.

These traces support the interpretation that top-3 pooling recovers some
evidence fragmented across nearby contexts. They also show why it does not
match global pooling: substantial globally sufficient evidence remains
distributed beyond the active local read.

## Exploratory analyses

**The analyses in this section were computed after the registered analysis.
They are descriptive, unadjusted, and cannot be used to redefine a successful
primary outcome.**

### Density-specific completion effects

| Clean relational share | H8 top-3-safe minus H7 max-safe | 95% CI | Unadjusted one-sided \(p\) | H8 safe minus H9 bypass | 95% CI | Unadjusted one-sided \(p\) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | +0.516 pp | [+0.092, +0.940] pp | 0.009750 | +0.159 pp | [-0.193, +0.511] pp | 0.179166 |
| 0.44 | +0.476 pp | [-0.334, +1.286] pp | 0.117098 | 0.000 pp | [-0.339, +0.339] pp | 0.500000 |
| 0.60 | +1.944 pp | [+0.792, +3.097] pp | 0.001079 | +1.627 pp | [+0.029, +3.225] pp | 0.023178 |

The top-3 gain was largest at share 0.60, where fragmentation pressure was
highest. The safe-versus-bypass difference also appeared only at that highest
share. These patterns are hypothesis-generating because the density-specific
tests were not the registered primary estimand and were not multiplicity
adjusted.

### Method-specific change under 20% attribution noise

Relative to clean share 0.44, completion changed by:

- H6 global-safe: -2.183 points, 95% CI [-3.298, -1.067].
- H8 top-3-safe: -0.278 points, 95% CI [-1.001, +0.445].
- H7 max-safe: -0.437 points, 95% CI [-1.247, +0.374].
- H0 composite reference: -1.508 points, 95% CI [-3.084, +0.068].

This descriptive comparison suggests that broad pooling was more exposed to
misattributed culprit updates in this controlled corruption model, which
narrowed the global-context gap. It was not a registered between-policy noise
contrast and should not be promoted to a confirmatory claim.

## Claim boundaries for the revised paper

### Supported

1. Max-over-context activation underpools fragmented evidence in this
   benchmark.
2. Bounded top-3 pooling produces a statistically reliable and practically
   nontrivial improvement over max pooling when averaged across the registered
   clean densities.
3. Top-3 pooling reduces relational failures at the central clean density.
4. The improvement is insufficient to match a clean, otherwise aligned
   global-pooling reader.
5. The evaluated empirical-Bayes counterevidence rule and lexical bigram
   enrichment do not close that gap.
6. The top-3-over-max advantage remains positive under 20% controlled
   culprit-attribution corruption.

### Not supported

1. Contextual negative-relation memory is superior or non-inferior to global
   memory in general.
2. The full preregistered adaptive-rescue claim.
3. A general causal benefit from disabling exploration bypasses; the
   registered share-0.44 completion contrast was exactly zero.
4. Robustness to imperfect failure-type diagnosis, open-ended language
   contexts, learned representations, changing skill libraries, or
   nonstationary hazards.
5. Transfer to standard interactive agent benchmarks or deployed agents.
6. A broad rejection of Bayesian evidence fusion. Only the frozen H10-H11
   constructions were tested.

The strongest defensible paper thesis is:

> Bounded pooling is a real remedy for contextual evidence fragmentation, but
> it is not a scope substitute; global pooling remains stronger when
> attribution is clean, while broader pooling can be more exposed to corrupted
> updates.

## Exact artifact map

### Locks and integrity

- `configs/phase10_remediation_v2.json`: prospective protocol, decision
  criteria, source hashes, and stop rule.
- `runs/phase10_remediation_v2/run_config.json`: realized launcher
  configuration.
- `runs/phase10_remediation_v2/final_audit.json`: 105/105 structural and
  hash audit.
- `runs/phase10_remediation_v2/phase10_replay_audit.json`: 630-item,
  29,166-event reconstruction audit.
- `runs/phase10_remediation_v2/phase10_decision.json`: frozen decision
  outcomes.

### Statistical outputs

- `runs/phase10_remediation_v2/phase10_primary_tests.csv`
- `runs/phase10_remediation_v2/phase10_secondary_tests.csv`
- `runs/phase10_remediation_v2/phase10_sensitivity_tests.csv`
- `runs/phase10_remediation_v2/phase10_noise_robustness.csv`
- `runs/phase10_remediation_v2/phase10_method_summary.csv`
- `runs/phase10_remediation_v2/phase10_tradeoff_table.csv`

### Replay outputs

- `runs/phase10_remediation_v2/phase10_replay_events.csv`
- `runs/phase10_remediation_v2/phase10_replay_by_seed.csv`
- `runs/phase10_remediation_v2/phase10_replay_summary.csv`

### Reproduction scripts

- `scripts/run_phase10_remediation.py`
- `scripts/audit_phase10_remediation.py`
- `scripts/analyze_phase10_replay.py`
- `scripts/analyze_phase10_remediation.py`

## Phase conclusion

Phase 10 resolves the reviewer's clean-ablation, pooling-sensitivity,
exploration, attribution-noise, and uncertainty-aware-policy questions within
the controlled benchmark. Its most important scientific contribution is not a
successful contextual replacement for global memory. It is a sharper,
prospectively tested boundary: local pooling width matters, but evidence scope
still dominates under clean attribution, and broad scope introduces a distinct
noise-sensitivity trade-off.
