# Phase 10I: Trace-Level Illustrations and False-Block Audit

**Date:** 2026-07-27  
**Status:** complete  
**Scope:** Phase 10 clean online traces only  
**Primary artifacts:** `runs/phase10_remediation_v2/**/traces.jsonl` and
`runs/phase10_remediation_v2/phase10_replay_events.csv`

## One-sentence argument

One paired online trace makes evidence fragmentation concrete: max pooling
left three individually subthreshold context buckets inactive and admitted a
known conflict, while top-3 pooling activated the relation and succeeded on
the same task; however, an exhaustive paired-trace audit found no direct
global-policy false-block example among the recorded missing-skill cases.

## Evidence boundary

These examples are **illustrative paired traces, not causal proofs**.

- The methods received the same task at the same seed and round, but each
  policy had followed its own learning trajectory and therefore had a
  different graph state.
- The replayed max, top-3, and global weights are state-level coverage
  diagnostics. They do not prove that changing one weight would preserve all
  later retrieval decisions or guarantee task completion.
- `traces.jsonl` contains online training interactions. Held-out outcomes were
  saved only as aggregate metrics and task manifests, so no event-level
  held-out counterexample can be reconstructed from the sealed artifacts.
- The false-block audit uses a direct proxy: a reported missing skill, or a
  root whose prerequisite closure contains it, must encounter an active
  negative relation during retrieval. This is stricter and more informative
  than labelling every global-failure/context-success pair a false block.

## Search procedure

The audit joined clean traces by:

```text
(relational share, seed, round, task_id)
```

It first selected pairs where H7 max-safe produced `skill_conflict` or
`redundant_substitute` and H8 top-3-safe succeeded. It then joined the H7
failure to the pre-update replay record using the diagnosed source and target.

Across all three clean shares:

- 288 H7-relational-failure/H8-success pairs were found.
- 202 had H7 max inactive but diagnostic top-3 active before the failure.
- 173 of those 202 occurred off the scheduled exploration call.
- 55 of the max-inactive/top-3-active pairs occurred at the central share
  0.44.

The example below is the share-0.44, nonscheduled pair with the largest
top-3-minus-max pre-failure weight gap. This is an explicit post hoc selection
rule for illustration, not an inferential endpoint.

For the false-block audit, every clean H6 global-safe `missing_required`
failure was paired with H8 on the same seed, round, and task. All candidate H6
retrievals were then deterministically replayed while logging each root
attempt, prerequisite closure, and active relation check.

## Illustration A: fragmented evidence permits a conflict under max pooling

### Trace identity

| Field | Value |
|---|---|
| Relational share | 0.44 |
| Attribution noise | 0 |
| Seed | 1087 |
| Round | 9 |
| Task | `train_75` |
| Retrieval call | 1879 |
| Scheduled exploration | No |
| Relation bypass | Disabled |

The public task query was:

```text
code task requiring opcode_0 opcode_1 opcode_2 with reusable core procedure
```

The public unigram context was:

```text
code, domain_code, explicit_ops, opcode_0, opcode_1, opcode_2
```

Private evaluator metadata listed `code_c0_2` as the required skill and the
pair `code_decoy_0_1 -> code_c0_1` as forbidden. The retriever did not read
these private fields.

### Paired outcomes

| Policy | Selected skills | Outcome |
|---|---|---|
| H7 max-safe | `code_c0_0, code_c0_1, code_c0_2, code_decoy_0_1, code_decoy_0_2` | Failed: `skill_conflict(code_decoy_0_1, code_c0_1)` |
| H8 top-3-safe | `code_c0_0, code_c0_1, code_c0_2, code_c0_3, code_c0_4` | Success, reward 0.92 |
| H6 global-safe | `code_c0_0, code_c0_1, code_c0_2, code_c0_3, code_c0_4` | Success, reward 0.92 |

### H7 evidence immediately before failure

H7 had five prior conflict observations for
`code_decoy_0_1 -> code_c0_1`, dispersed over three public signatures:

| Stored signature | Raw evidence | Jaccard similarity | Weighted contribution | Provenance |
|---|---:|---:|---:|---|
| `code, domain_code, explicit_ops, opcode_0, opcode_1, opcode_2` | 1.0 | 1.0000 | 1.0000 | Round 2, `train_75` |
| `code, domain_code, explicit_ops, opcode_0, opcode_1, opcode_2, opcode_3` | 2.0 | 0.8571 | 1.7143 | Round 5, `train_137`; round 7, `train_152` |
| `code, domain_code, explicit_ops, opcode_0, opcode_1` | 2.0 | 0.8333 | 1.6667 | Round 2, `train_231`; round 2, `train_57` |

All three signatures passed the 0.50 similarity gate. With activation
threshold 2:

```text
max weight     = max(1.0000, 1.7143, 1.6667) = 1.7143  -> inactive
top-3 weight   = 1.0000 + 1.7143 + 1.6667    = 4.3810  -> active
global weight  = 1.0 + 2.0 + 2.0             = 5.0000  -> active
```

The sealed replay row agrees exactly:

```text
prior_relation_signatures = 3
max_weight_before          = 1.7142857142857142
top3_weight_before         = 4.380952380952381
global_weight_before       = 5.0
max_active_before          = false
top3_active_before         = true
global_active_before       = true
actual_active_before       = false
```

H7 therefore admitted `code_decoy_0_1`, encountered the recorded conflict,
and added another 1.0 unit to the exact current signature.

### H8 state on the same task

H8's independent trajectory held three observations across two signatures:

| Stored signature | Raw evidence | Jaccard similarity | Weighted contribution |
|---|---:|---:|---:|
| Exact current signature | 1.0 | 1.0000 | 1.0000 |
| Signature ending at `opcode_1` | 2.0 | 0.8333 | 1.6667 |

Thus H8 had:

```text
max weight     = 1.6667  -> inactive
top-3 weight   = 2.6667  -> active
global weight  = 3.0000  -> active
actual H8 gate = active
```

H8 omitted both decoys and completed the task. This pair gives a concrete
view of the measured mechanism: evidence sufficient in aggregate can remain
below threshold in every individual bucket.

### What this example supports

The example supports a local, auditable statement:

> On this recorded H7 state, max pooling failed to activate a relation whose
> top-3 and global weights exceeded threshold; the paired H8 trajectory
> activated the same typed relation and succeeded on the shared task.

It does not establish that a counterfactual one-line change to H7 would
necessarily reproduce H8's complete selection, because H7 and H8 had different
histories.

## Illustration B audit: no clean global false-block proxy

### Exhaustive paired scan

The clean online traces contained 124 cases where:

1. H6 global-safe failed with `missing_required`; and
2. H8 top-3-safe succeeded on the same seed, round, and task.

All 124 H6 selections were reconstructed exactly from the public query,
pre-event graph state, and saved history. For every case, the audit inspected
all H6 root attempts whose prerequisite closure contained the reported missing
skill. It also checked whether an active relation evicted an already selected
required skill during a later root replacement.

**Result:** zero of 124 missing-skill pairs encountered an active negative
relation during the relevant H6 root attempt, and zero lost an already
selected required skill through relation-driven replacement.

This means the sealed clean traces contain no direct example in which a global
negative-relation gate can be identified as the reason a reported required
skill was omitted. Calling these 124 pairs “false blocks” would overstate the
evidence.

### Representative apparent candidate, rejected after reconstruction

| Field | Value |
|---|---|
| Relational share | 0.44 |
| Attribution noise | 0 |
| Seed | 1009 |
| Round | 3 |
| Task | `train_105` |
| Retrieval call | 677 |
| Scheduled exploration | No |

The public query was:

```text
task: initialize -> parse input in web environment
```

The public context was:

```text
domain_web, implicit_ops, initialize, input, parse, web
```

The evaluator required `web_c0_1`.

| Policy | Selected skills | Outcome |
|---|---|---|
| H6 global-safe | `web_c4_19, web_c4_20, web_c0_0, web_c1_5, web_c1_6` | Failed: missing `web_c0_1` |
| H8 top-3-safe | `web_c4_19, web_c4_20, web_c0_0, web_c1_5, web_c0_1` | Success |
| H7 max-safe | `web_c0_0, web_c4_19, web_c4_20, web_c0_1, web_c1_5` | Success |

At first glance, this looks like a global false block. The exact H6 replay
shows otherwise:

- The reconstructed selection matched the saved H6 trace exactly.
- When H6 attempted root `web_c0_1`, its closure was
  `web_c0_0, web_c0_1`.
- The current selection had already filled all five budget positions:
  `web_c4_19, web_c4_20, web_c0_0, web_c1_5, web_c1_6`.
- The candidate did not fit the closure-safe budget, and no active conflict or
  substitute relation was queried during that attempt.

H6 did activate global relations later when considering three known decoys,
but those gates did not involve `web_c0_1` and cannot explain its omission.
This trace is therefore a **budget/order divergence**, not a clean false-block
proxy.

## Interpretation

The relational illustration is suitable for a small paper callout because it
ties a human-readable query to exact stored signatures, similarities,
activation weights, selected skills, and outcomes. It should be captioned as
an illustrative paired online trace.

The false-block search produces an equally important negative finding. The
aggregate missing-prerequisite metric is a useful safety outcome, but the
recorded Phase 10 clean traces do not support a concrete claim that H6 caused
missing skills by globally overblocking a required relation. A future
experiment would need retrieval-decision logging that records rejected root,
blocking source-target relation, pooled evidence, and the alternative
selection under an otherwise fixed graph state.

## Exact source map

- Paired outcomes:
  `runs/phase10_remediation_v2/share_0p44/noise_0p00/seed_1087/traces.jsonl`
- Fragmentation replay row:
  `runs/phase10_remediation_v2/phase10_replay_events.csv`
- Apparent false-block candidate:
  `runs/phase10_remediation_v2/share_0p44/noise_0p00/seed_1009/traces.jsonl`
- Benchmark regeneration:
  `src/evo_skill_graph/benchmark.py`
- Public context construction and pooling:
  `src/evo_skill_graph/graph.py`
- Closure-safe root acceptance:
  `src/evo_skill_graph/retrievers.py`
- Replay implementation:
  `scripts/analyze_phase10_replay.py`

## Claim-evidence map

- **Claim:** Max pooling missed fragmented evidence in the selected trace.  
  **Evidence:** Three eligible H7 signatures, max 1.7143, top-3 4.3810,
  threshold 2.  
  **Status:** supported at the recorded state.
- **Claim:** H8 succeeded on the same task while activating the relation.  
  **Evidence:** Paired trace plus independently reconstructed H8 top-3 weight
  2.6667 and active gate.  
  **Status:** supported as a paired trajectory, not a fixed-state causal
  intervention.
- **Claim:** H6 produced a clean global false block in the available traces.  
  **Evidence:** Zero direct active-relation blocks across 124 paired
  missing-skill cases.  
  **Status:** not supported.
