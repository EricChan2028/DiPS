# Phase 10D — Runtime Repair and Protocol Relock

**Date:** 2026-07-27  
**Status:** complete before registered-seed outcome access  
**New lock:** `configs/phase10_remediation_v2.json`

## Bottleneck

The first v1 launch produced no completed item after roughly ten minutes at
ten-way parallelism. No partial efficacy output was opened. Process inspection
showed the launcher and ten workers were still active, so all eleven exact
process IDs were stopped. The partial directory was moved intact to:

```text
runs/phase10_remediation_aborted_v1_unread
```

The bottleneck was then reproduced on excluded seeds. A three-round profiler
for H10 recorded:

- 150,006,177 function calls;
- 2,530,183 Bayesian belief evaluations;
- 1,265,341 repeated public-context constructions;
- 124.3 seconds inside 600 retrieval calls.

Most candidate pairs had never received negative evidence and therefore could
not possibly pass H10's minimum-local-negative gate.

## Semantics-preserving repair

Three fast paths were added:

1. relation-to-context lookup indexes point into the existing authoritative
   negative/positive evidence dictionaries;
2. an unseen relation returns inactive before belief construction;
3. each retrieval computes its public context once and reuses it during
   pairwise closure checks.

No evidence value, similarity, pooling order, posterior equation, cost,
threshold, candidate ordering, exploration rule, or update rule changed.
Indexes rebuild lazily after direct fixture mutation and are deliberately not
authoritative state.

## Verification

The complete regression suite passed after optimization.

Two exact-size, seven-method, ten-round runs used excluded seed 701 under
share 0.44 and 10% attribution corruption:

- unoptimized: 632.6 seconds;
- optimized: 238.8 seconds.

The following nine behavioral artifacts were SHA-256 compared:

- `traces.jsonl`;
- `metrics.csv`;
- `eval_metrics.csv`;
- `per_domain_metrics.csv`;
- `eval_task_manifest.csv`;
- `summary.json`;
- `eval_summary.json`;
- `context_policy_manifest.json`;
- `diagnoser_stats.json`.

All 9/9 were byte-identical. The optimization therefore changed runtime, not
the experiment trajectory or results. A second excluded-seed smoke completed
in 241.7 seconds, corroborating the new runtime.

## Relock

Protocol v1 remains as an audit record but is superseded. Protocol v2 retains
the exact same 21 seeds, five conditions, seven methods, primary/secondary
questions, margins, inference, replay, and reporting rules. Only source
hashes and the output directory changed.

New output directory:

```text
runs/phase10_remediation_v2
```

No registered seed was used for profiling or equivalence testing.

