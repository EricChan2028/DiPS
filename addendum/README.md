# Addendum: post hoc reader factorial

This addendum reproduces the post hoc analyses added to the workshop version:
three extra readers and a no-memory reference, run on the 21 Stage-II seeds at
the three clean relational shares (.20, .44, .60) and at 20% culprit corruption
(r = .44), together with the locked Global, Max, and Top-3 readers.

| Reader | Scope | Counting | Status |
|---|---|---|---|
| Max (`fcsg_ctx_max_t2_s50_safe`) | similar, single bucket | discounted | locked |
| Top-3 (`fcsg_ctx_top3_t2_s50_safe`) | similar, up to three buckets | discounted | locked |
| Global (`fcsg_ctx_global_t2_safe`) | all | raw | locked |
| Local count (`fcsg_ctx_eligraw_t2_s50_safe`) | similar | raw | post hoc |
| Soft global (`fcsg_ctx_globalw_t2_safe`) | all | discounted | post hoc |
| Similar, uncapped (`fcsg_ctx_eligw_t2_s50_safe`) | all similar buckets | discounted | post hoc |
| No memory (`fcsg_ctx_nomem_safe`) | never activates | n/a | post hoc |

## How the readers are added

`scripts/scope_factorial_item.py` wraps `SkillGraph.contextual_relation_weight`
at import time and registers the new method names. The frozen source of the
original Code and Data Supplement is not modified. `scripts/scope_nomem_item.py`
adds the no-memory reference in the same way.

## Commands

Extract the original Code and Data Supplement first and pass its root as
`<supp>`. Python 3.11 with the supplement's `requirements-lock.txt`.

```text
python scripts/launch_scope_factorial.py <supp> <out>/runs_scope_factorial 22
python scripts/launch_nomem.py           <supp> <out>/runs_nomem 22
python scripts/analyze_factorial.py      <supp> <out>/runs_scope_factorial <out>/factorial_full.json
python scripts/make_tables.py            <out>/factorial_full.per_seed.csv <out>/tables
python scripts/make_fig2_theory.py       <out>/fig2_theory.pdf
python scripts/collect_curves.py         <supp> runs <out>/figdata
python scripts/make_fig3_results.py      <out>/factorial_full.per_seed.csv <out>/figdata/curves.csv <supp>/runs/phase10_remediation_v2/phase10_replay_events.csv <out>/fig3_results.pdf
python scripts/reversal_prevalence.py    <supp> <out>/reversal_prevalence.json
```

The analysis script looks for the no-memory runs in sibling directories whose
names start with `runs_nomem`. Each launcher sets `PYTHONHASHSEED=0`.

## Integrity

Rerunning the locked readers inside the new work items reproduced the sealed
records exactly: 252 of 252 reader, condition, and seed combinations, with a
maximum absolute difference of 0.0 in every logged metric of every round.

## Contents

- `data/factorial_full.per_seed.csv`: final-round held-out completion and failure
  rates for every seed, share, noise level, and reader (sealed and post hoc).
- `data/factorial_full.json`, `data/numbers.json`: paired contrasts with t
  intervals, bootstrap intervals, effect sizes, and win/tie/loss counts.
- `data/reversal_prevalence.json`: per-instance relation-reversal audit.
- `runs/`: per-item evaluation metrics, summaries, and configurations. Trace
  files are omitted for size; the launch commands regenerate them.

## Camera-ready additions

### Threshold sweep

The two raw-counting readers, Global and Local count, were rerun at
thresholds three and four (`fcsg_ctx_global_t{3,4}_safe`,
`fcsg_ctx_eligraw_t{3,4}_s50_safe`) at r = .44 under 0, 10 and 20%
misattribution on the same 21 seeds, 63 work items in all. Each item also runs
Global, Local count, Soft global and Top-3 at tau = 2 and the no-memory
reference. `scripts/tau_sweep_item.py` changes only `retriever.evidence_threshold`,
which `run_experiment` copies into `graph.negative_evidence_threshold`. The
contextual writer never reads that value, so the stored evidence is unchanged.
The value used for each reader is logged in `context_policy_manifest.json`.

```text
python scripts/launch_tau_sweep.py   <supp> <out>/runs_tau_sweep 20
python scripts/analyze_tau_sweep.py  <out>/runs_tau_sweep data/factorial_full.per_seed.csv <out>/tables
```

Integrity: the tau = 2 readers reproduced 252 of 252 earlier reader, condition
and seed records exactly (Global and Top-3 at 0, 10 and 20%; Local count,
Soft global and no memory at 0 and 20%). The largest absolute difference was
0.0 in completion and 1.8e-15 in relational failure rate.

- `data/tau_sweep.per_seed.csv`: final-round completion, relational and
  missing-skill failure rates for every seed, noise level and reader.
- `data/numbers_tau.json`: levels, changes from clean, and paired contrasts
  with t intervals, including the reproduction check.
- `runs/runs_tau_sweep/`: per-item metrics, summaries, manifests and configs.

### Table corrections and additions

- `scripts/make_tables_cr.py` counts a seed as a tie when the equal-share
  difference is within 1e-9. In the submission, seed 1093 left a -1.4e-14
  floating-point residue in Soft global - Top-3 and was counted as a loss, so
  win/tie/loss changes from 5/11/5 to 5/12/4. No other row changes. The script
  also computes the order-free Shapley attribution of Global - Top-3 to raw
  counting and to widening the scope, and the misattribution changes net of
  the no-memory reference (`data/numbers_cr.json`).
- `scripts/patch_tables_cr.py` keeps the submitted table rows verbatim, applies
  the win/tie/loss correction, and appends the Shapley rows. Rerunning the
  bootstrap with a newer NumPy moves two submitted bootstrap bounds by 0.01 to
  0.02, because NumPy Generator streams are not stable across versions.
- `scripts/review_stats.py` prints the same statistics in a compact form.
