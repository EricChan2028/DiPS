# Code and Data Supplement

This anonymous archive contains the source code, frozen configurations,
recorded experimental data, analysis scripts, and integrity instructions for
the paper's controlled study of global versus context-indexed negative
skill-relation memory.

The archive is self-contained with respect to the paper's code and data:

- no paper source, bibliography, or manuscript PDF is included;
- no external code or data repository is linked or required;
- no downloaded benchmark or model checkpoint is required;
- the reported experiments use the included synthetic generator and the
  deterministic oracle diagnoser;
- no API key or network call is required to audit or analyze the reported
  results.

The optional `qwen.py` compatibility module is part of the frozen source
dependency closure, but it was not used in either reported experiment stage.

## Archive map

- `src/`, `scripts/`, `configs/`, and `runs/phase10_remediation_v2/`:
  Stage II remediation code, frozen protocols, 105 recorded work items, replay
  data, and decision outputs.
- `phase7/`: the independently frozen Stage I source, protocols, 63 recorded
  work items, analyses, and decision outputs.
- `docs/`: protocol, implementation, mechanism, theory, trace, and top-k
  semantics records relevant to Stage II.
- `MANIFEST.sha256`: one SHA-256 digest for every other member.

All archive members are text or tabular files. Launcher logs, caches,
credentials, private paths, manuscript files, and unrelated benchmark code
are excluded.

## Environment

Use Python 3.11 for the exact tested environment (the package metadata permits
Python 3.9 or later). The experiments are CPU-only. The required Python
packages and version lower bounds are listed in `requirements.txt`;
`requirements-lock.txt` records the exact direct dependency versions used
with Python 3.11.7 for the final verification.

From the extracted archive root:

```text
python -m venv .venv
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

Package installation may use the reviewer's normal package index. It does not
retrieve this paper's source code, data, benchmark instances, or model
artifacts.

## Integrity check

Run this before any analysis:

```text
python scripts/verify_supplement.py
```

Expected final line:

```text
PASS: every manifested file matches its SHA-256 digest
```

## Stage II: audit and reproduce the reported analyses

From the extracted archive root:

```text
python scripts/audit_phase10_remediation.py
python scripts/analyze_phase10_replay.py
python scripts/audit_phase10_topk_ranking.py
python scripts/analyze_phase10_remediation.py
python scripts/make_phase10_figures.py
```

The first audit must accept all 105 work items. The independent top-k audit
must report 630 reconstructed items, 29,166 relational diagnosis states, a
maximum of three eligible buckets, zero ranking/activation disagreements, and
`passed: true`.

The registered Stage II decision is:

- pooled top-3 contextual memory exceeds max-local contextual memory by
  0.979 percentage points in mean held-out completion;
- pooled top-3 contextual memory remains 2.249 percentage points below the
  matched global reader;
- therefore the registered full adaptive-rescue conjunction is not confirmed.

The figure script writes regenerated outputs to `paper_aaai/Figures/` inside
the extracted working copy.

## Stage I: audit and reproduce the frozen confirmation

Use a fresh environment or reinstall the historical package from its
namespaced folder:

```text
cd phase7
python -m pip install -r ../requirements-lock.txt
python -m pip install -e .
python scripts/audit_phase7_final.py
python scripts/analyze_context_fragmentation.py --indir runs/phase7_final_confirmation
python scripts/analyze_phase7_confirmation.py
python scripts/make_phase7_figures.py
```

The Stage I audit must accept all 63 work items. The registered conclusion is
that all three frozen contextual candidates rule out a one-percentage-point
benefit over the global reference at equal share, while the density
interaction is positive.

## Full reruns

The stored records are sufficient for exact integrity checks and statistical
reanalysis. To regenerate Stage II trajectories in a separate output
directory:

```text
python scripts/run_phase10_remediation.py --outdir runs/phase10_reproduction --parallel 4
```

To regenerate the Stage I confirmation after changing into `phase7/`:

```text
python scripts/run_regime_map.py --outdir runs/phase7_reproduction --shares 0.20 0.44 0.60 --seeds 101 103 107 109 113 127 131 137 139 149 151 157 163 167 173 179 181 191 193 197 199 --methods fcsg_ctx_t1_s50 fcsg_ctx_t2_s50 fcsg_ctx_t2_s75 fcsg_v2_t2 skillsdag_plus fcsg --rounds 10 --tasks-per-round 80 --eval-tasks-per-round 120 --tasks-per-split 240 --library-size 300 --conflict-rate 0.30 --substitute-rate 0.35 --generic-relational-hazards exclude --budget 5 --parallel 4
```

Full reruns are substantially more expensive than the audit and analysis
commands. Use new output directories so the sealed records remain unchanged.

## Interpretation boundary

The included data come from a controlled synthetic benchmark with fixed
skills and oracle failure attribution. The archive supports the paper's
registered claims in that setting; it does not constitute evidence from a
standard interactive environment or a learned attribution system.
