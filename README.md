# DiPS

Code and data for the paper

> **DiPS: Decomposing Evidence Loss in Context-Indexed Agent Memory**<br>
> Ziye Wang, Jianyu Xiang and Changyuan Chen<br>
> 2nd Workshop on Neuro for AI & AI for Neuro: Towards Multi-Modal Natural Intelligence (NeuroAI 2.0) at AAAI-27, archival track

LLM agents that compose reusable skills increasingly learn from failure: when two skills fail
together, the agent records the pair as a negative relation and blocks it later. Indexing that
memory by context splits the evidence for a recurring hazard across task signatures and discounts
each observation by its similarity to the new task. Holding the writer, threshold and composition
rule fixed, the paper varies only the reader along three switches, DiPS: **Di**scounting by
similarity or counting raw, **P**ooling similar signatures, and widening the **S**cope. In a
300-skill synthetic benchmark over 21 seeds, reading only the strongest similar signature costs 3.2
points of held-out completion against a global reader. Pooling recovers 1.0 of them, and an
order-free attribution splits the rest into 1.7 for raw counting and 0.5 for widening the scope.
When 20% of diagnoses blame the wrong skill, raw-counting readers lose 1.4 to 2.2 points and
discounted readers under 0.5, and a threshold sweep shows that within the similar scope a raw reader
that demands three observations matches the discounted one.

## What is here

| Folder | Contents |
|---|---|
| `supplement/` | The Code and Data Supplement exactly as submitted for review: the frozen source in `src/`, the Stage II configurations in `configs/`, 105 recorded work items with traces and replay data in `runs/phase10_remediation_v2/`, the independently frozen Stage I study in `phase7/`, protocol records in `docs/`, and `MANIFEST.sha256` with one SHA-256 digest per file. Its `README.md` was written for the anonymous review and describes the audits and full reruns. |
| `addendum/` | The analyses added after the locked study: the reader factorial (Local count, Soft global and an uncapped similar reader), the no-memory reference, and the threshold sweep of the final version, with launchers, analysis and table scripts, per-seed data and per-item run records. `addendum/README.md` lists the commands. |

The experiments are CPU-only and deterministic given the recorded seeds. No script needs a network
connection or an LLM. `supplement/src/evo_skill_graph/qwen.py` is an optional compatibility module
that no reported experiment uses.

## Setup

Python 3.11 matches the tested environment.

```text
python -m venv .venv
python -m pip install -r supplement/requirements-lock.txt
python -m pip install -e supplement
```

## Check and reproduce

Verify the frozen supplement first:

```text
python supplement/scripts/verify_supplement.py
```

The expected last line is `PASS: every manifested file matches its SHA-256 digest`. The repository
tells Git not to convert line endings (see `.gitattributes`), so the check also passes on a fresh
clone on any platform.

The audits and analyses of the locked study run from inside `supplement/`, as its README describes.
The post hoc readers are added by wrappers at import time, so the frozen source is never modified.
Pass `supplement` as the supplement root of the addendum scripts:

```text
python addendum/scripts/launch_scope_factorial.py supplement out/runs_scope_factorial 22
python addendum/scripts/launch_nomem.py           supplement out/runs_nomem 22
python addendum/scripts/analyze_factorial.py      supplement out/runs_scope_factorial out/factorial_full.json
python addendum/scripts/make_tables_cr.py         out/factorial_full.per_seed.csv out/tables
python addendum/scripts/launch_tau_sweep.py       supplement out/runs_tau_sweep 20
python addendum/scripts/analyze_tau_sweep.py      out/runs_tau_sweep out/factorial_full.per_seed.csv out/tables
```

On a 24-core workstation the factorial took about 22 minutes with 22 workers, and the threshold sweep
about 31 minutes with 20. Rerunning the locked readers inside the new work items reproduced their
sealed records exactly: 252 of 252 reader, condition and seed combinations in the factorial, and
again 252 of 252 in the threshold sweep.

## Citation

```bibtex
@inproceedings{wang2027dips,
  title     = {{DiPS}: Decomposing Evidence Loss in Context-Indexed Agent Memory},
  author    = {Wang, Ziye and Xiang, Jianyu and Chen, Changyuan},
  booktitle = {AAAI 2027 Workshop on Neuro for AI \& AI for Neuro: Towards Multi-Modal Natural Intelligence (NeuroAI 2.0)},
  year      = {2027}
}
```

The proceedings volume will be added here once it is published.

## License

The code is released under the MIT License in `LICENSE`. All tasks and skills are generated
procedurally from the recorded seeds, and no human-subject or personal data are involved.
