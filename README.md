<div align="center">

# DiPS

### Decomposing Evidence Loss in Context-Indexed Agent Memory

**Ziye Wang**<sup>1</sup> &nbsp;·&nbsp; **Jianyu Xiang**<sup>1</sup> &nbsp;·&nbsp; **Changyuan Chen**<sup>2,3</sup>

<sup>1</sup>Eastern Michigan University &nbsp;&nbsp; <sup>2</sup>Yale University &nbsp;&nbsp; <sup>3</sup>The University of Hong Kong

**2nd Workshop on Neuro for AI & AI for Neuro (NeuroAI 2.0) at AAAI-27**

<img src="https://img.shields.io/badge/AAAI--27-NeuroAI%202.0%20Workshop-0b5cad" alt="NeuroAI 2.0 Workshop at AAAI-27">
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-2ea44f" alt="Code: MIT"></a>
<img src="https://img.shields.io/badge/data-synthetic-e8590c" alt="Data: synthetic">
<img src="https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white" alt="Python 3.11">
<img src="https://img.shields.io/badge/reruns-match%20sealed%20records-7048e8" alt="Reruns match the sealed records exactly">

[**Key findings**](#key-findings) &nbsp;·&nbsp; [**Method**](#method) &nbsp;·&nbsp; [**Results**](#main-results) &nbsp;·&nbsp; [**Quick start**](#quick-start) &nbsp;·&nbsp; [**Data**](#data) &nbsp;·&nbsp; [**Citation**](#citation)

</div>

<br>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="DiPS overview: a context-indexed writer stores each diagnosed failure under its task's signature, five readers turn the stored counts into a blocking score, and three sources of evidence loss">
</p>

> **TL;DR** &nbsp; An agent that stores each failed skill pair under its task's context splits the
> evidence for a recurring hazard across contexts and discounts it by similarity. Reading only the
> strongest similar context costs 3.2 points of held-out completion against a global reader. Pooling
> recovers 1.0 of them for free; counting raw recovers most of the rest but also lowers the bar for
> wrong lessons, and a threshold sweep shows that discounting acts as a higher evidence threshold.

## News

- **2026-12** &nbsp; DiPS is accepted for archival publication at the NeuroAI 2.0 Workshop at AAAI-27.
- **2026-12** &nbsp; The frozen code, every recorded run and the post hoc analyses, including the camera-ready threshold sweep, are released.

## Key findings

<table>
<tr>
<td width="33%" valign="top">

### Context costs evidence

A reader that trusts only its strongest similar signature completes **3.2 points** fewer held-out
tasks than a global reader, 74.52% against 77.75%. Pooling recovers **0.98** of them, and averaged
over both orders the rest splits into **1.74** for raw counting and **0.51** for widening the scope.

</td>
<td width="33%" valign="top">

### Counting sets the exposure

When **20%** of diagnoses blame the wrong skill, the two raw-counting readers lose **1.43** and
**2.18** points, while the discounted readers lose **0.28 to 0.44**, whatever their scope. Global
still completes the most tasks, 77.1%, but its lead is no longer distinguishable from zero.

</td>
<td width="33%" valign="top">

### Discounting raises the bar

Within the similar scope, a raw reader that demands **three** observations matches discounted Top-3
at every noise level, within **0.16** points. Raising Global's threshold to three cuts its loss at
20% misattribution from **2.18 to 0.60** points, at a clean cost of **2.26**.

</td>
</tr>
</table>

<details>
<summary><b>Abstract</b></summary>
<br>

LLM agents that compose reusable skills increasingly learn from failure: when two skills fail
together, the agent records the pair as a negative relation and blocks it later. Many designs index
such memory by context, storing each failure under its task's signature so that a lesson cannot
spill into unrelated contexts. However, context indexing also splits the evidence for a recurring
hazard across signatures and discounts each by its similarity to the new task, so a pair that keeps
failing may never gather enough evidence to be blocked. In this work, we measure this evidence loss.
Holding the writer, threshold, and composition rule fixed, we vary only the reader, the rule that
turns stored counts into a blocking score, along three switches that we call DiPS: **Di**scounting
by similarity or counting raw, **P**ooling similar signatures, and widening the **S**cope to all
signatures. Across 21 fresh seeds and three hazard shares, in a 300-skill benchmark where every
hazard is harmful everywhere, reading only the strongest similar signature costs 3.2 percentage
points of held-out completion relative to a global reader. Pooling recovers 1.0 of these points, and
an order-free attribution splits the rest into 1.7 for raw counting and 0.5 for widening the scope;
two elementary results explain splitting and discounting. Because context indexing is meant to
contain wrong lessons, we also test misattribution: when 20% of diagnoses blame the wrong skill,
raw-counting readers lose 1.4 to 2.2 points, whereas discounted readers lose under 0.5 whatever
their scope, although the global reader still completes the most tasks. A threshold sweep shows
why: within the similar scope, a raw reader demanding three observations matches the discounted one
at every noise level. Pooling is therefore a free repair, while the effective threshold should
follow how reliable the agent's diagnoses are.

</details>

## Method

| Step | What happens |
|:---|:---|
| **1. Compose and execute** | For each task, a retriever picks at most five of 300 skills, adds their declared prerequisites and assigns executors. Execution succeeds or fails with a diagnosed type. |
| **2. Diagnose and write** | A conflict or substitute diagnosis names a culprit *i* and a protected skill *j*. The writer adds one observation of *i* → *j* to the bucket of the failing task's public signature *h*(*x*), a set of query tokens. |
| **3. Read and decide** | A reader turns the stored counts into an evidence score for the new task, and the relation blocks *i* once the score reaches τ = 2. |
| **4. Evaluate on held-out tasks** | Held-out tasks never update memory, so held-out completion measures what the memory has already learned. |
| **① Context-indexed writer** | Signatures are compared by token-set Jaccard similarity *J*, and a bucket counts as similar when *J* ≥ 0.5. A declared prerequisite vetoes any negative update. |
| **② Reader family** | Max reads the strongest similar bucket, Top-3 sums the three most similar, and Soft global sums all buckets, each weighting a count *n* by *J*. Local count sums the similar buckets and Global all of them, both counting raw. |
| **③ Sources of evidence loss** | Splitting spreads one hazard's failures over buckets, and pooling repairs it. Discounting shrinks each observation by *J*, and raw counting repairs it. A narrow scope hides dissimilar buckets, and widening repairs it. |

## Main results

<table>
<thead>
<tr>
<th rowspan="2" align="left">Reader</th>
<th colspan="4">Completion (%) by hazard share</th>
<th colspan="2">Failures (%)</th>
</tr>
<tr>
<th>.20</th><th>.44</th><th>.60</th><th>Equal</th>
<th>Rel.</th><th>Miss.</th>
</tr>
</thead>
<tbody>
<tr><td><b>Global</b></td><td align="right"><b>70.24</b></td><td align="right"><b>79.25</b></td><td align="right"><b>83.77</b></td><td align="right"><b>77.75</b></td><td align="right"><b>1.57</b></td><td align="right">20.67</td></tr>
<tr><td>Local count<sup>†</sup></td><td align="right">69.76</td><td align="right">77.58</td><td align="right">82.58</td><td align="right">76.64</td><td align="right">2.50</td><td align="right">20.86</td></tr>
<tr><td>Top-3</td><td align="right">69.52</td><td align="right">76.19</td><td align="right">80.79</td><td align="right">75.50</td><td align="right">3.66</td><td align="right">20.83</td></tr>
<tr><td>Soft global<sup>†</sup></td><td align="right">69.44</td><td align="right">75.83</td><td align="right">80.95</td><td align="right">75.41</td><td align="right">3.69</td><td align="right">20.90</td></tr>
<tr><td>Max</td><td align="right">69.01</td><td align="right">75.71</td><td align="right">78.85</td><td align="right">74.52</td><td align="right">4.72</td><td align="right">20.75</td></tr>
<tr><td>No memory<sup>†</sup></td><td align="right">68.93</td><td align="right">75.16</td><td align="right">74.92</td><td align="right">73.00</td><td align="right">5.85</td><td align="right">21.15</td></tr>
</tbody>
</table>

**Completion** is the share of held-out tasks completed in the final round under clean attribution,
averaged over 21 fresh seeds; *Equal* weights the three hazard shares equally within each seed.
**Rel.** counts conflict and substitute failures and **Miss.** missing-skill and missing-prerequisite
failures, both at equal share. Readers marked † were added after the hash-locked comparison. The
ordering holds at every share, and the differences live almost entirely in relational failures:
Global cuts them from 5.85% without memory to 1.57%, Max only to 4.72%, while missing-skill failures
stay near 21% for every reader. The paper adds paired intervals, the misattribution experiment,
exact replay of 29,166 relational events and the threshold sweep.

<p align="center">
  <img src="assets/results.png" width="100%" alt="Results over 21 seeds">
  <br>
  <em><b>Results over 21 seeds.</b> (a) Held-out completion over training rounds, averaged over the
  three hazard shares. (b) Final completion and (c) conflict and substitute failures at each share.
  (d) What each switch gains under clean attribution and costs under 20% misattribution. (e) The
  evidence on record just before each clean relational failure. (f) The change in completion under
  20% misattribution at r = .44.</em>
</p>

<p align="center">
  <img src="assets/theory.png" width="100%" alt="The three propositions as curves">
  <br>
  <em><b>Why context costs evidence.</b> (a) Where a context reader beats an active global reader,
  for three cost ratios; the benchmark sits at ρ = 0, where global memory must win under clean
  attribution. (b) Splitting is a birthday problem: the chance that a max reader activates after
  N failures spread over m buckets, against a global reader that is certain after two.
  (c) Discounting raises the threshold: the observations a pooled reader needs, raw and discounted.</em>
</p>

## Quick start

```bash
git clone https://github.com/EricChan2028/DiPS.git
cd DiPS
python -m venv .venv && source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r supplement/requirements-lock.txt
pip install -e supplement
python addendum/scripts/smoke_test.py
```

The smoke test reruns the locked Global reader on seed 1009 at hazard share .44 with the frozen
Stage II configuration and compares all ten rounds with the sealed record. It should report
`"ok": true` with a final-round held-out completion of 0.758333 and a maximum absolute difference
of 0.0, after about half a minute on one CPU core. No step calls a network or an LLM.

## Reproducing the paper

```bash
# integrity, audits and analyses of the hash-locked study
cd supplement
python scripts/verify_supplement.py
python scripts/audit_phase10_remediation.py
python scripts/analyze_phase10_replay.py
python scripts/audit_phase10_topk_ranking.py
python scripts/analyze_phase10_remediation.py
cd ..

# post hoc reader factorial and no-memory reference (about 25 minutes with 22 workers)
python addendum/scripts/launch_scope_factorial.py supplement out/runs_scope_factorial 22
python addendum/scripts/launch_nomem.py           supplement out/runs_nomem 22
python addendum/scripts/analyze_factorial.py      supplement out/runs_scope_factorial out/factorial_full.json
python addendum/scripts/make_tables_cr.py         out/factorial_full.per_seed.csv out/tables

# camera-ready threshold sweep (about 31 minutes with 20 workers)
python addendum/scripts/launch_tau_sweep.py       supplement out/runs_tau_sweep 20
python addendum/scripts/analyze_tau_sweep.py      out/runs_tau_sweep out/factorial_full.per_seed.csv out/tables
```

The readers added after the lock are installed by wrappers at import time, so the frozen source is
never modified. Rerunning the locked readers inside the new work items reproduced their sealed
records exactly, 252 of 252 reader, condition and seed combinations in the factorial and again in
the threshold sweep. [`supplement/README.md`](supplement/README.md) describes the Stage I audits and
full reruns, and [`addendum/README.md`](addendum/README.md) the post hoc scripts and figures.

## Data

| Folder | Contents |
|:---|:---|
| `supplement/runs/phase10_remediation_v2/` | the hash-locked comparison: 105 work items, 21 fresh seeds at three clean hazard shares and at 10% and 20% misattribution, with traces, replay events and decision outputs |
| `supplement/phase7/runs/phase7_final_confirmation/` | the earlier locked study on seeds 101 to 199: 63 work items |
| `addendum/runs/runs_scope_factorial/` | the post hoc reader factorial: 84 work items |
| `addendum/runs/runs_nomem/` | the no-memory reference |
| `addendum/runs/runs_tau_sweep/` | the camera-ready threshold sweep: 63 work items |
| `addendum/data/` | final-round results for every seed and the statistics behind each table |

The benchmark is synthetic and generated from the recorded seeds: a library of 300 skills in eleven
domains, decoys that imitate core skills, and per seed disjoint pools of 240 online and 240 held-out
tasks, whose public query is the only context a reader sees. The hazard share r ∈ {.20, .44, .60}
sets the fraction of tasks built around a conflict or substitute trap. `supplement/MANIFEST.sha256`
holds one SHA-256 digest per supplement file, and `python supplement/scripts/verify_supplement.py`
should print `PASS: every manifested file matches its SHA-256 digest`.

## Repository structure

```text
DiPS/
├── supplement/                    the Code and Data Supplement as submitted for review
│   ├── src/evo_skill_graph/       frozen source: benchmark, memory graph, readers, runner
│   ├── scripts/                   integrity check, audits, analyses, Stage II launcher
│   ├── configs/                   frozen Stage II protocols
│   ├── runs/                      105 sealed work items with traces and replay data
│   ├── phase7/                    the independently frozen Stage I study
│   ├── docs/                      protocol and analysis records
│   └── MANIFEST.sha256            one SHA-256 digest per file
├── addendum/                      analyses added after the locked study
│   ├── scripts/                   reader wrappers, launchers, analyses, tables, smoke test
│   ├── data/                      per-seed results and statistics
│   └── runs/                      factorial, no-memory and threshold-sweep records
└── assets/                        figures for this page
```

## Citation

```bibtex
@inproceedings{wang2027dips,
  title     = {{DiPS}: Decomposing Evidence Loss in Context-Indexed
               Agent Memory},
  author    = {Wang, Ziye and Xiang, Jianyu and Chen, Changyuan},
  booktitle = {AAAI-27 Workshop on Neuro for AI \& AI for Neuro: Towards
               Multi-Modal Natural Intelligence (NeuroAI 2.0)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The benchmark is synthetic: every task and
skill is generated procedurally from the recorded seeds, and no human-subject or personal data are
involved.

This is research code for a controlled study of agent memory, not a production memory system.
Questions and bug reports are welcome as GitHub issues.
