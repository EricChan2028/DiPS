# Phase 7A — Sealed Negative-Study Confirmation

**Date:** 2026-07-26  
**Status:** locked before any final-seed execution  
**Machine-readable authority:**
`configs/phase7_negative_confirmation_v1.json`

## Why a final confirmation is still warranted

Phase 6 did not select a method. That does not make its observed failure a
confirmatory result: its claims were formed after examining seven development
seeds. A negative paper that merely redescribes those outcomes would be
post-hoc.

Phase 7 therefore freezes every mechanism and prospectively tests a narrow
negative claim on the untouched 21-seed set. This is not another optimization
phase. There is no winner selection, no new threshold, and no path back from
the final outcomes to implementation.

At lock time, no directory matching any registered final seed
\(101,103,\ldots,199\) existed under `runs/`.

## Thesis and literature boundary

The paper thesis is:

> Persistent negative skill relations are context classifiers. Global
> relations pay false-block error when compatibility changes across tasks,
> but naive contextual relations can fragment finite evidence and pay still
> larger false-allow error.

This is not a claim that context-aware memory, conditional conflict
resolution, or harmful memory is new. MemoryAgentBench includes conflict
resolution; MemoryArena evaluates memory in interdependent agentic tasks;
MemConflict formalizes conditional conversational-memory conflicts; Xiong
et al. analyze error propagation and misaligned experience replay; and Zhao
et al. show that memory's value depends on the agent architecture. The narrow
contribution is an auditable relation-scope analysis for reusable
skill composition, with paired false-block/false-allow diagnostics and a
trace-reconstructed evidence-fragmentation mechanism.

## Frozen execution

The 21 final seeds are:

101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
179, 181, 191, 193, 197, and 199.

Each seed is run at relational shares .20, .44, and .60 with:

- H3: `fcsg_ctx_t1_s50`;
- H4: `fcsg_ctx_t2_s50`;
- H5: `fcsg_ctx_t2_s75`;
- H2: `fcsg_v2_t2`;
- H1: `skillsdag_plus`;
- H0: `fcsg`.

All runs use the already-audited 300-skill library, ten rounds, 80 online and
120 held-out tasks per round, budget five, oracle diagnosis, no diagnosis
noise, profile-only relational hazards, shared held-out items, isolated
method RNG, and `PYTHONHASHSEED=0`. The final-round seed is the analysis unit.

## Primary claim: rule out a meaningful contextual benefit

For candidate \(j\) and seed \(i\), define

\[
\Delta_{ij} =
\frac{1}{3}\sum_{r\in\{.20,.44,.60\}}
\left(S_{ijr}-S_{i,\mathrm{H0},r}\right).
\]

For each H3–H5 candidate, test

\[
H_{0j}:\mathbb{E}\Delta_j\ge .01
\quad\text{against}\quad
H_{1j}:\mathbb{E}\Delta_j<.01.
\]

The +1-point margin is the smallest benefit treated as practically meaningful:
it matches the preregistered Phase-6 missing-skill gate and is close to one
held-out item per 120-task evaluation round. Paired one-sample \(t\)-tests
use Holm correction over the three candidates at family-wise
\(\alpha=.05\). The paper's primary negative claim is confirmed only if all
three corrected tests reject.

The report will also include paired \(d_z\), two-sided 95% \(t\) intervals,
deterministic 50,000-resample paired bootstrap intervals, and margin-shifted
paired Wilcoxon tests. These are robustness summaries; they do not replace
the locked decision rule.

This estimand tests practical non-superiority, not exact equality. Failure to
reject is “inconclusive,” never evidence of equivalence.

## Mechanism claim: false blocks versus false allows

H4 (`fcsg_ctx_t2_s50`) is the frozen mechanism anchor because it passed the
development missing-skill gate while failing relation control. At share .44,
define candidate-minus-H0 differences:

- \(D_M\): combined missing-skill rate;
- \(D_R\): conflict-plus-substitute failure rate.

The registered tradeoff requires both:

\[
\mathbb{E}D_M < -.01,\qquad
\mathbb{E}D_R > +.005.
\]

Each is tested one-sided at .05. Because the scientific claim is their
conjunction, both must reject; this intersection-union rule does not inflate
the claim-level type-I error. If only one rejects, the tradeoff is not
confirmed.

The H0–H3 completion-gap change from share .20 to .60 is a named secondary
directional test and is reported regardless of result.

## Frozen fragmentation diagnostic

The evaluator-only script reconstructs each contextual graph from the
registered seed/config and saved training traces. Before every attributed
conflict/substitute update, it records whether the relevant relation is:

1. already active;
2. supported by a sufficiently similar prior context but below weighted
   evidence threshold; or
3. unsupported by any prior context meeting the similarity gate.

After replay, reconstructed active and pending signature counts must match the
logged graph metrics for every share, seed, and method. A mismatch invalidates
the diagnostic.

The development reconstruction already passed 63/63 graph instances with
zero mismatches. At share .44 it assigned H3 failures to
14.5% active / 33.7% similar-but-inactive / 51.8% no-similar-context.
For H4, the split was 6.9% / 53.9% / 39.2%. These development values motivate
the mechanism claim but are not final evidence.

The reconstruction uses public domain/query text. Evaluator-only task labels
never enter a retriever or graph update.

## Outcome-blind sequence

1. Execute all 63 registered work items without inspecting partial metrics.
2. Require `scripts/audit_phase7_final.py` to pass all artifacts, matched task
   manifests, credential checks, and frozen source hashes.
3. Require the frozen fragmentation reconstruction to match every logged
   graph count.
4. Only then run `scripts/analyze_phase7_confirmation.py`.
5. Report confirmation or inconclusiveness exactly as registered.

Failed work items may be resumed only with the identical configuration. No
seed, endpoint, candidate, or threshold may be replaced after seeing final
outcomes.

## Frozen provenance

The complete SHA-256 registry is in the machine-readable protocol. It covers
the benchmark, simulator/diagnoser, graph, retrievers, experiment runner,
launcher, final auditor, statistical analysis, and fragmentation diagnostic.
