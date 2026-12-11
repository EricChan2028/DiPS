# Phase 10P — Top-k Semantics Reconciliation and Final Figure 1

Date: 2026-07-28  
Status: completed; citation and final PDF-security audits continue in Phase 10Q

## Outcome

The paper, frozen implementation, theory, supplementary material, and Figure 1
now use the same H8 definition:

1. discard buckets below the Jaccard gate;
2. rank the remaining buckets by decreasing Jaccard similarity, with the
   stored signature as deterministic tie-break;
3. retain at most three buckets;
4. sum their similarity-weighted negative evidence.

The previous manuscript wording instead sorted by weighted contribution.  That
wording was inconsistent with the frozen code and made the original
unconditional claim \(E_{\max}\le E_3\) false in general.

## Reconciliation audit

The frozen code is:

- `src/evo_skill_graph/graph.py`, in
  `SkillGraph.contextual_relation_weight`;
- the prospective definition is also explicit in
  `configs/phase10_remediation_v1.json` and describes H8 as the three most
  similar eligible buckets.

An evaluator-only diagnostic replay compared:

- the implemented similarity-ranked top-3 score; and
- a contribution-ranked top-3 alternative.

Audit scope and result:

- 630 reconstructed policy-condition-seed states;
- 29,166 recorded relational diagnosis states;
- maximum eligible bucket count in these states: 3;
- score disagreements: 0;
- activation disagreements at \(\tau=2\): 0;
- cases where implemented top-3 was below the max score: 0.

Therefore, the wording/theory correction does not change the frozen policy or
any reported result.  The audit is limited to recorded relational diagnosis
states, not every candidate relation queried during retrieval.

The reproducible diagnostic is:

- `scripts/audit_phase10_topk_ranking.py`;
- `runs/phase10_remediation_v2/phase10_topk_ranking_audit.json`;
- `runs/phase10_remediation_v2/phase10_topk_ranking_audit_events.csv`.

The original locked files were restored byte-for-byte after diagnosis:

- `scripts/test_phase4_protocol.py` SHA-256  
  `4A07C1B78C6EA78A7C64899186B2649339ED469D69B84BF18C90F25F3D97683A`;
- `scripts/analyze_phase10_replay.py` SHA-256  
  `FB30245976DE6A5B8D770B70F167753A29738EB885C306725C8B333F9795F8F9`.

The complete frozen Phase-10 audit then passed again: 105/105 work items,
zero errors.

## Manuscript changes

### Method

The sorted-contribution notation
\(e_{(1)}\ge e_{(2)}\ge\cdots\) was removed.  The method now defines
\(\mathcal H_3(x)\) as the three most similar eligible signatures and writes

\[
E_3=\sum_{h\in\mathcal H_3(x)} e_h(x).
\]

### Theory

The unconditional nesting lemma was replaced with correct fixed-state bounds:

\[
0\le E_{\max}\le E_{\mathrm{eligible}}\le E_{\mathrm{global}},
\qquad
0\le E_3\le E_{\mathrm{eligible}}\le E_{\mathrm{global}}.
\]

The local ordering \(E_{\max}\le E_3\) now requires a maximizing contribution
to belong to \(\mathcal H_3(x)\).  Without that membership, max and top-3 have
no unconditional ordering.

### Supplement

The policy table, formulas, proof, interpretation, and a new top-3 ranking
audit paragraph were updated to the implemented semantics.

### Layout correction

The three reader formulas initially overflowed the left column by 49.175 pt
and intruded into the right-column proof.  They were split over three lines.
The rebuilt main paper has:

- 7 pages;
- letter page size;
- no overfull boxes;
- no undefined citations or references.

## Final Figure 1

Final asset:

`paper_aaai/Figures/architecture_gpt_image2_fresh_v6.png`

- dimensions: 2048 × 768;
- aspect ratio: 2.667:1;
- SHA-256:
  `FD60C82B5A883D848E25540F421D87B4CDACFAC7D43159A49122EE9A7A343F00`;
- generated with OpenAI ImageGen/Image-2;
- integrated in `paper_aaai/method.tex`;
- compiled at full two-column width while preserving the seven-page limit.

The final design uses a decision matrix instead of multi-branch connectors.
This makes each policy’s input scope, reader, score, common threshold, and
state directly auditable:

| Policy | Input | Reader | Score | Shared test | State |
|---|---|---|---:|---:|---|
| H7 | eligible weighted buckets | max | 1.714 | \(<2\) | OFF |
| H8 | three most similar eligible buckets | sum after weighting | 4.381 | \(\ge2\) | ON |
| H6 | raw counts across every context | global sum | 5.000 | \(\ge2\) | ON |

Earlier fresh candidates were not integrated because they contained at least
one of these review-visible problems:

- H6 appeared to read only one bucket;
- H6 bypassed the shared comparator;
- H8 lacked a visible input path;
- a final skill-set icon incorrectly retained both members of an active
  negative relation;
- the image aspect ratio forced the main paper to eight pages.

## Final Image-2 prompt

```text
Create a completely new original ultra-wide scientific figure from a blank
canvas. Exact target composition: 2048×768 pixels, approximately 2.67:1
landscape banner, not square or portrait. It is Figure 1 for a top-tier AAAI
two-column paper and must fit at 7-inch width while staying under 2.8 inches
tall. Crisp vector-like editorial design, off-white background, large
print-readable text, minimal vertical padding. Navy shared structure, amber
local/OFF, teal pooled/global/ON, red only for a diagnosed negative relation.
No gradients, 3D, robots, brains, logos, citations, or decorative clutter.

Use a single horizontal row of four compact stages occupying the top 80% of
the banner, plus a shallow evidence strip occupying the bottom 20%. Keep all
key text readable; omit nonessential prose rather than increasing height.

STAGE 01, narrow column: title “01 DIAGNOSE & WRITE”. Show culprit i and
protected j with red directed relation “conflict / substitute”, and typed
observation “(z, i → j, h)”. Three tiny but readable boundary chips:
“training updates”; “held-out read-only”; “prerequisite: no negative write”.

STAGE 02, medium column: title “02 ONE SHARED MEMORY”. One container only,
with context buckets h₁, h₂, h₃; raw counts n=1, n=2, n=2; query signature x
entering from above. Storage map “(z,i,j,h) ↦ nₜᶻ(i,j,h)”. Beneath buckets
show weighted eligible contributions “1.000”, “1.714”, “1.667”. Compact rule:
“eₕ=J(x,h)·nₜᶻ(i,j,h), eligible iff J≥0.50”. Two compact scope keys: amber
“weighted eligible → H7,H8”; dashed navy “all raw counts → H6”.

STAGE 03, the widest column: title “03 READ SCOPE → SCORE → SAME τ=2 TEST”.
Draw a clean six-column, three-row decision matrix. Headers:
POLICY | INPUT | READER | SCORE | TEST | STATE.
H7: eligible weighted | maxₕ eₕ | 1.714 | <2 | OFF.
H8: 3 most similar eligible, H₃ top 3 by Jaccard |
Σₕ∈H₃ eₕ | 4.381 | ≥2 | ON.
H6: raw counts, all contexts, no Jaccard gate |
Σₕ nₜᶻ(i,j,h) | 5.000 | ≥2 | ON.
Above TEST and STATE place one shared activation rule:
“activate iff E ≥ τ, τ=2”.

STAGE 04, narrow column: title “04 SAME COMPOSER”. One box titled
“CLOSURE-SAFE COMPOSITION” with “direct pair gate”;
“if active and j retained, reject i”; “no two-hop penalties”.

BOTTOM STRIP: “AUDITED FIXED STATE — fragmentation, not trajectory
causality”; “HELD-OUT COMPLETION • 21 FRESH SEEDS • 3 CLEAN SHARES,
EQUAL-WEIGHTED”; “H8 − H7 = +0.979 pp [95% CI +0.458,+1.500]”;
“H8 − H6 = −2.249 pp [95% CI −2.896,−1.602]”.
Takeaway: “BOUNDED POOLING REPAIRS FRAGMENTATION; BROAD SCOPE STILL LEADS”.

Accuracy constraints: one writer, one memory; H8 ranks by Jaccard similarity
before weighting; H6 sums raw counts over all contexts and bypasses Jaccard;
one shared τ=2 rule; same composer; no task-success or causal claim; no
corrupted write; no extra numbers, policies, metrics, or claims.
```

