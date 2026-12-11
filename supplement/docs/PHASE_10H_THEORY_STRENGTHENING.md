# Phase 10H: Theory Strengthening for Scope, Pooling, and Abstention

**Date:** 2026-07-27  
**Status:** derivations complete; manuscript insertion pending  
**Purpose:** answer reviewer concern R1 without overstating the depth of the
original context-free lower bound

## One-sentence role in the paper

The strengthened theory explains why context indexing creates a finite-sample
activation penalty, why broader nonnegative pooling can only enlarge the set
of active relations at a fixed memory state, and how asymmetric false-block
and false-allow costs determine an auditable abstention threshold.

The statements below are deliberately limited. They analyze a fixed pair and
a fixed evidence state. They do not prove convergence, calibration, causal
identification, or monotone end-to-end completion under policy feedback.

## 1. Relation decision with asymmetric costs

For a fixed ordered pair and query context \(x\), let

\[
q(x)=\Pr(C=1\mid X=x),
\]

where \(C=1\) means that allowing the pair is harmful. Let \(L_{\mathrm a}>0\)
be the cost of a false allow and \(L_{\mathrm b}>0\) the cost of a false
block. The conditional risks are

\[
R(\mathrm{allow}\mid x)=L_{\mathrm a}q(x),\qquad
R(\mathrm{block}\mid x)=L_{\mathrm b}[1-q(x)].
\]

Therefore, the Bayes action blocks exactly when

\[
q(x)\geq
\frac{L_{\mathrm b}}{L_{\mathrm a}+L_{\mathrm b}}.
\]

For the frozen H10/H11 operating point,
\(L_{\mathrm b}:L_{\mathrm a}=2:1\), so the decision threshold is \(2/3\).
The implementation additionally requires at least two units of local negative
evidence. The posterior mean is an auditable empirical-Bayes score, not a
demonstrated calibrated probability.

## 2. Fragmentation as an occupancy penalty

### Proposition 1 (maximum-bucket activation)

Suppose \(N\) repeated observations of a fixed pair are assigned independently
and uniformly to \(m\) context buckets. A maximum-bucket reader activates when
some bucket contains at least \(\tau\) observations. Then

\[
\Pr\!\left(\max_h n_h<\tau\right)
=
\frac{N!}{m^N}
[z^N]\left(\sum_{r=0}^{\tau-1}\frac{z^r}{r!}\right)^m,
\]

where \([z^N]\) extracts the coefficient of \(z^N\).

For the threshold-two case used by the matched Phase-10 family,

\[
\Pr\!\left(\max_h n_h\ge 2\right)
=
\begin{cases}
1-\dfrac{(m)_N}{m^N}, & 2\le N\le m,\\[6pt]
1, & N>m,
\end{cases}
\]

where \((m)_N=m!/(m-N)!\). A global reader is active for every \(N\ge2\).

### Proof

For any occupancy vector \((c_1,\ldots,c_m)\) with
\(\sum_i c_i=N\), exactly \(N!/\prod_i c_i!\) assignments produce that
vector. Summing over all vectors with \(c_i<\tau\), dividing by \(m^N\), and
using the exponential generating function gives the first formula. When
\(\tau=2\), every inactive vector has only zero-one entries, so all \(N\)
observations occupy distinct buckets. There are \((m)_N\) such assignments.
If \(N>m\), the pigeonhole principle forces a collision.

### Interpretation

For fixed \(N\), threshold-two activation becomes unlikely as the number of
possible buckets grows:

\[
\Pr(\max_h n_h\ge2)
\approx 1-\exp\!\left[-\frac{N(N-1)}{2m}\right].
\]

For example, with \(N=3\) observations and \(m=10\) equally likely buckets,
global pooling is active, but a maximum-bucket reader activates with
probability only \(1-(10\cdot9\cdot8)/10^3=0.28\). This is an illustrative
occupancy model, not a claim that the benchmark's signatures are uniform or
independent.

## 3. Nesting of fixed-state read rules

For a current context \(x\), define the nonnegative eligible contribution of
stored signature \(h\) as

\[
w_h(x)=
\mathbf 1\{J(x,h)\ge\sigma\}J(x,h)n_h.
\]

Let \(w_{(1)}\ge w_{(2)}\ge\cdots\) be the sorted contributions. The matched
read rules are

\[
E_{\max}=w_{(1)},\qquad
E_{K}=\sum_{r=1}^{K}w_{(r)},\qquad
E_{\mathrm{all}}=\sum_h w_h,\qquad
E_{\mathrm{global}}=\sum_h n_h.
\]

### Proposition 2 (activation nesting)

For every fixed memory state and threshold \(\tau\),

\[
E_{\max}\le E_K\le E_{\mathrm{all}}\le E_{\mathrm{global}},
\]

and hence

\[
\mathcal A_{\max}(\tau)\subseteq
\mathcal A_K(\tau)\subseteq
\mathcal A_{\mathrm{all}}(\tau)\subseteq
\mathcal A_{\mathrm{global}}(\tau),
\]

where \(\mathcal A\) is the set of pair-context decisions that block.

### Proof

All contributions are nonnegative, so adding eligible terms cannot reduce
evidence. Moreover, \(0\le J(x,h)\le1\), so \(w_h(x)\le n_h\) term by term.

### Boundary

This ordering is conditional on the same stored evidence. It does not imply
monotone completion across policies because a block changes the selected
skills, observed outcomes, subsequent writes, and future evidence. It does
predict the immediate trade-off tested in Phase 10: top-3 can repair max
false allows only by accepting a possible increase in false blocks. The
registered results match this direction: H8 reduces relational failures
relative to H7, while the missing-prerequisite safety margin is not
established.

## 4. Worked pooling example

Consider threshold \(\tau=2\) and three stored failure contexts for the same
ordered pair. Let the current public signature be

\[
x=\{\text{domain-web},\text{explicit},\text{authenticate},
\text{serialize},\text{deploy}\}.
\]

Each stored signature shares the first four tokens and replaces only the
last token. Its Jaccard similarity to \(x\) is therefore \(4/6=2/3\).
Assume each bucket contains one unattenuated observation. Then

\[
E_{\max}=2/3<2,\qquad
E_{\mathrm{top3}}=3(2/3)=2,\qquad
E_{\mathrm{global}}=3.
\]

The max reader allows the pair, whereas both top-3 and global readers block
it. This example is a checked illustration of the equation, not an empirical
trace. Audited trace examples are recorded separately.

## 5. How the theory maps to the evidence

| Theoretical object | Empirical counterpart | Supported inference |
|---|---|---|
| Maximum-bucket occupancy penalty | H7 max-safe and replayed max-inactive failures | Max under-pools fragmented observations |
| Bounded aggregation | H8 top-3-safe | Recovers \(+0.979\) completion points over H7 |
| All-context aggregation | H6 global-safe and replayed global coverage | Remains \(2.249\) points above H8 under clean attribution |
| Larger activation set | H8 relational vs missing outcomes | Fewer relational failures; missing-skill safety margin not confirmed |
| Cost-sensitive threshold | H10/H11 | Auditable rule, but no empirical improvement |
| Feedback boundary | Prospective trajectories plus counterfactual replay | Replay coverage is diagnostic, not a causal retraining estimate |

## 6. Manuscript insertion plan

- Keep the original context-free lower bound as one short framing theorem.
- Add Proposition 1 and its threshold-two corollary in the main theory
  section; move the general coefficient proof to the supplement if space is
  tight.
- State Proposition 2 beside the matched H6/H7/H8 read rules.
- State the asymmetric-cost threshold immediately before H10.
- Keep the fixed-state and calibration boundaries in the main text.
- Add the worked example either after the read-rule equation or in the
  supplement.

## Phase conclusion

The theoretical contribution is no longer presented as a single elementary
lower bound. The revised package provides a compact three-part explanation
that is directly testable against the experiment: context-independent
decisions incur a scope error, context partitioning creates an occupancy
penalty, and broader nonnegative pooling trades fewer false allows for a
larger block set. The Phase-10 results validate the pooling direction but
also show that the tested cost-sensitive remedy is not sufficient.
