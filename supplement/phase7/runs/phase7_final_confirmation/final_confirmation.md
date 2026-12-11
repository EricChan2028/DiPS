# Phase 7 sealed final confirmation

The analysis unit is the seed. Completion is averaged equally over shares .20, .44, and .60 before paired comparison. The primary family tests whether each context candidate's mean advantage over global FCSG is smaller than the preregistered +1-point practical benefit margin; Holm correction controls three comparisons.

| Context candidate | Mean | H0 mean | Δ | 95% CI | one-sided upper | Holm p | Rules out +1 pp |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `fcsg_ctx_t1_s50` | 73.88% | 75.00% | -1.12 pp | [-1.92, -0.32] | -0.46 pp | 1.011e-05 | yes |
| `fcsg_ctx_t2_s50` | 72.01% | 75.00% | -2.99 pp | [-4.10, -1.88] | -2.07 pp | 4.735e-07 | yes |
| `fcsg_ctx_t2_s75` | 72.00% | 75.00% | -3.00 pp | [-4.12, -1.89] | -2.08 pp | 4.735e-07 | yes |

Primary claim: confirmed.

Mechanism anchor (`fcsg_ctx_t2_s50` minus H0 at share .44): missing-skill difference -0.63 pp; relation-failure difference +3.93 pp. Registered tradeoff: not confirmed.

The density interaction is secondary and is reported regardless of direction. No additional method or threshold is selected from these results.
