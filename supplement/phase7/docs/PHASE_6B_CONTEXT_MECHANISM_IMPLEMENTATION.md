# Phase 6B — Context Mechanism Implementation

**Date:** 2026-07-26  
**Status:** implementation and smoke verification complete  
**Final seeds:** untouched

## Implemented behavior

`observable_task_context(domain, query)` constructs a deterministic sorted
token tuple from the two public retrieval inputs. It removes a fixed
boilerplate list, preserves the domain, and adds an explicit/implicit
operation marker. Its signature accepts strings rather than a `Task`, making
evaluator-only fields unavailable by construction.

For `contextual_gated` graphs, a conflict or substitute diagnosis stores:

`(relation type, culprit source, protected target, context signature) -> evidence`.

Evidence is adjusted by the existing third-skill control. A current task
activates the relation only when:

1. stored/current token-set Jaccard similarity reaches the candidate's fixed
   threshold; and
2. the maximum similarity-weighted evidence reaches the candidate's fixed
   evidence threshold.

Contextual evidence does not create a global NetworkX negative edge.
`requires` relations prevent contradictory negative storage, but empirical
`follows` observations do not globally veto it. Retrieval otherwise reuses
the Phase-5 closure-safe, source-directed, protected-target-replacement
policy.

Registered method names:

- `fcsg_ctx_t1_s50`;
- `fcsg_ctx_t2_s50`;
- `fcsg_ctx_t2_s75`.

Metrics now include active and pending context-relation signature counts.

## Verification

The protocol regression test verifies:

- two observations activate threshold-2 evidence in context A;
- the same relation is inactive in a dissimilar context B;
- context A replaces a high-scoring culprit with the protected target;
- context B retains that same skill when the relation is irrelevant;
- no global negative edge is created;
- all v2/context candidates are exactly identical at zero relational hazard;
- shared held-out items and configuration hygiene remain intact.

The six-part repository integration suite passes.

## Smoke runs

The first interface smoke used `library_size=160`. Because the benchmark
constructs 231 core skills before allocating decoys, this configuration
contained no relational decoys. It was correctly treated only as an
interface check and not interpreted.

A second smoke used the full 300-skill library, seed 211, five rounds, and
share .44. Its purpose was to ensure relational evidence was populated:

| Method | Held-out completion | Missing required | Direct relation failure | Stored structure |
|---|---:|---:|---:|---:|
| C0 `fcsg` | 77.50% | 20.00% | 2.50% | 26 global negative edges |
| `ctx-t1-s50` | 78.33% | 19.17% | 2.50% | 20 active + 3 pending context signatures |
| `ctx-t2-s50` | 75.83% | 19.17% | 5.00% | 7 active + 13 pending signatures |
| global `v2-t2` | 77.50% | 19.17% | 3.33% | 8 directed global edges |
| SkillDAG+ | 75.00% | 20.00% | 5.00% | 24 global negative edges |

This single-seed, half-length run is not efficacy evidence and will not be
used in the manuscript. It establishes that the intended storage path is
active and that all diagnostic columns are non-degenerate.

## Post-implementation hashes

- `graph.py`: `F3F2E8F80D8A27B6D650E057D49B43B95C366F2D4D0E4EC2D946EC7CB5BA8443`
- `retrievers.py`: `B5938533C09B0C852279DB22E0A9641AE76973EE069BA31E16CC1B37E8F998E4`
- `run_experiment.py`: `344AFE9F37E53F1F10756E3238A5C9C1BA10DD3E19BD151E3BFEC47B700398AD`
- `test_phase4_protocol.py`: `C19C342B9AB8F6464C62F39FE28679E949BA9C3B4AA1AE7450B2C60C92489D30`

## Next gate

Run exactly the registered 21 work items: shares .20/.44/.60 crossed with
the seven Phase-6 development seeds and six fixed methods. Audit every
artifact before outcome analysis. No final seed is permitted.

