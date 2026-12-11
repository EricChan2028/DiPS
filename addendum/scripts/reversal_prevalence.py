"""Quantify context dependence of negative relations in the Stage-II benchmark.

For every seed/share, build the exact benchmark used in Stage II and ask:
  * which directed pairs (i -> j) are forbidden in at least one task;
  * whether the culprit i is ever *required* (or inside the required
    prerequisite closure) in any task, online or held-out;
  * whether any task requires both endpoints, i.e. a context in which
    blocking the pair would remove a required skill (a validity reversal).
Read-only: it never runs a policy.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

SUPP = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SUPP / "src"))

from evo_skill_graph.benchmark import build_synthetic_benchmark  # noqa: E402

SEEDS = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063,
         1069, 1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123, 1129]
SHARES = [0.20, 0.44, 0.60]


def closure_of(skills_by_id, required):
    out, stack = set(), list(required)
    while stack:
        sid = stack.pop()
        if sid in out or sid not in skills_by_id:
            continue
        out.add(sid)
        stack.extend(getattr(skills_by_id[sid], "prerequisites", ()) or ())
    return out


rows = []
for share in SHARES:
    for seed in SEEDS:
        bench = build_synthetic_benchmark(
            300, 240, seed,
            conflict_rate=0.30, substitute_rate=0.35, predicate_noise=0.30,
            relational_task_share=share, generic_relational_hazards="exclude",
        )
        by_id = {s.skill_id: s for s in bench.skills}
        tasks = list(bench.train_tasks) + list(bench.test_tasks)
        forbidden = Counter()
        required_any = set()
        closure_any = set()
        task_closures = []
        for t in tasks:
            req = set(t.required_skills)
            clo = closure_of(by_id, req)
            required_any |= req
            closure_any |= clo
            task_closures.append((req, clo))
            for pair in t.forbidden_pairs:
                forbidden[tuple(pair)] += 1
        culprits = {i for i, _ in forbidden}
        culprit_required = {i for i in culprits if i in closure_any}
        reversal_pairs = set()
        for (i, j) in forbidden:
            for req, clo in task_closures:
                if i in clo and j in clo:
                    reversal_pairs.add((i, j))
                    break
        n_relational_tasks = sum(1 for t in tasks if t.forbidden_pairs)
        kinds = Counter(
            ("decoy" if "_decoy_" in i else "core" if "_c" in i else "other")
            for i in culprits
        )
        rows.append({
            "share": share, "seed": seed,
            "tasks": len(tasks), "tasks_with_forbidden": n_relational_tasks,
            "forbidden_pairs": len(forbidden), "culprits": len(culprits),
            "culprit_kinds": dict(kinds),
            "culprits_ever_required_or_in_closure": len(culprit_required),
            "pairs_with_both_endpoints_required": len(reversal_pairs),
        })

out = Path(sys.argv[2])
out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
agg = Counter()
for r in rows:
    for k in ("forbidden_pairs", "culprits", "culprits_ever_required_or_in_closure",
              "pairs_with_both_endpoints_required", "tasks_with_forbidden", "tasks"):
        agg[k] += r[k]
kind_tot = Counter()
for r in rows:
    kind_tot.update(r["culprit_kinds"])
print(json.dumps({"n_items": len(rows), **agg, "culprit_kinds": kind_tot}, indent=1))
for share in SHARES:
    sub = [r for r in rows if r["share"] == share]
    print(share, "mean forbidden pairs", sum(r["forbidden_pairs"] for r in sub) / len(sub),
          "mean relational-task frac", sum(r["tasks_with_forbidden"] / r["tasks"] for r in sub) / len(sub))
