"""Collect per-round held-out metrics (learning curves) and replay breakdowns.

Usage: python collect_curves.py <supp_root> <work_root> <out_dir>
Writes: curves.csv (seed, share, noise, method, round, completion, relational, missing)
        replay_breakdown.csv (method, share, category, count)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SUPP = Path(sys.argv[1])
WORK = Path(sys.argv[2])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

SHORT = {
    "fcsg_ctx_global_t2_safe": "H6_global",
    "fcsg_ctx_max_t2_s50_safe": "H7_max",
    "fcsg_ctx_top3_t2_s50_safe": "H8_top3",
    "fcsg_ctx_eligraw_t2_s50_safe": "N_gate_raw",
    "fcsg_ctx_globalw_t2_safe": "N_all_weighted",
    "fcsg_ctx_nomem_safe": "N_no_memory",
}
roots = [
    (SUPP / "runs" / "phase10_remediation_v2", {"fcsg_ctx_global_t2_safe", "fcsg_ctx_max_t2_s50_safe", "fcsg_ctx_top3_t2_s50_safe"}),
    (WORK / "runs_scope_factorial", {"fcsg_ctx_eligraw_t2_s50_safe", "fcsg_ctx_globalw_t2_safe"}),
    (WORK / "runs_nomem", {"fcsg_ctx_nomem_safe"}),
]
rows = []
for root, keep in roots:
    for p in root.glob("share_*/noise_*/seed_*/eval_metrics.csv"):
        share = float(p.parts[-4].split("_")[1].replace("p", "."))
        noise = float(p.parts[-3].split("_")[1].replace("p", "."))
        seed = int(p.parts[-2].split("_")[1])
        f = pd.read_csv(p)
        f = f[f.method.isin(keep)]
        for _, r in f.iterrows():
            rows.append({
                "seed": seed, "share": share, "noise": noise,
                "method": SHORT[r.method], "round": int(r["round"]),
                "completion": 100 * r.success_rate,
                "relational": 100 * (r.conflict_rate + r.substitute_rate),
                "missing": 100 * r.missing_prereq_rate,
            })
curves = pd.DataFrame(rows)
curves.to_csv(OUT / "curves.csv", index=False)
print("curves rows", len(curves), curves.groupby(["method", "noise"]).seed.nunique().to_dict())

# Replay: state of evidence immediately before every relational failure.
ev = pd.read_csv(SUPP / "runs" / "phase10_remediation_v2" / "phase10_replay_events.csv")
ev = ev[(ev.noise == 0.0) & ev.method.isin(["fcsg_ctx_max_t2_s50_safe", "fcsg_ctx_top3_t2_s50_safe", "fcsg_ctx_global_t2_safe"])].copy()
ev["method"] = ev.method.map(SHORT)
TAU = 2.0


def category(r):
    if r.prior_relation_signatures == 0:
        return "first"
    if r.global_weight_before < TAU:
        return "scarce"
    if r.actual_active_before:
        return "active"
    if not r.similar_seen_before:
        return "out_of_scope"
    return "split_or_discounted"


ev["category"] = ev.apply(category, axis=1)
br = ev.groupby(["method", "share", "category"]).size().rename("count").reset_index()
br.to_csv(OUT / "replay_breakdown.csv", index=False)
tot = ev.groupby(["method", "category"]).size().unstack(fill_value=0)
print(tot)
print((tot.T / tot.sum(axis=1)).T.round(3))
seeds = ev.groupby("method").seed.nunique()
print("seeds per method", seeds.to_dict())
print("events per seed-share (mean):", (ev.groupby(["method"]).size() / (21 * 3)).round(2).to_dict())
