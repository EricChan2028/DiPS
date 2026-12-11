"""Analyze the post hoc threshold sweep (r = .44, 0/10/20% misattribution, 21 seeds).

Usage: python analyze_tau_sweep.py <runs_tau_sweep> <factorial_per_seed_csv> <out_dir>
Writes <out_dir>/tab_tau_rows.tex and <out_dir>/numbers_tau.json, and prints a summary.
Definitions follow analyze_factorial.py: final round (9), completion = 100*success_rate,
relational = 100*(conflict_rate + substitute_rate), missing = 100*missing_prereq_rate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RUNS, PERSEED, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SEEDS = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063,
         1069, 1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123, 1129]
NOISES = [0.0, 0.1, 0.2]
LAB = {
    "fcsg_ctx_global_t2_safe": ("Global", 2), "fcsg_ctx_global_t3_safe": ("Global", 3),
    "fcsg_ctx_global_t4_safe": ("Global", 4),
    "fcsg_ctx_eligraw_t2_s50_safe": ("Local count", 2), "fcsg_ctx_eligraw_t3_s50_safe": ("Local count", 3),
    "fcsg_ctx_eligraw_t4_s50_safe": ("Local count", 4),
    "fcsg_ctx_globalw_t2_safe": ("Soft global", 2), "fcsg_ctx_top3_t2_s50_safe": ("Top-3", 2),
    "fcsg_ctx_nomem_safe": ("No memory", None),
}
# existing records for the reproduction check (short names in the factorial per-seed CSV)
OLD = {"fcsg_ctx_global_t2_safe": "H6_global", "fcsg_ctx_top3_t2_s50_safe": "H8_top3",
       "fcsg_ctx_eligraw_t2_s50_safe": "N_gate_raw", "fcsg_ctx_globalw_t2_safe": "N_all_weighted",
       "fcsg_ctx_nomem_safe": "N_no_memory"}


def key(v):
    return f"{v:.2f}".replace(".", "p")


rows, missing_items = [], []
for nz in NOISES:
    for seed in SEEDS:
        p = RUNS / "share_0p44" / f"noise_{key(nz)}" / f"seed_{seed}" / "eval_metrics.csv"
        if not p.exists():
            missing_items.append((nz, seed))
            continue
        f = pd.read_csv(p)
        f = f[f["round"] == f["round"].max()]
        assert int(f["round"].max()) == 9, p
        for _, r in f.iterrows():
            rows.append({"noise": nz, "seed": seed, "method": r["method"],
                         "completion": 100 * r["success_rate"],
                         "relational": 100 * (r["conflict_rate"] + r["substitute_rate"]),
                         "missing": 100 * r["missing_prereq_rate"]})
df = pd.DataFrame(rows)
print("items found:", df.groupby(["noise", "seed"]).ngroups, "missing:", missing_items)

# ---- reproduction check against sealed / factorial / no-memory records
old = pd.read_csv(PERSEED)
old = old[np.isclose(old.share, 0.44)]
rep = []
for m, short in OLD.items():
    a = df[df.method == m].set_index(["noise", "seed"])
    b = old[old.method == short].set_index(["noise", "seed"])
    j = a.join(b, lsuffix="_new", rsuffix="_old", how="inner")
    if len(j):
        rep.append({"method": m, "rows": len(j),
                    "max_abs_completion": float((j.completion_new - j.completion_old).abs().max()),
                    "max_abs_relational": float((j.relational_new - j.relational_old).abs().max()),
                    "noises": sorted(set(j.index.get_level_values(0)))})
print("reproduction:")
for r in rep:
    print("  ", r)


def tci(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, sd=sd,
                p=float(stats.ttest_1samp(d, 0).pvalue) if sd > 0 else float("nan"),
                win=int((d > 1e-9).sum()), tie=int((np.abs(d) <= 1e-9).sum()), loss=int((d < -1e-9).sum()))


piv = {k: df.pivot_table(index="seed", columns=["method", "noise"], values=k) for k in ["completion", "relational", "missing"]}
C = piv["completion"]
num = {"reproduction": rep, "levels": {}, "changes": {}, "contrasts": {}}
order = list(LAB.keys())
for m in order:
    num["levels"][m] = {str(nz): {k: float(piv[k][(m, nz)].mean()) for k in piv} for nz in NOISES}
    num["changes"][m] = {str(nz): tci(C[(m, nz)] - C[(m, 0.0)]) for nz in (0.1, 0.2)}

pairs = {
    "Local t3 - Top-3 t2": ("fcsg_ctx_eligraw_t3_s50_safe", "fcsg_ctx_top3_t2_s50_safe"),
    "Local t4 - Top-3 t2": ("fcsg_ctx_eligraw_t4_s50_safe", "fcsg_ctx_top3_t2_s50_safe"),
    "Global t3 - Soft t2": ("fcsg_ctx_global_t3_safe", "fcsg_ctx_globalw_t2_safe"),
    "Global t4 - Soft t2": ("fcsg_ctx_global_t4_safe", "fcsg_ctx_globalw_t2_safe"),
    "Global t3 - Global t2": ("fcsg_ctx_global_t3_safe", "fcsg_ctx_global_t2_safe"),
    "Global t4 - Global t2": ("fcsg_ctx_global_t4_safe", "fcsg_ctx_global_t2_safe"),
    "Local t3 - Local t2": ("fcsg_ctx_eligraw_t3_s50_safe", "fcsg_ctx_eligraw_t2_s50_safe"),
    "Local t4 - Local t2": ("fcsg_ctx_eligraw_t4_s50_safe", "fcsg_ctx_eligraw_t2_s50_safe"),
    "Global t3 - Top-3 t2": ("fcsg_ctx_global_t3_safe", "fcsg_ctx_top3_t2_s50_safe"),
    "Global t3 - Local t2": ("fcsg_ctx_global_t3_safe", "fcsg_ctx_eligraw_t2_s50_safe"),
}
for name, (a, b) in pairs.items():
    num["contrasts"][name] = {str(nz): tci(C[(a, nz)] - C[(b, nz)]) for nz in NOISES}
    # difference in differences: change 0 -> 20% of a minus that of b
    num["contrasts"][name]["DiD 20"] = tci((C[(a, 0.2)] - C[(a, 0.0)]) - (C[(b, 0.2)] - C[(b, 0.0)]))
# best reader at each noise level
num["best"] = {str(nz): sorted(((float(C[(m, nz)].mean()), m) for m in order), reverse=True)[:4] for nz in NOISES}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "numbers_tau.json").write_text(json.dumps(num, indent=1), encoding="utf-8")


def s(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.2f}"


tex = []
for m in order:
    lab, tau = LAB[m]
    name = lab + (f", $\\tau={tau}$" if tau else "")
    lv = num["levels"][m]
    c10, c20 = num["changes"][m]["0.1"], num["changes"][m]["0.2"]
    tex.append(f"{name} & {lv['0.0']['completion']:.2f} & {s(c10['mean'])} [{s(c10['lo'])}, {s(c10['hi'])}]"
               f" & {s(c20['mean'])} [{s(c20['lo'])}, {s(c20['hi'])}] & {lv['0.2']['completion']:.2f}"
               f" & {lv['0.0']['missing']:.2f} & {lv['0.2']['missing']:.2f} \\\\")
(OUT / "tab_tau_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

print("\nlevels (completion; relational; missing) at 0 / 10 / 20%:")
for m in order:
    lv = num["levels"][m]
    print(f"  {m:30s} " + " | ".join(f"{lv[str(nz)]['completion']:.2f};{lv[str(nz)]['relational']:.2f};{lv[str(nz)]['missing']:.2f}" for nz in NOISES))
print("\nchanges from clean:")
for m in order:
    c10, c20 = num["changes"][m]["0.1"], num["changes"][m]["0.2"]
    print(f"  {m:30s} 10%: {c10['mean']:+.2f} [{c10['lo']:+.2f},{c10['hi']:+.2f}]   20%: {c20['mean']:+.2f} [{c20['lo']:+.2f},{c20['hi']:+.2f}]")
print("\ncontrasts (completion) at 0 / 10 / 20% and DiD 0->20:")
for name in pairs:
    v = num["contrasts"][name]
    print(f"  {name:24s} " + "  ".join(f"{k}: {v[k]['mean']:+.2f} [{v[k]['lo']:+.2f},{v[k]['hi']:+.2f}] W/T/L {v[k]['win']}/{v[k]['tie']}/{v[k]['loss']}" for k in ["0.0", "0.1", "0.2", "DiD 20"]))
print("\nbest four at each level:", json.dumps(num["best"], indent=1))
