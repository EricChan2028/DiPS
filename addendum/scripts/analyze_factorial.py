"""Analyze sealed Stage-II results plus the post hoc reader factorial.

Inputs : <supp_root> <factorial_root> <out_json>
Outputs: JSON with per-condition means, paired effects (t CI, dz, bootstrap),
         plus a per-seed CSV next to the JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SUPP = Path(sys.argv[1])
FACT = Path(sys.argv[2])
OUT = Path(sys.argv[3])

SEEDS = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063,
         1069, 1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123, 1129]
SHARES = [0.20, 0.44, 0.60]
SHORT = {
    "fcsg_ctx_global_t2_safe": "H6_global",
    "fcsg_ctx_max_t2_s50_safe": "H7_max",
    "fcsg_ctx_top3_t2_s50_safe": "H8_top3",
    "fcsg_ctx_top3_t2_s50_bypass": "H9_top3_bypass",
    "fcsg_ctx_bayes_t2_s50_safe": "H10_bayes",
    "fcsg_ctx_bayes_hybrid_t2_s50_safe": "H11_bayes_bigram",
    "fcsg": "H0_composite",
    "fcsg_ctx_eligraw_t2_s50_safe": "N_gate_raw",
    "fcsg_ctx_globalw_t2_safe": "N_all_weighted",
    "fcsg_ctx_eligw_t2_s50_safe": "N_gate_weighted_nocap",
    "fcsg_ctx_nomem_safe": "N_no_memory",
}


def key(v):
    return f"{v:.2f}".replace(".", "p")


def load(root: Path, source: str) -> pd.DataFrame:
    rows = []
    for share in SHARES:
        for noise in (0.0, 0.1, 0.2):
            for seed in SEEDS:
                p = root / f"share_{key(share)}" / f"noise_{key(noise)}" / f"seed_{seed}" / "eval_metrics.csv"
                if not p.exists():
                    continue
                f = pd.read_csv(p)
                f = f[f["round"] == f["round"].max()]
                if int(f["round"].max()) != 9:
                    continue
                for _, r in f.iterrows():
                    rows.append({
                        "source": source, "share": share, "noise": noise,
                        "seed": seed, "method": SHORT.get(r["method"], r["method"]),
                        "completion": 100 * r["success_rate"],
                        "relational": 100 * (r["conflict_rate"] + r["substitute_rate"]),
                        "missing": 100 * r["missing_prereq_rate"],
                        "executor": 100 * r["executor_mismatch_rate"],
                    })
    return pd.DataFrame(rows)


sealed = load(SUPP / "runs" / "phase10_remediation_v2", "sealed")
fact = load(FACT, "factorial")
extra_dirs = [d for d in FACT.parent.glob("runs_nomem*") if d.is_dir()]
for d in extra_dirs:
    fact = pd.concat([fact, load(d, "factorial")], ignore_index=True)

# Reproducibility check: overlapping methods must match the sealed records.
merged = fact.merge(sealed, on=["share", "noise", "seed", "method"], suffixes=("_f", "_s"))
repro = {
    "overlap_rows": int(len(merged)),
    "max_abs_diff_completion": float((merged.completion_f - merged.completion_s).abs().max()) if len(merged) else None,
    "max_abs_diff_relational": float((merged.relational_f - merged.relational_s).abs().max()) if len(merged) else None,
}

allrows = pd.concat([sealed, fact[~fact.method.isin(sealed.method.unique())]], ignore_index=True)
allrows.to_csv(OUT.with_suffix(".per_seed.csv"), index=False)


def wide(metric: str, noise: float, shares=SHARES) -> pd.DataFrame:
    sub = allrows[(allrows.noise == noise) & (allrows.share.isin(shares))]
    tab = sub.pivot_table(index=["seed", "share"], columns="method", values=metric)
    return tab


def eq_share(metric: str) -> pd.DataFrame:
    tab = wide(metric, 0.0)
    counts = tab.groupby(level="seed").count()
    means = tab.groupby(level="seed").mean()
    means[counts < 3] = np.nan
    return means


def paired(a: pd.Series, b: pd.Series, rng_seed=20261115):
    d = (a - b).dropna()
    n = len(d)
    if n < 3:
        return {"n": n}
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    rng = np.random.default_rng(rng_seed)
    boots = rng.choice(d.values, size=(50000, n), replace=True).mean(axis=1)
    p_two = float(stats.ttest_1samp(d.values, 0.0).pvalue)
    return {
        "n": n, "mean": m, "sd": sd, "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se,
        "dz": m / sd if sd > 0 else float("nan"), "p_two_sided": p_two,
        "boot_lo": float(np.percentile(boots, 2.5)), "boot_hi": float(np.percentile(boots, 97.5)),
        "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
    }


res = {"reproducibility": repro, "n_items": {}}
res["n_items"]["sealed"] = int(sealed.groupby(["share", "noise", "seed"]).ngroups)
res["n_items"]["factorial"] = int(fact.groupby(["share", "noise", "seed"]).ngroups)

# Means by condition
means = (allrows.groupby(["noise", "share", "method"])[["completion", "relational", "missing", "executor"]]
         .agg(["mean", "std", "count"]))
res["means"] = {
    f"noise{n}|share{s}|{m}": {c: float(means.loc[(n, s, m), (c, "mean")]) for c in ["completion", "relational", "missing"]}
    | {"n": int(means.loc[(n, s, m), ("completion", "count")])}
    for (n, s, m) in means.index
}

eq_c = eq_share("completion")
eq_r = eq_share("relational")
eq_m = eq_share("missing")
res["equal_share_means"] = {m: {"completion": float(eq_c[m].mean()), "relational": float(eq_r[m].mean()),
                                "missing": float(eq_m[m].mean()), "n": int(eq_c[m].notna().sum())}
                            for m in eq_c.columns}

contrasts = {
    # sealed prespecified
    "H8_top3 - H7_max": ("H8_top3", "H7_max"),
    "H8_top3 - H6_global": ("H8_top3", "H6_global"),
    "H7_max - H6_global": ("H7_max", "H6_global"),
    # factorial (post hoc)
    "N_gate_weighted_nocap - H8_top3": ("N_gate_weighted_nocap", "H8_top3"),
    "N_gate_raw - H8_top3 (remove discount, gated)": ("N_gate_raw", "H8_top3"),
    "H6_global - N_all_weighted (remove discount, all contexts)": ("H6_global", "N_all_weighted"),
    "N_all_weighted - H8_top3 (remove gate, discounted)": ("N_all_weighted", "H8_top3"),
    "H6_global - N_gate_raw (remove gate, raw)": ("H6_global", "N_gate_raw"),
    "N_gate_raw - H6_global": ("N_gate_raw", "H6_global"),
    "N_gate_raw - H7_max": ("N_gate_raw", "H7_max"),
    "N_no_memory - H6_global": ("N_no_memory", "H6_global"),
    "H7_max - N_no_memory": ("H7_max", "N_no_memory"),
    "H8_top3 - N_no_memory": ("H8_top3", "N_no_memory"),
    "H6_global - N_no_memory": ("H6_global", "N_no_memory"),
}
res["equal_share_contrasts_completion"] = {}
res["equal_share_contrasts_relational"] = {}
res["equal_share_contrasts_missing"] = {}
for name, (a, b) in contrasts.items():
    if a in eq_c.columns and b in eq_c.columns:
        res["equal_share_contrasts_completion"][name] = paired(eq_c[a], eq_c[b])
        res["equal_share_contrasts_relational"][name] = paired(eq_r[a], eq_r[b])
        res["equal_share_contrasts_missing"][name] = paired(eq_m[a], eq_m[b])

# Interaction: (G0D0 - G0D1) - (G1D0 - G1D1)
need = ["H6_global", "N_all_weighted", "N_gate_raw", "N_gate_weighted_nocap"]
if all(c in eq_c.columns for c in need):
    inter = (eq_c["H6_global"] - eq_c["N_all_weighted"]) - (eq_c["N_gate_raw"] - eq_c["N_gate_weighted_nocap"])
    res["interaction_discount_x_gate"] = paired(inter, inter * 0)

# Per-share contrasts (clean)
res["per_share"] = {}
for share in SHARES:
    tab = wide("completion", 0.0, [share]).droplevel("share")
    rel = wide("relational", 0.0, [share]).droplevel("share")
    blk = {}
    for name, (a, b) in contrasts.items():
        if a in tab.columns and b in tab.columns:
            blk[name] = {"completion": paired(tab[a], tab[b]), "relational": paired(rel[a], rel[b])}
    res["per_share"][str(share)] = blk

# Noise: r = .44, 20% corruption. Changes from clean r = .44.
res["noise"] = {}
for noise in (0.1, 0.2):
    t_noise = wide("completion", noise, [0.44]).droplevel("share")
    t_clean = wide("completion", 0.0, [0.44]).droplevel("share")
    if t_noise.empty:
        continue
    blk = {"level": {}, "change_from_clean": {}, "contrasts": {}}
    for m in t_noise.columns:
        blk["level"][m] = float(t_noise[m].mean())
        if m in t_clean.columns:
            blk["change_from_clean"][m] = paired(t_noise[m], t_clean[m])
    for name, (a, b) in contrasts.items():
        if a in t_noise.columns and b in t_noise.columns:
            blk["contrasts"][name] = paired(t_noise[a], t_noise[b])
    # Difference-in-differences: does a reader lose more than global?
    for m in t_noise.columns:
        if m != "H6_global" and m in t_clean.columns and "H6_global" in t_noise.columns:
            dd = (t_noise[m] - t_clean[m]) - (t_noise["H6_global"] - t_clean["H6_global"])
            blk["contrasts"][f"DiD {m} vs H6_global"] = paired(dd, dd * 0)
    res["noise"][str(noise)] = blk

OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({"repro": repro, "n_items": res["n_items"]}, indent=1))
print("equal-share means:")
for m, v in sorted(res["equal_share_means"].items(), key=lambda kv: -kv[1]["completion"]):
    print(f"  {m:24s} comp={v['completion']:.3f} rel={v['relational']:.3f} miss={v['missing']:.3f} n={v['n']}")
print("equal-share contrasts (completion):")
for k, v in res["equal_share_contrasts_completion"].items():
    if "mean" in v:
        print(f"  {k:62s} {v['mean']:+.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] dz={v['dz']:+.2f} p={v['p_two_sided']:.2g} n={v['n']} W/T/L={v['wins']}/{v['ties']}/{v['losses']}")
if "interaction_discount_x_gate" in res:
    v = res["interaction_discount_x_gate"]
    if "mean" in v:
        print(f"  interaction {v['mean']:+.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}]")
for noise, blk in res["noise"].items():
    print(f"noise {noise}: levels", {k: round(v, 3) for k, v in blk["level"].items()})
    for m, v in blk["change_from_clean"].items():
        if "mean" in v:
            print(f"   change {m:24s} {v['mean']:+.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] n={v['n']}")
    for k, v in blk["contrasts"].items():
        if "mean" in v:
            print(f"   {k:62s} {v['mean']:+.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] n={v['n']}")
