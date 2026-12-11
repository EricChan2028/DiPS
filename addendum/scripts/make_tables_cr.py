"""Emit LaTeX table bodies from the per-seed CSV (sealed + post hoc runs).

Camera-ready version of make_tables.py. Changes from the submission:
  * win/tie/loss counts treat |d| <= 1e-9 as a tie. The submission compared
    against exact zero, so seed 1093, whose per-share changes cancel in the
    equal-share mean, was counted as a loss for Soft global - Top-3 because of
    a -1.4e-14 floating-point residue (5/11/5 -> 5/12/4). No other row changes.
  * Shapley rows: the order-free attribution of the Top-3 -> Global gap to
    raw counting and to widening the scope, averaged over both orders.
  * numbers.json additionally stores per-share Shapley values and the
    misattribution changes net of the no-memory reference.

Usage: python make_tables_cr.py <per_seed_csv> <out_dir>
Writes: tab_main_rows.tex, tab_pershare_rows.tex, tab_factorial_rows.tex,
        tab_noise_rows.tex, numbers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

NAMES = [
    ("H6_global", "Global", False),
    ("N_gate_raw", "Local count", True),
    ("H8_top3", "Top-3", False),
    ("N_all_weighted", "Soft global", True),
    ("H7_max", "Max", False),
    ("N_no_memory", "No memory", True),
]
LOCKED_EXTRA = [
    ("H0_composite", "Composite ref."),
    ("H9_top3_bypass", "Top-3, bypass"),
    ("H10_bayes", "Bayes"),
    ("H11_bayes_bigram", "Bayes, bigrams"),
]
SHARES = [0.20, 0.44, 0.60]


def tci(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    m = d.mean()
    sd = d.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    rng = np.random.default_rng(20261115)
    boots = rng.choice(d, size=(50000, n), replace=True).mean(axis=1)
    try:
        w = stats.wilcoxon(d, zero_method="wilcox").pvalue if np.any(d != 0) else float("nan")
    except ValueError:
        w = float("nan")
    return dict(n=n, mean=m, lo=m - h, hi=m + h, dz=(m / sd if sd > 0 else float("nan")),
                blo=float(np.percentile(boots, 2.5)), bhi=float(np.percentile(boots, 97.5)),
                p=float(stats.ttest_1samp(d, 0).pvalue) if sd > 0 else float("nan"),
                wil=w, win=int((d > TOL).sum()), tie=int((np.abs(d) <= TOL).sum()),
                loss=int((d < -TOL).sum()))


TOL = 1e-9  # equal-share means of identical completion counts differ by float residue only


clean = df[df.noise == 0.0]
eq = clean.groupby(["seed", "method"])[["completion", "relational", "missing"]].mean().unstack()
per = clean.groupby(["share", "method"])[["completion", "relational", "missing"]].mean()

numbers = {}

# ---- main table rows
rows = []
for key, lab, post in NAMES:
    if key not in eq["completion"].columns:
        continue
    vals = [per.loc[(s, key), "completion"] for s in SHARES]
    e_c = eq["completion"][key].mean()
    e_r = eq["relational"][key].mean()
    e_m = eq["missing"][key].mean()
    numbers[key] = dict(per_share=vals, equal=e_c, rel=e_r, miss=e_m)
    mark = "$^\\dagger$" if post else ""
    rows.append(f"{lab}{mark} & " + " & ".join(f"{v:.2f}" for v in vals)
                + f" & {e_c:.2f} & {e_r:.2f} & {e_m:.2f} \\\\")
(out / "tab_main_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- per-share table incl. locked extras
rows = []
for key, lab in [(k, l) for k, l, _ in NAMES] + LOCKED_EXTRA:
    if key not in eq["completion"].columns:
        continue
    cells = []
    for s in SHARES:
        sub = clean[(clean.method == key) & np.isclose(clean.share, s)]
        cells.append(f"{sub.completion.mean():.2f} & {sub.relational.mean():.2f}")
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
(out / "tab_pershare_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- factorial / ladder contrasts (equal share)
contr = [
    ("Top-3 $-$ Max", "H8_top3", "H7_max", "locked"),
    ("Top-3 $-$ Global", "H8_top3", "H6_global", "locked"),
    ("Max $-$ Global", "H7_max", "H6_global", "locked"),
    ("Local count $-$ Top-3", "N_gate_raw", "H8_top3", "post hoc"),
    ("Global $-$ Soft global", "H6_global", "N_all_weighted", "post hoc"),
    ("Soft global $-$ Top-3", "N_all_weighted", "H8_top3", "post hoc"),
    ("Global $-$ Local count", "H6_global", "N_gate_raw", "post hoc"),
    ("Local count $-$ Max", "N_gate_raw", "H7_max", "post hoc"),
    ("Max $-$ No memory", "H7_max", "N_no_memory", "post hoc"),
    ("Global $-$ No memory", "H6_global", "N_no_memory", "post hoc"),
]
rows = []
numbers["contrasts"] = {}
for lab, a, b, kind in contr:
    if a not in eq["completion"].columns or b not in eq["completion"].columns:
        continue
    r = tci(eq["completion"][a] - eq["completion"][b])
    rr = tci(eq["relational"][a] - eq["relational"][b])
    numbers["contrasts"][f"{a}-{b}"] = dict(completion=r, relational=rr)
    rows.append(f"{lab} & {r['mean']:+.2f} & [{r['lo']:+.2f}, {r['hi']:+.2f}] & [{r['blo']:+.2f}, {r['bhi']:+.2f}] & {r['dz']:+.2f} & {r['win']}/{r['tie']}/{r['loss']} & {rr['mean']:+.2f} \\\\")
inter = (eq["completion"]["H6_global"] - eq["completion"]["N_all_weighted"]) - (
    eq["completion"]["N_gate_raw"] - eq["completion"]["H8_top3"])
ri = tci(inter)
numbers["interaction"] = ri
rows.append(f"Interaction & {ri['mean']:+.2f} & [{ri['lo']:+.2f}, {ri['hi']:+.2f}] & [{ri['blo']:+.2f}, {ri['bhi']:+.2f}] & {ri['dz']:+.2f} & {ri['win']}/{ri['tie']}/{ri['loss']} & -- \\\\")


def shapley(tab):
    """Order-free split of Global - Top-3 into raw counting and widening the scope."""
    raw = 0.5 * ((tab["N_gate_raw"] - tab["H8_top3"]) + (tab["H6_global"] - tab["N_all_weighted"]))
    wid = 0.5 * ((tab["N_all_weighted"] - tab["H8_top3"]) + (tab["H6_global"] - tab["N_gate_raw"]))
    return raw, wid


numbers["shapley"] = {}
sc_raw, sc_wid = shapley(eq["completion"])
sr_raw, sr_wid = shapley(eq["relational"])
for lab, c, r in [("Shapley: count raw", sc_raw, sr_raw), ("Shapley: widen scope", sc_wid, sr_wid)]:
    rc, rr = tci(c), tci(r)
    numbers["shapley"][lab] = dict(completion=rc, relational=rr)
    rows.append(f"{lab} & {rc['mean']:+.2f} & [{rc['lo']:+.2f}, {rc['hi']:+.2f}] & [{rc['blo']:+.2f}, {rc['bhi']:+.2f}] & {rc['dz']:+.2f} & {rc['win']}/{rc['tie']}/{rc['loss']} & {rr['mean']:+.2f} \\\\")
numbers["shapley"]["raw minus widen"] = tci(sc_raw - sc_wid)
numbers["shapley"]["per_share"] = {}
for s in SHARES:
    sub = clean[np.isclose(clean.share, s)].pivot_table(index="seed", columns="method", values="completion")
    a, b = shapley(sub)
    numbers["shapley"]["per_share"][str(s)] = {"count raw": tci(a), "widen scope": tci(b)}
(out / "tab_factorial_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- per-share factorial effects (completion)
numbers["per_share_contrasts"] = {}
for s in SHARES:
    sub = clean[np.isclose(clean.share, s)].pivot_table(index="seed", columns="method", values="completion")
    blk = {}
    for lab, a, b, kind in contr:
        if a in sub.columns and b in sub.columns:
            blk[f"{a}-{b}"] = tci(sub[a] - sub[b])
    numbers["per_share_contrasts"][str(s)] = blk

# ---- noise table (r = .44)
c44 = df[np.isclose(df.share, 0.44)]
rows = []
numbers["noise"] = {}
for key, lab in [(k, l) for k, l, _ in NAMES] + LOCKED_EXTRA:
    base = c44[(c44.method == key) & (c44.noise == 0.0)].set_index("seed").completion
    if base.empty:
        continue
    cells = [f"{base.mean():.2f}"]
    blk = {"clean": float(base.mean())}
    for nz in (0.1, 0.2):
        noisy = c44[(c44.method == key) & np.isclose(c44.noise, nz)].set_index("seed").completion
        if noisy.empty:
            cells.append("--")
            continue
        r = tci(noisy - base)
        blk[str(nz)] = dict(level=float(noisy.mean()), change=r)
        cells.append(f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]")
    g0 = c44[(c44.method == "H6_global") & (c44.noise == 0.0)].set_index("seed").completion
    g2 = c44[(c44.method == "H6_global") & np.isclose(c44.noise, 0.2)].set_index("seed").completion
    n2 = c44[(c44.method == key) & np.isclose(c44.noise, 0.2)].set_index("seed").completion
    if key != "H6_global" and not n2.empty:
        did = tci((n2 - base) - (g2 - g0))
        blk["did_vs_global_20"] = did
        cells.append(f"{did['mean']:+.2f} [{did['lo']:+.2f}, {did['hi']:+.2f}]")
    else:
        cells.append("--")
    numbers["noise"][key] = blk
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
(out / "tab_noise_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# changes under 20% misattribution net of the no-memory reference (the shared utility channel)
nm0 = c44[(c44.method == "N_no_memory") & (c44.noise == 0.0)].set_index("seed").completion
nm2 = c44[(c44.method == "N_no_memory") & np.isclose(c44.noise, 0.2)].set_index("seed").completion
numbers["net_of_no_memory_20"] = {}
for key, lab, _ in NAMES:
    if key == "N_no_memory":
        continue
    b0 = c44[(c44.method == key) & (c44.noise == 0.0)].set_index("seed").completion
    b2 = c44[(c44.method == key) & np.isclose(c44.noise, 0.2)].set_index("seed").completion
    if b2.empty:
        continue
    numbers["net_of_no_memory_20"][key] = tci((b2 - b0) - (nm2 - nm0))

# levels at 20% noise, and Global's lead at 20%
lv = c44[np.isclose(c44.noise, 0.2)].groupby("method").completion.mean().to_dict()
numbers["levels_noise20"] = lv
p20 = c44[np.isclose(c44.noise, 0.2)].pivot_table(index="seed", columns="method", values="completion")
numbers["global_lead_20"] = {k: tci(p20["H6_global"] - p20[k]) for k in ["N_gate_raw", "H8_top3", "N_all_weighted", "H7_max"]}
# Top-3 - Max at r = .44 under each noise level, and the change in that gap
pall = c44.pivot_table(index="seed", columns=["method", "noise"], values="completion")
numbers["top3_minus_max_44"] = {str(nz): tci(pall[("H8_top3", nz)] - pall[("H7_max", nz)]) for nz in (0.0, 0.1, 0.2)}
numbers["top3_minus_max_44"]["change 0->0.2"] = tci(
    (pall[("H8_top3", 0.2)] - pall[("H7_max", 0.2)]) - (pall[("H8_top3", 0.0)] - pall[("H7_max", 0.0)]))
(out / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: (round(v["equal"], 3) if isinstance(v, dict) and "equal" in v else None)
                  for k, v in numbers.items() if isinstance(v, dict) and "equal" in v}, indent=1))
print("levels at 20%:", {k: round(v, 3) for k, v in lv.items()})
for k, v in numbers["noise"].items():
    if "0.2" in v:
        ch = v["0.2"]["change"]
        did = v.get("did_vs_global_20")
        print(f"{k:22s} change20 {ch['mean']:+.3f} [{ch['lo']:+.3f},{ch['hi']:+.3f}]" + (
            f"  DiD {did['mean']:+.3f} [{did['lo']:+.3f},{did['hi']:+.3f}]" if did else ""))
