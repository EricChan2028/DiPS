"""Quick statistics requested by the NeuroAI reviewers, from existing per-seed data only.

1. Shapley (order-symmetric) attribution of the Top-3 -> Global gap over scope x counting,
   plus both orderings, with paired t intervals over 21 seeds (equal-share completion).
2. Misattribution losses at r=.44 net of the no-memory (utility) channel.
3. Why the one-sided Top-3 > Max test moves from p=.117 (clean) to p=.030 (20%).
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv(sys.argv[1])
# the factorial rerun reproduced the sealed rows exactly; keep one copy of each
df = df.drop_duplicates(subset=["share", "noise", "seed", "method"])

R = {"max": "H7_max", "top3": "H8_top3", "glob": "H6_global",
     "soft": "N_all_weighted", "local": "N_gate_raw", "nomem": "N_no_memory"}


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(.975, n - 1) * se
    p1 = stats.t.sf(m / se, n - 1) if se > 0 else float("nan")
    return m, m - h, m + h, x.std(ddof=1), p1


def fmt(name, x):
    m, lo, hi, sd, p1 = tci(x)
    w = int((np.asarray(x) > 1e-9).sum()); t = int((np.abs(np.asarray(x)) <= 1e-9).sum()); l = len(x) - w - t
    print(f"  {name:52s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  sd={sd:.2f}  one-sided p={p1:.3f}  W/T/L={w}/{t}/{l}")


# ---------- 1. equal-share clean completion per seed ----------
clean = df[df.noise == 0.0]
eq = clean.groupby(["method", "seed"]).completion.mean().unstack(0)
assert all(clean.groupby(["method", "seed"]).size() == 3)
c = {k: eq[v] for k, v in R.items()}
print("Equal-share clean completion (21 seeds):")
for k in R:
    print(f"  {k:6s} {c[k].mean():.2f}")
print("\n1. Decomposition of Max -> Global (3.23):")
fmt("pool: Top-3 - Max", c["top3"] - c["max"])
fmt("order A, raw first: Local - Top-3", c["local"] - c["top3"])
fmt("order A, widen second: Global - Local", c["glob"] - c["local"])
fmt("order B, widen first: Soft - Top-3", c["soft"] - c["top3"])
fmt("order B, raw second: Global - Soft", c["glob"] - c["soft"])
sh_raw = 0.5 * ((c["local"] - c["top3"]) + (c["glob"] - c["soft"]))
sh_wid = 0.5 * ((c["soft"] - c["top3"]) + (c["glob"] - c["local"]))
fmt("Shapley raw counting", sh_raw)
fmt("Shapley widen scope", sh_wid)
fmt("Shapley raw - Shapley widen", sh_raw - sh_wid)
fmt("check: sum = Global - Top-3", sh_raw + sh_wid)

# per-share Shapley, for the appendix
print("\n   per share:")
for s in (0.20, 0.44, 0.60):
    q = clean[clean.share == s].pivot(index="seed", columns="method", values="completion")
    cr = 0.5 * ((q[R["local"]] - q[R["top3"]]) + (q[R["glob"]] - q[R["soft"]]))
    cw = 0.5 * ((q[R["soft"]] - q[R["top3"]]) + (q[R["glob"]] - q[R["local"]]))
    fmt(f"r={s:.2f} Shapley raw", cr)
    fmt(f"r={s:.2f} Shapley widen", cw)

# ---------- 2. misattribution, net of utility channel ----------
print("\n2. r=.44, change under 20% misattribution, and the same net of no-memory's change:")
a = df[(df.share == 0.44)].pivot_table(index=["seed"], columns=["method", "noise"], values="completion")
chg = {k: a[(v, 0.2)] - a[(v, 0.0)] for k, v in R.items()}
for k in ["glob", "local", "top3", "soft", "max", "nomem"]:
    fmt(f"change {k}", chg[k])
for k in ["glob", "local", "top3", "soft", "max"]:
    fmt(f"change {k} minus change nomem", chg[k] - chg["nomem"])
print("   net completion at 20%:")
for k in ["glob", "local", "top3", "soft", "max", "nomem"]:
    print(f"   {k:6s} {a[(R[k], 0.2)].mean():.2f}")
fmt("Global - Local at 20%", a[(R["glob"], 0.2)] - a[(R["local"], 0.2)])
fmt("Global - Top-3 at 20%", a[(R["glob"], 0.2)] - a[(R["top3"], 0.2)])
fmt("Global - Soft at 20%", a[(R["glob"], 0.2)] - a[(R["soft"], 0.2)])
fmt("Global - Max at 20%", a[(R["glob"], 0.2)] - a[(R["max"], 0.2)])

# ---------- 3. Top-3 vs Max at r=.44 across noise ----------
print("\n3. Top-3 - Max at r=.44:")
for nz in (0.0, 0.1, 0.2):
    fmt(f"noise {nz:.1f}", a[(R["top3"], nz)] - a[(R["max"], nz)])
for nz in (0.0, 0.1, 0.2):
    print(f"   noise {nz:.1f}: Max {a[(R['max'], nz)].mean():.2f}  Top-3 {a[(R['top3'], nz)].mean():.2f}")
d0 = a[(R["top3"], 0.0)] - a[(R["max"], 0.0)]
d2 = a[(R["top3"], 0.2)] - a[(R["max"], 0.2)]
fmt("(Top-3 - Max)@20% minus @0%", d2 - d0)
print("   corr of seed-level diffs clean vs 20%:", round(np.corrcoef(d0, d2)[0, 1], 3))
rel = df[(df.share == 0.44)].pivot_table(index=["seed"], columns=["method", "noise"], values="relational")
for nz in (0.0, 0.2):
    print(f"   relational noise {nz:.1f}: Max {rel[(R['max'], nz)].mean():.2f}  Top-3 {rel[(R['top3'], nz)].mean():.2f}")
mis = df[(df.share == 0.44)].pivot_table(index=["seed"], columns=["method", "noise"], values="missing")
for nz in (0.0, 0.2):
    print(f"   missing    noise {nz:.1f}: Max {mis[(R['max'], nz)].mean():.2f}  Top-3 {mis[(R['top3'], nz)].mean():.2f}")
