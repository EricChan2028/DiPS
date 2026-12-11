"""Figure 3 (results), best-paper style: sans-serif, bold values, no grey.

Usage: python make_fig3_results.py <per_seed_csv> <curves_csv> <replay_events_csv> <out_pdf>
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

S.apply()
per = pd.read_csv(sys.argv[1])
cur = pd.read_csv(sys.argv[2])
ev = pd.read_csv(sys.argv[3])
out = sys.argv[4]
clean = per[per.noise == 0.0]
shares = [0.20, 0.44, 0.60]


def mci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


fig = plt.figure(figsize=(7.0, 5.15))
top = fig.add_gridspec(1, 3, left=0.074, right=0.99, top=0.872, bottom=0.6, wspace=0.36)
bot = fig.add_gridspec(1, 3, left=0.135, right=0.99, top=0.455, bottom=0.205, wspace=0.62,
                       width_ratios=[1.12, 0.95, 1.05])

# ---------------- (a) learning curves ----------------
ax = fig.add_subplot(top[0])
c0 = cur[cur.noise == 0.0]
for key, lab, col, ls, mk, filled in S.READERS:
    eq = c0[c0.method == key].groupby(["seed", "round"]).completion.mean().unstack()
    m = eq.mean(axis=0)
    h = stats.t.ppf(0.975, len(eq) - 1) * eq.std(axis=0, ddof=1) / np.sqrt(len(eq))
    x = m.index.values + 1
    ax.fill_between(x, (m - h).values, (m + h).values, color=col, alpha=0.07, lw=0)
    ax.plot(x, m.values, color=col, ls=ls, lw=S.LW, marker=mk, ms=S.MS, mfc=col if filled else "white", mew=S.MEW)
ax.set_xlabel("Training round")
ax.set_ylabel("Held-out completion (%)")
ax.set_xticks([1, 4, 7, 10])
ax.set_title("(a) Memory pays off over time", loc="left")
ax.annotate("", xy=(10.25, 77.75), xytext=(10.25, 74.52),
            arrowprops=dict(arrowstyle="<->", color=S.INK, lw=1.0))
ax.text(10.45, 76.1, "3.2", fontsize=7.6, fontweight="bold", va="center")
ax.set_xlim(0.6, 11.4)
S.clean(ax)

# ---------------- (b) completion by share ----------------
ax = fig.add_subplot(top[1])
offs = np.linspace(-0.06, 0.06, len(S.READERS))
for (key, lab, col, ls, mk, filled), off in zip(S.READERS, offs):
    ms_, hs_ = zip(*[mci(clean[(clean.method == key) & np.isclose(clean.share, s)].completion) for s in shares])
    ax.errorbar(np.array(shares) + off, ms_, yerr=hs_, color=col, ls=ls, marker=mk, ms=S.MS, lw=S.LW,
                elinewidth=S.ELW, capsize=1.0, mfc=col if filled else "white", mew=S.MEW)
ax.set_xticks(shares)
ax.set_xticklabels([".20", ".44", ".60"])
ax.set_xlabel("Hazard share $r$")
ax.set_ylabel("Final completion (%)")
ax.set_title("(b) The gap widens with hazards", loc="left")
S.clean(ax)

# ---------------- (c) relational failures ----------------
ax = fig.add_subplot(top[2])
for (key, lab, col, ls, mk, filled), off in zip(S.READERS, offs):
    ms_, hs_ = zip(*[mci(clean[(clean.method == key) & np.isclose(clean.share, s)].relational) for s in shares])
    ax.errorbar(np.array(shares) + off, ms_, yerr=hs_, color=col, ls=ls, marker=mk, ms=S.MS, lw=S.LW,
                elinewidth=S.ELW, capsize=1.0, mfc=col if filled else "white", mew=S.MEW)
ax.set_xticks(shares)
ax.set_xticklabels([".20", ".44", ".60"])
ax.set_xlabel("Hazard share $r$")
ax.set_ylabel("Conflict + substitute failures (%)")
ax.set_title("(c) Lost to repeated conflicts", loc="left")
S.clean(ax)

# shared legend
handles = [Line2D([], [], color=col, ls=ls, marker=mk, ms=3.6, lw=1.1, mfc=col if filled else "white", mew=S.MEW, label=lab)
           for key, lab, col, ls, mk, filled in S.READERS]
fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.525, 0.999), handlelength=2.6,
           columnspacing=1.5, fontsize=7.6)

# ---------------- (d) what each switch buys and costs ----------------
eqc = clean.groupby(["seed", "method"]).completion.mean().unstack()
c44 = per[np.isclose(per.share, 0.44)]


def change(m):
    a = c44[(c44.method == m) & (c44.noise == 0.0)].set_index("seed").completion
    b = c44[(c44.method == m) & np.isclose(c44.noise, 0.2)].set_index("seed").completion
    return b - a


switches = [
    ("pool", "H8_top3", "H7_max", S.BLUE),
    ("count raw, similar", "N_gate_raw", "H8_top3", S.ORANGE),
    ("count raw, all", "H6_global", "N_all_weighted", S.ORANGE),
    ("widen, discounted", "N_all_weighted", "H8_top3", S.GREEN),
    ("widen, raw", "H6_global", "N_gate_raw", S.GREEN),
]
gs_d = bot[0].subgridspec(1, 2, wspace=0.08)
axg = fig.add_subplot(gs_d[0])
axc = fig.add_subplot(gs_d[1], sharey=axg)
ys = np.arange(len(switches))[::-1]
for yi, (lab, a, b, col) in zip(ys, switches):
    m, h = mci(eqc[a] - eqc[b])
    axg.barh(yi, m, height=0.62, color=col, xerr=h, error_kw=dict(ecolor=S.INK, elinewidth=0.8, capsize=1.6), **S.BAR)
    axg.text(max(m, 0) + h + 0.12, yi, f"{m:+.2f}".replace("-", "−"), va="center", ha="left",
             fontsize=6.8, fontweight="bold")
    loss = -(change(a) - change(b))
    m2, h2 = mci(loss)
    axc.barh(yi, m2, height=0.62, color=S.tint(col, 0.45), hatch="////", hatchcolor=col,
             xerr=h2, error_kw=dict(ecolor=S.INK, elinewidth=0.8, capsize=1.6), **S.BAR)
    axc.text(max(m2, 0) + h2 + 0.12, yi, f"{m2:+.2f}".replace("-", "−"), va="center", ha="left",
             fontsize=7.0, fontweight="bold")
for ax_ in (axg, axc):
    ax_.axvline(0, color=S.INK, lw=0.8)
    S.clean(ax_)
axg.set_yticks(ys)
axg.set_yticklabels([s[0] for s in switches])
axg.set_xlim(-0.8, 5.3)
axc.set_xlim(-1.3, 5.2)
plt.setp(axc.get_yticklabels(), visible=False)
axc.tick_params(axis="y", length=0)
axg.set_xlabel("Gain, clean (pts)")
axc.set_xlabel("Extra loss, 20%\nmisattribution (pts)")
axg.set_title("(d) What each switch buys and costs", loc="left")

# ---------------- (e) evidence before each failure ----------------
ax = fig.add_subplot(bot[1])
ev = ev[ev.noise == 0.0]
names = {"fcsg_ctx_max_t2_s50_safe": "Max", "fcsg_ctx_top3_t2_s50_safe": "Top-3", "fcsg_ctx_global_t2_safe": "Global"}
ev = ev[ev.method.isin(names)].copy()


def cat(r):
    if r.prior_relation_signatures == 0:
        return 0
    if r.global_weight_before < 2:
        return 1
    if r.top3_weight_before >= 2:
        return 2
    return 3


ev["cat"] = ev.apply(cat, axis=1)
cats = ["first sighting", "too little evidence", "pooling would block", "raw or wider would block"]
ccol = [S.LVIOLET, S.LYELLOW, S.BLUE, S.ORANGE]
order = ["Global", "Top-3", "Max"]
for yi, mname in enumerate(order):
    sub = ev[ev.method.map(names) == mname]
    frac = sub.cat.value_counts(normalize=True).reindex(range(4), fill_value=0).values * 100
    left = 0.0
    for k in range(4):
        ax.barh(yi, frac[k], left=left, color=ccol[k], height=0.66, **S.BAR)
        if frac[k] > 7:
            ax.text(left + frac[k] / 2, yi, f"{frac[k]:.0f}", ha="center", va="center", fontsize=7.0,
                    fontweight="bold", color="white" if k >= 2 else S.INK)
        left += frac[k]
ax.set_yticks(range(3))
ax.set_yticklabels(order)
ax.set_xlim(0, 100)
ax.set_ylim(-0.45, 3.25)
ax.set_xticks([0, 50, 100])
ax.set_xlabel("Share of relational failures (%)")
ax.set_title("(e) Evidence before each failure", loc="left")
S.clean(ax)
ax.set_ylim(-0.45, 2.45)
leg = [plt.Rectangle((0, 0), 1, 1, facecolor=c, **S.BAR) for c in ccol]
ax.legend(leg, ["first sighting", "too little evidence", "pooling would block", "raw or wider would block"],
          loc="upper center", bbox_to_anchor=(0.42, -0.36), ncol=2, fontsize=6.7, handlelength=1.0,
          columnspacing=0.8, labelspacing=0.3, borderaxespad=0.0)
# ---------------- (f) change under misattribution ----------------
ax = fig.add_subplot(bot[2])
rows = [(k, l, c) for k, l, c, *_ in S.READERS]
ys = np.arange(len(rows))[::-1]
for yi, (key, lab, col) in zip(ys, rows):
    a = c44[(c44.method == key) & (c44.noise == 0.0)].set_index("seed").completion
    b = c44[(c44.method == key) & np.isclose(c44.noise, 0.2)].set_index("seed").completion
    m, h = mci(b - a)
    ax.barh(yi, m, height=0.6, color=col, xerr=h, error_kw=dict(ecolor=S.INK, elinewidth=0.8, capsize=1.6), **S.BAR)
    ax.text(min(m, 0) - h - 0.25, yi, f"{m:+.2f}".replace("-", "\u2212"), va="center", ha="right",
            fontsize=7.0, fontweight="bold")
ax.axvline(0, color=S.INK, lw=0.8)
ax.set_yticks(ys)
ax.set_yticklabels([r[1] for r in rows])
ax.set_xlim(-4.6, 1.2)
ax.set_xlabel("Change, 20% misattribution (pts)")
ax.set_title("(f) Under misattribution", loc="left")
S.clean(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
print("saved", out)
