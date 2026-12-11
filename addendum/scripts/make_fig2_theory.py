"""Figure 2 (theory), best-paper style: sans-serif, bold labels, no grey.

(a) Proposition 1: where a context reader beats an active global reader.
(b) Proposition 2: max-bucket activation probability (birthday problem).
(c) Proposition 3: observations needed to activate, raw vs discounted.
Usage: python make_fig2_theory.py <out_pdf>
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S.apply()


def p_inactive(N: int, m: int, tau: int) -> float:
    N, m = int(N), int(m)
    poly = np.zeros(N + 1)
    poly[0] = 1.0
    base = np.array([1.0 / math.factorial(r) for r in range(min(tau, N + 1))])
    for _ in range(m):
        poly = np.convolve(poly, base)[: N + 1]
    return float(poly[N] * math.factorial(N) / float(m) ** N)


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.0, 1.05, 0.95]})

# ---------------- (a) crossover ----------------
ax = axes[0]
a = np.linspace(0, 1, 401)
t1 = 1.0 * (1 - a)
b1 = t1 / (1 + t1)
ax.fill_between(a, b1, 1, color=S.BLUE, alpha=0.13, lw=0)
ax.fill_between(a, 0, b1, color=S.ORANGE, alpha=0.13, lw=0)
for k, ls, lw in [(2.0, "--", 0.9), (1.0, "-", 1.2), (0.5, ":", 1.1)]:
    t = k * (1 - a)
    ax.plot(a, t / (1 + t), color=S.INK, ls=ls, lw=lw)
    ax.text(0.02, k / (1 + k) + 0.03, f"ratio {k:g}", fontsize=6.6, fontweight="bold", ha="left", va="bottom")
ax.text(0.62, 0.84, "context wins", fontsize=7.6, fontweight="bold", color=S.DBLUE, ha="center")
ax.text(0.36, 0.14, "global wins", fontsize=7.6, fontweight="bold", color=S.DORANGE, ha="center")
ax.plot([0, 1], [0.006, 0.006], color=S.DORANGE, lw=2.4, solid_capstyle="butt", clip_on=False)
ax.text(0.02, 0.035, "this benchmark: $\\rho$ = 0", fontsize=6.6, fontweight="bold", color=S.DORANGE, va="bottom")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Local activation probability $a$")
ax.set_ylabel("Reversal rate $\\rho$")
ax.text(0.98, 0.98, "ratio = $L_a/L_b$", transform=ax.transAxes, ha="right", va="top", fontsize=6.6, fontweight="bold")
ax.set_title("(a) When does context pay?", loc="left")
S.clean(ax)

# ---------------- (b) birthday ----------------
ax = axes[1]
Ns = np.arange(1, 13)
shades = {5: S.LBLUE, 10: S.BLUE, 20: S.DBLUE}
labat = {5: 3.0, 10: 4.6, 20: 6.6}
box = dict(boxstyle="round,pad=0.12", fc="white", ec="none")
for m, col in shades.items():
    ys = [1 - p_inactive(n, m, 2) for n in Ns]
    ax.plot(Ns, ys, color=col, lw=S.LW, marker="o", ms=S.MS)
    xl = labat[m]
    yl = float(np.interp(xl, Ns, ys))
    ax.text(xl, yl, f"m={m}", fontsize=6.6, fontweight="bold", color=col, ha="center", va="center", bbox=box)
yd = [1 - p_inactive(n, 10, 3) for n in Ns]
ax.plot(Ns, yd, color=S.BLUE, lw=S.LW, ls="--")
ax.text(9.6, float(np.interp(9.6, Ns, yd)), "m=10, discounted", fontsize=6.4, fontweight="bold", color=S.BLUE,
        ha="center", va="center", bbox=box)
ax.step([1, 2, 12], [0, 1, 1], where="post", color=S.DORANGE, lw=1.3)
ax.text(2.25, 1.03, "global", fontsize=6.8, fontweight="bold", color=S.DORANGE, ha="left", va="bottom")
x0, y0 = 3, 1 - p_inactive(3, 10, 2)
ax.plot(x0, y0, "o", ms=6.0, mfc="white", mec=S.RED, mew=1.3)
ax.set_xlabel("Failures of one pair $N$")
ax.set_ylabel("P(max reader activates)")
ax.set_xticks([1, 3, 5, 7, 9, 11])
ax.set_ylim(-0.03, 1.13)
ax.set_title("(b) Splitting is a birthday problem", loc="left")
S.clean(ax)

# ---------------- (c) discounting ----------------
ax = axes[2]
cats = ["1.0", ".67–.99", ".50–.66"]
raw = [2, 2, 2]
disc = [2, 3, 4]
x = np.arange(3)
w = 0.36
ax.bar(x - w / 2, raw, width=w, color=S.ORANGE, label="raw count", **S.BAR)
ax.bar(x + w / 2, disc, width=w, color=S.BLUE, label="discounted", **S.BAR)
for i in range(3):
    ax.text(x[i] - w / 2, raw[i] + 0.06, str(raw[i]), ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.text(x[i] + w / 2, disc[i] + 0.06, str(disc[i]), ha="center", va="bottom", fontsize=7.4, fontweight="bold")
ax.annotate("traced\nbuckets", xy=(1 + w / 2 + w / 2, 2.55), xytext=(1.64, 3.62), fontsize=6.4, fontweight="bold",
            color=S.RED, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=S.RED, lw=0.9, shrinkA=1, shrinkB=0))
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylim(0, 4.9)
ax.set_yticks([0, 1, 2, 3, 4])
ax.set_xlabel("Similarity of the buckets read")
ax.set_ylabel("Observations to activate")
ax.set_title("(c) What discounting costs", loc="left")
ax.legend(loc="upper left", fontsize=6.8, handlelength=1.0, borderaxespad=0.1)
S.clean(ax)

fig.tight_layout(pad=0.35, w_pad=1.4)
fig.savefig(sys.argv[1])
fig.savefig(sys.argv[1].replace(".pdf", ".png"), dpi=220)
print("saved", sys.argv[1], round(1 - p_inactive(3, 10, 2), 3))
