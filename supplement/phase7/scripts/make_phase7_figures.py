"""Generate the two submission figures for the Phase-7 relation-scope audit.

The result figure reads only audited final artifacts.  Statistical error bars
are paired over seeds.  The architecture panel is a conceptual schematic.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "phase7_final_confirmation"
OUT = ROOT / "paper_aaai" / "Figures"

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK = "#262626"
MID = "#666666"
LIGHT = "#E8E8E8"

METHOD_LABELS = {
    "fcsg_ctx_t1_s50": "H3: $\\tau$1/.50",
    "fcsg_ctx_t2_s50": "H4: $\\tau$2/.50",
    "fcsg_ctx_t2_s75": "H5: $\\tau$2/.75",
}
METHOD_COLORS = {
    "fcsg_ctx_t1_s50": BLUE,
    "fcsg_ctx_t2_s50": ORANGE,
    "fcsg_ctx_t2_s75": GREEN,
}
METHOD_SHORT = {
    "fcsg_ctx_t1_s50": "H3",
    "fcsg_ctx_t2_s50": "H4",
    "fcsg_ctx_t2_s75": "H5",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.1,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    fc: str = "white",
    ec: str = DARK,
    fontsize: float = 7.4,
    lw: float = 0.9,
    text_color: str = DARK,
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color,
        linespacing=1.15,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = MID,
    connectionstyle: str = "arc3",
    lw: float = 1.0,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=lw,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def make_architecture() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 2.85))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    ax.text(
        0.0,
        0.95,
        "a  Global relation: evidence pools quickly, scope transfers",
        weight="bold",
        fontsize=8.7,
        va="top",
    )
    rounded_box(
        ax,
        (0.02, 0.18),
        0.18,
        0.48,
        "Context A\npair $i\\!\\to\\!j$ fails",
        fc="#FDE8DF",
        ec=VERMILLION,
    )
    rounded_box(
        ax,
        (0.30, 0.18),
        0.20,
        0.48,
        "Global pool\n$n(i,j)=2$\nrelation active",
        fc="#FFF2CC",
        ec=ORANGE,
    )
    rounded_box(
        ax,
        (0.60, 0.18),
        0.18,
        0.48,
        "Context B\npair is required",
        fc="#E3F3EC",
        ec=GREEN,
    )
    rounded_box(
        ax,
        (0.84, 0.18),
        0.14,
        0.48,
        "False-block risk\nmay omit skill",
        fc="#FDE8DF",
        ec=VERMILLION,
        text_color=VERMILLION,
    )
    arrow(ax, (0.20, 0.42), (0.30, 0.42))
    arrow(ax, (0.50, 0.42), (0.60, 0.42))
    arrow(ax, (0.78, 0.42), (0.84, 0.42), color=VERMILLION)
    ax.text(0.55, 0.71, "same stored edge", color=MID, ha="center", fontsize=6.9)

    ax = axes[1]
    ax.text(
        0.0,
        0.95,
        "b  Context-indexed relation: scope narrows, evidence fragments",
        weight="bold",
        fontsize=8.7,
        va="top",
    )
    rounded_box(
        ax,
        (0.02, 0.18),
        0.18,
        0.48,
        "Related failures\nof pair $i\\!\\to\\!j$",
        fc="#FDE8DF",
        ec=VERMILLION,
    )
    for x, label in [(0.29, "$h_1$: 1.0"), (0.43, "$h_2$: 0.7"), (0.57, "$h_3$: 0.6")]:
        rounded_box(
            ax,
            (x, 0.23),
            0.11,
            0.38,
            label + "\n$<\\tau$",
            fc="#E5F0F8",
            ec=BLUE,
            fontsize=7.0,
        )
    rounded_box(
        ax,
        (0.76, 0.18),
        0.20,
        0.48,
        "No active relation\nfalse-allow risk",
        fc="#FDE8DF",
        ec=VERMILLION,
        text_color=VERMILLION,
    )
    arrow(ax, (0.20, 0.42), (0.29, 0.42))
    arrow(ax, (0.68, 0.42), (0.76, 0.42), color=VERMILLION)
    ax.text(
        0.485,
        0.72,
        "similarity-gated, weighted evidence",
        color=MID,
        ha="center",
        fontsize=6.9,
    )

    fig.subplots_adjust(left=0.015, right=0.995, top=0.99, bottom=0.02, hspace=0.22)
    save(fig, "architecture")


def load_final_metrics() -> pd.DataFrame:
    audit = json.loads((RUN / "final_audit.json").read_text(encoding="utf-8"))
    if not audit["passed"] or not audit["source_hashes_passed"]:
        raise RuntimeError("Final artifact audit did not pass")
    rows: list[pd.DataFrame] = []
    for share_dir in sorted(RUN.glob("share_*")):
        share = float(share_dir.name.split("_", 1)[1].replace("p", "."))
        for seed_dir in sorted(share_dir.glob("seed_*")):
            frame = pd.read_csv(seed_dir / "eval_metrics.csv")
            frame = frame.loc[frame["round"] == 9].copy()
            frame["share"] = share
            frame["seed"] = int(seed_dir.name.split("_", 1)[1])
            rows.append(frame)
    data = pd.concat(rows, ignore_index=True)
    expected = 21 * 3 * 6
    if len(data) != expected:
        raise RuntimeError(f"Expected {expected} final rows, found {len(data)}")
    return data


def paired_ci(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    low, high = stats.t.interval(
        0.95,
        len(values) - 1,
        loc=mean,
        scale=stats.sem(values),
    )
    return mean, float(low), float(high)


def make_results() -> None:
    data = load_final_metrics()
    frag_audit = json.loads(
        (RUN / "context_fragmentation_audit.json").read_text(encoding="utf-8")
    )
    if not frag_audit["reconstruction_passed"]:
        raise RuntimeError("Context reconstruction did not pass")
    frag = pd.read_csv(RUN / "context_fragmentation_summary.csv")

    fig, (ax0, ax1) = plt.subplots(
        1,
        2,
        figsize=(7.05, 3.15),
        gridspec_kw={"width_ratios": [0.93, 1.25]},
    )

    shares = [0.20, 0.44, 0.60]
    offsets = [-0.014, 0.0, 0.014]
    for (method, label), offset in zip(METHOD_LABELS.items(), offsets):
        means, low_err, high_err = [], [], []
        for share in shares:
            q = data.loc[np.isclose(data["share"], share)]
            pivot = q.pivot(index="seed", columns="method", values="success_rate")
            delta = (pivot[method] - pivot["fcsg"]).to_numpy() * 100
            mean, low, high = paired_ci(delta)
            means.append(mean)
            low_err.append(mean - low)
            high_err.append(high - mean)
        xpos = np.asarray(shares) + offset
        ax0.errorbar(
            xpos,
            means,
            yerr=np.vstack([low_err, high_err]),
            marker="o",
            markersize=4.0,
            capsize=2.4,
            color=METHOD_COLORS[method],
            label=label,
            zorder=3,
        )
    ax0.axhline(0, color=DARK, linewidth=0.8)
    ax0.axhline(1, color=MID, linewidth=0.7, linestyle="--")
    ax0.text(0.205, 1.16, "+1 pp benefit margin", color=MID, fontsize=6.7)
    ax0.set_xticks(shares, [".20", ".44", ".60"])
    ax0.set_xlabel("Relational-task share")
    ax0.set_ylabel("Completion difference vs H0 (pp)")
    ax0.set_title("a  Completion difference vs H0", loc="left", weight="bold")
    ax0.grid(axis="y", color=LIGHT, linewidth=0.6)
    ax0.spines[["top", "right"]].set_visible(False)
    ax0.legend(frameon=False, loc="lower left", handlelength=1.5)

    states = [
        ("no_similar_context_rate_mean", "No similar context", "#B8B8B8"),
        ("similar_but_inactive_rate_mean", "Similar, under-evidenced", SKY),
        ("active_before_rate_mean", "Active before failure", VERMILLION),
    ]
    labels: list[str] = []
    y_positions: list[float] = []
    y = 0.0
    for share in shares:
        for method in METHOD_LABELS:
            row = frag.loc[
                np.isclose(frag["share"], share) & (frag["method"] == method)
            ].iloc[0]
            left = 0.0
            for col, state_label, color in states:
                width = 100 * float(row[col])
                ax1.barh(
                    y,
                    width,
                    left=left,
                    height=0.68,
                    color=color,
                    edgecolor="white",
                    linewidth=0.35,
                    label=state_label if len(labels) == 0 else None,
                )
                if width >= 10:
                    ax1.text(
                        left + width / 2,
                        y,
                        f"{width:.0f}",
                        ha="center",
                        va="center",
                        fontsize=6.4,
                        color="white" if color == VERMILLION else DARK,
                    )
                left += width
            labels.append(f"{share:.2f}  {METHOD_SHORT[method]}")
            y_positions.append(y)
            y += 0.82
        y += 0.32
    ax1.set_yticks(y_positions, labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Relational failures by pre-update memory state (%)")
    ax1.set_title(
        "b  Failure-state reconstruction",
        loc="left",
        weight="bold",
    )
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.grid(axis="x", color=LIGHT, linewidth=0.5, zorder=0)
    handles = [
        mpl.patches.Patch(color=color, label=label)
        for _, label, color in states
    ]
    ax1.legend(
        handles=handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.31),
        ncol=3,
        columnspacing=0.9,
        handlelength=1.0,
    )

    fig.subplots_adjust(left=0.09, right=0.995, top=0.90, bottom=0.25, wspace=0.34)
    save(fig, "main_results")


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in [
        (".pdf", {}),
        (".svg", {}),
        (".png", {"dpi": 400}),
    ]:
        fig.savefig(OUT / f"{stem}{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    style()
    make_architecture()
    make_results()
    print(f"Wrote architecture and main-results figures to {OUT}")


if __name__ == "__main__":
    main()
