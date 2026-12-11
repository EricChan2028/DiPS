"""Generate the audited Phase-10 results figure.

The script reads only final-round artifacts after verifying the mandatory
structural/source-hash and replay gates. All uncertainty intervals use seeds
as the inferential unit.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "phase10_remediation_v2"
OUT = ROOT / "paper_aaai" / "Figures"

GLOBAL = "fcsg_ctx_global_t2_safe"
MAX = "fcsg_ctx_max_t2_s50_safe"
TOP3 = "fcsg_ctx_top3_t2_s50_safe"
BAYES = "fcsg_ctx_bayes_t2_s50_safe"
H0 = "fcsg"

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
VERMILLION = "#D55E00"
DARK = "#222222"
MID = "#707070"
GRID = "#E5E5E5"

METHOD_STYLE = {
    GLOBAL: ("Global (H6)", BLUE, "o", "-"),
    TOP3: ("Top-3 (H8)", ORANGE, "s", "-"),
    MAX: ("Max (H7)", MID, "^", "-"),
    H0: ("Composite H0", PURPLE, "D", "--"),
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def require_audits() -> None:
    final = json.loads((RUN / "final_audit.json").read_text(encoding="utf-8"))
    if (
        not final.get("passed")
        or not final.get("source_hashes_passed")
        or final.get("audited_items") != 105
    ):
        raise RuntimeError("Phase-10 structural/source-hash audit did not pass")
    replay = json.loads(
        (RUN / "phase10_replay_audit.json").read_text(encoding="utf-8")
    )
    if (
        not replay.get("reconstruction_passed")
        or replay.get("items_reconstructed") != 630
        or replay.get("relational_events") != 29166
    ):
        raise RuntimeError("Phase-10 replay audit did not pass")


def parse_decimal(label: str, prefix: str) -> float:
    return float(label.removeprefix(prefix).replace("p", "."))


def load_final_metrics() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for share_dir in sorted(RUN.glob("share_*")):
        share = parse_decimal(share_dir.name, "share_")
        for noise_dir in sorted(share_dir.glob("noise_*")):
            noise = parse_decimal(noise_dir.name, "noise_")
            for seed_dir in sorted(noise_dir.glob("seed_*")):
                frame = pd.read_csv(seed_dir / "eval_metrics.csv")
                frame = frame.loc[frame["round"] == 9].copy()
                frame["share"] = share
                frame["noise"] = noise
                frame["seed"] = int(seed_dir.name.removeprefix("seed_"))
                rows.append(frame)
    data = pd.concat(rows, ignore_index=True)
    if len(data) != 105 * 7:
        raise RuntimeError(f"Expected 735 final rows, found {len(data)}")
    counts = data.groupby(["share", "noise", "method"])["seed"].nunique()
    if not (counts == 21).all():
        raise RuntimeError("Every plotted method-condition must contain 21 seeds")
    data["relation_rate"] = data["conflict_rate"] + data["substitute_rate"]
    return data


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(np.mean(array))
    low, high = stats.t.interval(
        0.95,
        len(array) - 1,
        loc=mean,
        scale=stats.sem(array),
    )
    return mean, float(low), float(high)


def registered_effects() -> pd.DataFrame:
    primary = pd.read_csv(RUN / "phase10_primary_tests.csv").set_index("label")
    secondary = pd.read_csv(RUN / "phase10_secondary_tests.csv").set_index(
        "label"
    )
    sensitivity = pd.read_csv(
        RUN / "phase10_sensitivity_tests.csv"
    ).set_index("label")
    selections = [
        (
            "Top-3 - Max\ncompletion",
            primary.loc["top3_safe_minus_max_safe_completion"],
            ORANGE,
        ),
        (
            "Top-3 - Global\ncompletion",
            primary.loc["top3_safe_minus_global_safe_completion"],
            BLUE,
        ),
        (
            "Top-3 - Max\nrelational failures",
            secondary.loc["top3_safe_minus_max_safe_relation_rate"],
            GREEN,
        ),
        (
            "Bayes - Top-3\ncompletion",
            sensitivity.loc["bayes_minus_top3_completion"],
            VERMILLION,
        ),
    ]
    return pd.DataFrame(
        [
            {
                "label": label,
                "estimate": 100 * float(row["mean_difference"]),
                "low": 100 * float(row["two_sided_95_low"]),
                "high": 100 * float(row["two_sided_95_high"]),
                "color": color,
            }
            for label, row, color in selections
        ]
    )


def plot_mean_line(
    ax: plt.Axes,
    data: pd.DataFrame,
    method: str,
    x_col: str,
    x_values: list[float],
) -> None:
    label, color, marker, linestyle = METHOD_STYLE[method]
    means: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for x_value in x_values:
        subset = data[
            (data["method"] == method)
            & np.isclose(data[x_col], x_value)
        ]
        mean, low, high = mean_ci(100 * subset["success_rate"])
        means.append(mean)
        lower.append(mean - low)
        upper.append(high - mean)
    ax.errorbar(
        x_values,
        means,
        yerr=np.vstack([lower, upper]),
        color=color,
        marker=marker,
        linestyle=linestyle,
        markersize=3.8,
        markerfacecolor="white",
        markeredgewidth=0.9,
        capsize=2.2,
        label=label,
        zorder=3,
    )


def make_figure(data: pd.DataFrame, effects: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.05, 2.55),
        gridspec_kw={"width_ratios": [1.05, 1.18, 1.05]},
    )
    ax0, ax1, ax2 = axes

    clean = data[np.isclose(data["noise"], 0.0)]
    shares = [0.20, 0.44, 0.60]
    for method in [GLOBAL, TOP3, MAX, H0]:
        plot_mean_line(ax0, clean, method, "share", shares)
    ax0.set_xticks(shares, [".20", ".44", ".60"])
    ax0.set_xlabel("Relational-task share")
    ax0.set_ylabel("Held-out completion (%)")
    ax0.set_ylim(66, 87)
    ax0.set_title("a  Clean completion", loc="left", weight="bold")
    ax0.grid(axis="y", color=GRID, linewidth=0.55)
    ax0.spines[["top", "right"]].set_visible(False)
    ax0.legend(
        frameon=False,
        loc="upper left",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.6,
    )

    y = np.arange(len(effects))
    xerr = np.vstack(
        [
            effects["estimate"].to_numpy() - effects["low"].to_numpy(),
            effects["high"].to_numpy() - effects["estimate"].to_numpy(),
        ]
    )
    for index, row in effects.iterrows():
        ax1.errorbar(
            row["estimate"],
            index,
            xerr=np.array(
                [
                    [row["estimate"] - row["low"]],
                    [row["high"] - row["estimate"]],
                ]
            ),
            fmt="o",
            markersize=4.3,
            capsize=2.4,
            color=row["color"],
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=3,
        )
        ax1.text(
            row["estimate"] + (0.16 if row["estimate"] >= 0 else -0.16),
            index - 0.23,
            f"{row['estimate']:+.2f}",
            ha="left" if row["estimate"] >= 0 else "right",
            va="center",
            fontsize=6.3,
            color=row["color"],
        )
    ax1.axvline(0, color=DARK, linewidth=0.75)
    ax1.set_yticks(y, effects["label"])
    ax1.invert_yaxis()
    ax1.set_xlim(-3.45, 1.9)
    ax1.set_xlabel("Paired difference (pp)")
    ax1.set_title("b  Registered effects", loc="left", weight="bold")
    ax1.grid(axis="x", color=GRID, linewidth=0.55)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0)

    mid = data[np.isclose(data["share"], 0.44)]
    noises = [0.0, 0.10, 0.20]
    for method in [GLOBAL, TOP3, MAX]:
        plot_mean_line(ax2, mid, method, "noise", noises)
    ax2.set_xticks(noises, ["0", "10", "20"])
    ax2.set_xlabel("Culprit-attribution corruption (%)")
    ax2.set_ylabel("Held-out completion (%)")
    ax2.set_ylim(73, 81.5)
    ax2.set_title("c  Attribution-noise stress", loc="left", weight="bold")
    ax2.grid(axis="y", color=GRID, linewidth=0.55)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.subplots_adjust(
        left=0.073,
        right=0.995,
        top=0.90,
        bottom=0.20,
        wspace=0.43,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "phase10_results.pdf", bbox_inches="tight")
    fig.savefig(OUT / "phase10_results.svg", bbox_inches="tight")
    fig.savefig(
        OUT / "phase10_results.png",
        dpi=400,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_source_data(data: pd.DataFrame, effects: pd.DataFrame) -> None:
    raw = data[
        data["method"].isin([GLOBAL, TOP3, MAX, H0])
        & (
            np.isclose(data["noise"], 0.0)
            | np.isclose(data["share"], 0.44)
        )
    ][["share", "noise", "seed", "method", "success_rate"]].copy()
    raw.insert(0, "record_type", "seed_metric")
    raw["metric"] = "success_rate"
    raw["estimate"] = np.nan
    raw["ci_low"] = np.nan
    raw["ci_high"] = np.nan
    raw["effect_label"] = ""

    effect_rows = effects.rename(
        columns={"low": "ci_low", "high": "ci_high", "label": "effect_label"}
    ).copy()
    effect_rows.insert(0, "record_type", "registered_effect")
    effect_rows["share"] = np.nan
    effect_rows["noise"] = np.nan
    effect_rows["seed"] = np.nan
    effect_rows["method"] = ""
    effect_rows["success_rate"] = np.nan
    effect_rows["metric"] = "percentage_point_difference"
    effect_rows = effect_rows[
        [
            "record_type",
            "share",
            "noise",
            "seed",
            "method",
            "success_rate",
            "metric",
            "estimate",
            "ci_low",
            "ci_high",
            "effect_label",
        ]
    ]
    raw = raw[
        [
            "record_type",
            "share",
            "noise",
            "seed",
            "method",
            "success_rate",
            "metric",
            "estimate",
            "ci_low",
            "ci_high",
            "effect_label",
        ]
    ]
    pd.concat([raw, effect_rows], ignore_index=True).to_csv(
        OUT / "phase10_results_source.csv",
        index=False,
    )


def main() -> None:
    style()
    require_audits()
    data = load_final_metrics()
    effects = registered_effects()
    make_figure(data, effects)
    write_source_data(data, effects)
    print(f"Wrote Phase-10 results figure and source data to {OUT}")


if __name__ == "__main__":
    main()
