"""Run the prospectively frozen Phase-10 statistical analysis."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
METHODS = [
    "fcsg_ctx_global_t2_safe",
    "fcsg_ctx_max_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_safe",
    "fcsg_ctx_top3_t2_s50_bypass",
    "fcsg_ctx_bayes_t2_s50_safe",
    "fcsg_ctx_bayes_hybrid_t2_s50_safe",
    "fcsg",
]
SEEDS = [
    1009, 1013, 1019, 1021, 1031, 1033, 1039,
    1049, 1051, 1061, 1063, 1069, 1087, 1091,
    1093, 1097, 1103, 1109, 1117, 1123, 1129,
]
SHARES = [0.20, 0.44, 0.60]
NOISE_LEVELS = [0.00, 0.10, 0.20]
GLOBAL = "fcsg_ctx_global_t2_safe"
MAX_SAFE = "fcsg_ctx_max_t2_s50_safe"
TOP3_SAFE = "fcsg_ctx_top3_t2_s50_safe"
TOP3_BYPASS = "fcsg_ctx_top3_t2_s50_bypass"
BAYES = "fcsg_ctx_bayes_t2_s50_safe"
HYBRID = "fcsg_ctx_bayes_hybrid_t2_s50_safe"
REFERENCE = "fcsg"
BOOTSTRAP_SAMPLES = 50000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indir",
        type=Path,
        default=Path("runs/phase10_remediation_v2"),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_value(name: str, prefix: str) -> float:
    match = re.fullmatch(rf"{prefix}_(\d+)p(\d+)", name)
    if not match:
        raise ValueError(name)
    return float(f"{match.group(1)}.{match.group(2)}")


def load_final(indir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for share_dir in sorted(indir.glob("share_*")):
        share = parse_value(share_dir.name, "share")
        for noise_dir in sorted(share_dir.glob("noise_*")):
            noise = parse_value(noise_dir.name, "noise")
            for seed_dir in sorted(noise_dir.glob("seed_*")):
                seed = int(seed_dir.name.split("_", 1)[1])
                frame = pd.read_csv(seed_dir / "eval_metrics.csv")
                final = frame[frame["round"] == frame["round"].max()]
                for _, row in final.iterrows():
                    rows.append(
                        {
                            "share": share,
                            "noise": noise,
                            "seed": seed,
                            **row.to_dict(),
                        }
                    )
    result = pd.DataFrame(rows)
    result["relation_rate"] = (
        result["conflict_rate"] + result["substitute_rate"]
    )
    return result


def mean_ci(values: np.ndarray) -> tuple[float, float]:
    mean = float(values.mean())
    if len(values) < 2 or float(values.std(ddof=1)) == 0.0:
        return mean, mean
    half = float(
        stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    )
    return mean - half, mean + half


def bootstrap_ci(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_SAMPLES, len(values)),
    )
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def one_sample_p(
    values: np.ndarray, margin: float, alternative: str
) -> tuple[float, float]:
    shifted = values - margin
    if np.allclose(shifted, shifted[0]):
        if shifted[0] == 0:
            return 0.0, 1.0
        favorable = (
            shifted[0] > 0
            if alternative == "greater"
            else shifted[0] < 0
        )
        return (
            math.copysign(float("inf"), shifted[0]),
            0.0 if favorable else 1.0,
        )
    test = stats.ttest_1samp(
        values, popmean=margin, alternative=alternative
    )
    return float(test.statistic), float(test.pvalue)


def wilcoxon_p(
    values: np.ndarray, margin: float, alternative: str
) -> float:
    shifted = values - margin
    if np.allclose(shifted, 0.0):
        return 1.0
    try:
        return float(
            stats.wilcoxon(
                shifted,
                alternative=alternative,
                zero_method="wilcox",
            ).pvalue
        )
    except ValueError:
        return float("nan")


def describe_difference(
    values: np.ndarray,
    *,
    label: str,
    margin: float,
    alternative: str,
    bootstrap_seed: int,
) -> dict:
    low, high = mean_ci(values)
    boot_low, boot_high = bootstrap_ci(values, bootstrap_seed)
    t_stat, p_value = one_sample_p(values, margin, alternative)
    paired_sd = float(values.std(ddof=1))
    return {
        "label": label,
        "n_seeds": len(values),
        "mean_difference": float(values.mean()),
        "paired_sd": paired_sd,
        "paired_dz": (
            float(values.mean() / paired_sd)
            if paired_sd > 0
            else float("nan")
        ),
        "two_sided_95_low": low,
        "two_sided_95_high": high,
        "bootstrap_95_low": boot_low,
        "bootstrap_95_high": boot_high,
        "test_margin": margin,
        "alternative": alternative,
        "t_stat": t_stat,
        "p_value": p_value,
        "wilcoxon_p": wilcoxon_p(values, margin, alternative),
    }


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def pivot_vector(
    frame: pd.DataFrame, metric: str, left: str, right: str
) -> np.ndarray:
    pivot = frame.pivot(index="seed", columns="method", values=metric)
    return (
        pivot.loc[SEEDS, left] - pivot.loc[SEEDS, right]
    ).to_numpy(dtype=float)


def equal_share_vector(
    clean: pd.DataFrame, metric: str, left: str, right: str
) -> np.ndarray:
    pivot = clean.pivot_table(
        index=["seed", "share"], columns="method", values=metric
    )
    equal = pivot.groupby("seed").mean().loc[SEEDS]
    return (equal[left] - equal[right]).to_numpy(dtype=float)


def main() -> None:
    args = parse_args()
    indir = resolve(args.indir)
    audit_path = indir / "final_audit.json"
    if not audit_path.exists():
        raise SystemExit("run the sealed Phase-10 audit first")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("passed"):
        raise SystemExit("Phase-10 audit did not pass")

    raw = load_final(indir)
    if set(raw["method"]) != set(METHODS):
        raise SystemExit("method registry differs from protocol")
    if sorted(raw["seed"].unique()) != SEEDS:
        raise SystemExit("seed registry differs from protocol")
    observed_conditions = set(
        zip(raw["share"].astype(float), raw["noise"].astype(float))
    )
    expected_conditions = {
        (0.20, 0.00),
        (0.44, 0.00),
        (0.60, 0.00),
        (0.44, 0.10),
        (0.44, 0.20),
    }
    if observed_conditions != expected_conditions:
        raise SystemExit("condition registry differs from protocol")

    summary_metrics = [
        "success_rate",
        "relation_rate",
        "missing_prereq_rate",
        "conflict_rate",
        "substitute_rate",
        "executor_mismatch_rate",
    ]
    summary = (
        raw.groupby(["share", "noise", "method"])[summary_metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary.to_csv(indir / "phase10_method_summary.csv", index=False)

    clean = raw[np.isclose(raw["noise"], 0.0)].copy()
    primary_superiority_values = equal_share_vector(
        clean, "success_rate", TOP3_SAFE, MAX_SAFE
    )
    primary_noninferiority_values = equal_share_vector(
        clean, "success_rate", TOP3_SAFE, GLOBAL
    )
    primary_superiority = describe_difference(
        primary_superiority_values,
        label="top3_safe_minus_max_safe_completion",
        margin=0.0,
        alternative="greater",
        bootstrap_seed=20261001,
    )
    primary_noninferiority = describe_difference(
        primary_noninferiority_values,
        label="top3_safe_minus_global_safe_completion",
        margin=-0.01,
        alternative="greater",
        bootstrap_seed=20261002,
    )
    primary_superiority["observed_practical_gain_gate"] = bool(
        primary_superiority["mean_difference"] >= 0.005
    )
    primary_superiority["statistical_gate"] = bool(
        primary_superiority["p_value"] < 0.05
    )
    primary_noninferiority["statistical_gate"] = bool(
        primary_noninferiority["p_value"] < 0.05
    )
    primary_confirmed = bool(
        primary_superiority["observed_practical_gain_gate"]
        and primary_superiority["statistical_gate"]
        and primary_noninferiority["statistical_gate"]
    )
    pd.DataFrame(
        [primary_superiority, primary_noninferiority]
    ).to_csv(indir / "phase10_primary_tests.csv", index=False)

    at_44 = clean[np.isclose(clean["share"], 0.44)]
    secondary_specs = [
        (
            "max_safe_minus_global_safe_completion",
            pivot_vector(
                at_44, "success_rate", MAX_SAFE, GLOBAL
            ),
            0.0,
            "less",
        ),
        (
            "top3_safe_minus_top3_bypass_completion",
            pivot_vector(
                at_44, "success_rate", TOP3_SAFE, TOP3_BYPASS
            ),
            0.0,
            "greater",
        ),
        (
            "top3_safe_minus_max_safe_relation_rate",
            pivot_vector(
                at_44, "relation_rate", TOP3_SAFE, MAX_SAFE
            ),
            0.0,
            "less",
        ),
        (
            "top3_safe_minus_max_safe_missing_rate",
            pivot_vector(
                at_44,
                "missing_prereq_rate",
                TOP3_SAFE,
                MAX_SAFE,
            ),
            0.005,
            "less",
        ),
    ]
    secondary_rows = [
        describe_difference(
            values,
            label=label,
            margin=margin,
            alternative=alternative,
            bootstrap_seed=20261100 + index,
        )
        for index, (label, values, margin, alternative)
        in enumerate(secondary_specs)
    ]
    secondary_adjusted = holm(
        [row["p_value"] for row in secondary_rows]
    )
    for row, adjusted in zip(secondary_rows, secondary_adjusted):
        row["holm_p"] = adjusted
    pd.DataFrame(secondary_rows).to_csv(
        indir / "phase10_secondary_tests.csv", index=False
    )

    sensitivity_specs = [
        (
            "bayes_minus_top3_completion",
            equal_share_vector(
                clean, "success_rate", BAYES, TOP3_SAFE
            ),
        ),
        (
            "hybrid_minus_bayes_completion",
            equal_share_vector(
                clean, "success_rate", HYBRID, BAYES
            ),
        ),
        (
            "hybrid_minus_max_completion",
            equal_share_vector(
                clean, "success_rate", HYBRID, MAX_SAFE
            ),
        ),
    ]
    sensitivity_rows = [
        describe_difference(
            values,
            label=label,
            margin=0.0,
            alternative="greater",
            bootstrap_seed=20261200 + index,
        )
        for index, (label, values) in enumerate(sensitivity_specs)
    ]
    sensitivity_adjusted = holm(
        [row["p_value"] for row in sensitivity_rows]
    )
    for row, adjusted in zip(
        sensitivity_rows, sensitivity_adjusted
    ):
        row["holm_p"] = adjusted
    pd.DataFrame(sensitivity_rows).to_csv(
        indir / "phase10_sensitivity_tests.csv", index=False
    )

    noise_rows: list[dict] = []
    clean_44 = raw[
        np.isclose(raw["share"], 0.44)
        & np.isclose(raw["noise"], 0.0)
    ]
    clean_advantage = pivot_vector(
        clean_44, "success_rate", TOP3_SAFE, MAX_SAFE
    )
    for index, noise in enumerate(NOISE_LEVELS):
        condition = raw[
            np.isclose(raw["share"], 0.44)
            & np.isclose(raw["noise"], noise)
        ]
        advantage = pivot_vector(
            condition, "success_rate", TOP3_SAFE, MAX_SAFE
        )
        row = describe_difference(
            advantage,
            label=f"top3_minus_max_at_noise_{noise:.2f}",
            margin=0.0,
            alternative="greater",
            bootstrap_seed=20261300 + index,
        )
        row["noise"] = noise
        row["degradation_from_clean"] = float(
            (advantage - clean_advantage).mean()
        )
        if noise > 0:
            degradation = describe_difference(
                advantage - clean_advantage,
                label=f"advantage_degradation_at_noise_{noise:.2f}",
                margin=-0.01,
                alternative="greater",
                bootstrap_seed=20261400 + index,
            )
            row["degradation_noninferiority_p"] = degradation[
                "p_value"
            ]
            row["degradation_noninferior_minus_1pp"] = bool(
                degradation["p_value"] < 0.05
            )
        else:
            row["degradation_noninferiority_p"] = float("nan")
            row["degradation_noninferior_minus_1pp"] = True
        noise_rows.append(row)
    pd.DataFrame(noise_rows).to_csv(
        indir / "phase10_noise_robustness.csv", index=False
    )

    pareto = (
        clean.groupby(["share", "method"])[
            ["success_rate", "relation_rate", "missing_prereq_rate"]
        ]
        .mean()
        .reset_index()
    )
    pareto.to_csv(indir / "phase10_tradeoff_table.csv", index=False)

    mechanism_confirmed = bool(
        secondary_rows[2]["p_value"] < 0.05
        and secondary_rows[3]["p_value"] < 0.05
    )
    noise_20 = next(
        row for row in noise_rows if np.isclose(row["noise"], 0.20)
    )
    decision = {
        "manifest_version": "phase10-remediation-decision-v1",
        "primary_adaptive_rescue_confirmed": primary_confirmed,
        "primary_components": {
            "top3_superior_to_max": (
                primary_superiority["statistical_gate"]
                and primary_superiority[
                    "observed_practical_gain_gate"
                ]
            ),
            "top3_noninferior_to_global_minus_1pp": (
                primary_noninferiority["statistical_gate"]
            ),
        },
        "mechanism_conjunction_confirmed": mechanism_confirmed,
        "noise_20_advantage_positive": bool(
            noise_20["p_value"] < 0.05
            and noise_20["mean_difference"] > 0
        ),
        "noise_20_degradation_noninferior_minus_1pp": bool(
            noise_20["degradation_noninferior_minus_1pp"]
        ),
        "reporting_rule": (
            "Report every registered comparison and retain the locked "
            "Phase-7 negative result regardless of this decision."
        ),
    }
    (indir / "phase10_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(
        "[phase10-analysis] "
        f"primary={primary_confirmed} "
        f"mechanism={mechanism_confirmed} "
        f"noise20_positive={decision['noise_20_advantage_positive']}"
    )


if __name__ == "__main__":
    main()
