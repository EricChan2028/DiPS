"""Run the locked Phase-7 confirmatory statistical analysis."""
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
CONTEXT_CANDIDATES = [
    "fcsg_ctx_t1_s50",
    "fcsg_ctx_t2_s50",
    "fcsg_ctx_t2_s75",
]
REFERENCE = "fcsg"
BASELINE = "skillsdag_plus"
GLOBAL_CONTROL = "fcsg_v2_t2"
SHARES = [0.20, 0.44, 0.60]
SEEDS = [
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
]
BENEFIT_MARGIN = 0.010
MISSING_MARGIN = -0.010
RELATION_MARGIN = 0.005
BOOTSTRAP_SAMPLES = 50000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indir",
        type=Path,
        default=Path("runs/phase7_final_confirmation"),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_share(path: Path) -> float:
    match = re.fullmatch(r"share_(\d+)p(\d+)", path.name)
    if not match:
        raise ValueError(path.name)
    return float(f"{match.group(1)}.{match.group(2)}")


def load_final(indir: Path) -> pd.DataFrame:
    records: list[dict] = []
    for share_dir in sorted(indir.glob("share_*")):
        share = parse_share(share_dir)
        if share not in SHARES:
            continue
        for seed_dir in sorted(share_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_", 1)[1])
            frame = pd.read_csv(seed_dir / "eval_metrics.csv")
            final = frame[frame["round"] == frame["round"].max()]
            for _, row in final.iterrows():
                records.append(
                    {"share": share, "seed": seed, **row.to_dict()}
                )
    return pd.DataFrame(records)


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def mean_ci(
    values: np.ndarray, confidence: float = 0.95
) -> tuple[float, float]:
    mean = float(values.mean())
    se = float(stats.sem(values))
    critical = float(
        stats.t.ppf((1.0 + confidence) / 2.0, len(values) - 1)
    )
    return mean - critical * se, mean + critical * se


def upper_one_sided(values: np.ndarray, confidence: float = 0.95) -> float:
    return float(
        values.mean()
        + stats.t.ppf(confidence, len(values) - 1) * stats.sem(values)
    )


def lower_one_sided(values: np.ndarray, confidence: float = 0.95) -> float:
    return float(
        values.mean()
        - stats.t.ppf(confidence, len(values) - 1) * stats.sem(values)
    )


def bootstrap_ci(
    values: np.ndarray, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_SAMPLES, len(values)),
    )
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def paired_vector(
    table: pd.DataFrame,
    metric: str,
    left: str,
    right: str,
) -> np.ndarray:
    pivot = table.pivot(index="seed", columns="method", values=metric)
    return (
        pivot.loc[SEEDS, left] - pivot.loc[SEEDS, right]
    ).to_numpy(dtype=float)


def main() -> None:
    args = parse_args()
    indir = resolve(args.indir)
    audit_path = indir / "final_audit.json"
    if not audit_path.exists():
        raise SystemExit("run the sealed final audit before analysis")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("passed"):
        raise SystemExit("sealed final audit did not pass")

    raw = load_final(indir)
    expected_methods = set(
        CONTEXT_CANDIDATES
        + [REFERENCE, BASELINE, GLOBAL_CONTROL]
    )
    if set(raw["method"]) != expected_methods:
        raise SystemExit("method registry differs from locked protocol")
    if sorted(raw["seed"].unique()) != SEEDS:
        raise SystemExit("seed registry differs from locked protocol")
    if sorted(raw["share"].unique()) != SHARES:
        raise SystemExit("share registry differs from locked protocol")

    method_summary = (
        raw.groupby(["share", "method"])["success_rate"]
        .agg(["mean", "std"])
        .reset_index()
    )
    method_summary.to_csv(indir / "final_method_summary.csv", index=False)

    seed_share = raw.pivot_table(
        index=["seed", "share"],
        columns="method",
        values="success_rate",
    )
    equal_share = (
        seed_share.groupby("seed").mean().loc[SEEDS]
    )
    primary_rows: list[dict] = []
    raw_p: list[float] = []
    for index, candidate in enumerate(CONTEXT_CANDIDATES):
        differences = (
            equal_share[candidate] - equal_share[REFERENCE]
        ).to_numpy(dtype=float)
        test = stats.ttest_1samp(
            differences,
            popmean=BENEFIT_MARGIN,
            alternative="less",
        )
        wilcoxon = stats.wilcoxon(
            differences - BENEFIT_MARGIN,
            alternative="less",
            zero_method="wilcox",
        )
        low, high = mean_ci(differences)
        boot_low, boot_high = bootstrap_ci(
            differences, 20260726 + index
        )
        raw_p.append(float(test.pvalue))
        primary_rows.append(
            {
                "candidate": candidate,
                "n_seeds": len(differences),
                "candidate_mean": float(equal_share[candidate].mean()),
                "reference_mean": float(equal_share[REFERENCE].mean()),
                "candidate_minus_reference": float(differences.mean()),
                "paired_sd": float(differences.std(ddof=1)),
                "paired_dz": (
                    float(differences.mean() / differences.std(ddof=1))
                    if differences.std(ddof=1) > 0
                    else float("nan")
                ),
                "two_sided_95_low": low,
                "two_sided_95_high": high,
                "bootstrap_95_low": boot_low,
                "bootstrap_95_high": boot_high,
                "one_sided_95_upper": upper_one_sided(differences),
                "benefit_margin": BENEFIT_MARGIN,
                "t_non_superiority": float(test.statistic),
                "p_non_superiority_raw": float(test.pvalue),
                "p_non_superiority_holm": float("nan"),
                "wilcoxon_p_non_superiority": float(wilcoxon.pvalue),
                "rules_out_one_point_benefit": False,
            }
        )
    adjusted = holm(raw_p)
    for row, corrected in zip(primary_rows, adjusted):
        row["p_non_superiority_holm"] = corrected
        row["rules_out_one_point_benefit"] = corrected < 0.05
    primary = pd.DataFrame(primary_rows)
    primary.to_csv(
        indir / "primary_non_superiority.csv", index=False
    )
    primary_confirmed = bool(
        primary["rules_out_one_point_benefit"].all()
    )

    at_44 = raw[np.isclose(raw["share"], 0.44)]
    missing = paired_vector(
        at_44,
        "missing_prereq_rate",
        "fcsg_ctx_t2_s50",
        REFERENCE,
    )
    relation_frame = at_44.copy()
    relation_frame["relation_rate"] = (
        relation_frame["conflict_rate"]
        + relation_frame["substitute_rate"]
    )
    relation = paired_vector(
        relation_frame,
        "relation_rate",
        "fcsg_ctx_t2_s50",
        REFERENCE,
    )
    missing_test = stats.ttest_1samp(
        missing, popmean=MISSING_MARGIN, alternative="less"
    )
    relation_test = stats.ttest_1samp(
        relation, popmean=RELATION_MARGIN, alternative="greater"
    )
    mechanism = {
        "candidate": "fcsg_ctx_t2_s50",
        "share": 0.44,
        "missing_difference": float(missing.mean()),
        "missing_paired_sd": float(missing.std(ddof=1)),
        "missing_two_sided_95": list(mean_ci(missing)),
        "missing_one_sided_95_upper": upper_one_sided(missing),
        "missing_margin": MISSING_MARGIN,
        "missing_p_one_sided": float(missing_test.pvalue),
        "missing_gate_confirmed": bool(missing_test.pvalue < 0.05),
        "relation_difference": float(relation.mean()),
        "relation_paired_sd": float(relation.std(ddof=1)),
        "relation_two_sided_95": list(mean_ci(relation)),
        "relation_one_sided_95_lower": lower_one_sided(relation),
        "relation_margin": RELATION_MARGIN,
        "relation_p_one_sided": float(relation_test.pvalue),
        "relation_gate_confirmed": bool(relation_test.pvalue < 0.05),
        "tradeoff_confirmed": bool(
            missing_test.pvalue < 0.05
            and relation_test.pvalue < 0.05
        ),
        "multiplicity_note": (
            "The directional tradeoff is a conjunction; both component "
            "tests must reject at alpha .05 (intersection-union test)."
        ),
    }
    (indir / "mechanism_tradeoff.json").write_text(
        json.dumps(mechanism, indent=2), encoding="utf-8"
    )

    global_minus_context = (
        seed_share[REFERENCE] - seed_share["fcsg_ctx_t1_s50"]
    ).unstack("share")
    interaction = (
        global_minus_context[0.60] - global_minus_context[0.20]
    ).loc[SEEDS].to_numpy(dtype=float)
    interaction_test = stats.ttest_1samp(
        interaction, popmean=0.0, alternative="greater"
    )
    exploratory = {
        "density_interaction_estimand": (
            "(H0-H3 at share .60) - (H0-H3 at share .20)"
        ),
        "density_interaction_mean": float(interaction.mean()),
        "density_interaction_two_sided_95": list(mean_ci(interaction)),
        "density_interaction_p_one_sided": float(
            interaction_test.pvalue
        ),
        "density_interaction_confirmed": bool(
            interaction_test.pvalue < 0.05
        ),
    }

    report = {
        "protocol": "phase7-negative-confirmation-v1",
        "n_seeds": len(SEEDS),
        "shares": SHARES,
        "analysis_unit": "seed",
        "final_round": int(raw["round"].max()),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "primary_claim": (
            "all three frozen context candidates rule out a >=1 percentage "
            "point equal-share completion benefit over global FCSG"
        ),
        "primary_confirmed": primary_confirmed,
        "primary_rows": primary_rows,
        "mechanism_tradeoff": mechanism,
        "secondary_density_interaction": exploratory,
        "all_method_equal_share_means": {
            method: float(equal_share[method].mean())
            for method in sorted(equal_share)
        },
        "decision": (
            "confirm_negative_relation_scope_study"
            if primary_confirmed
            else "primary_negative_claim_inconclusive"
        ),
    }
    (indir / "final_confirmation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    lines = [
        "# Phase 7 sealed final confirmation",
        "",
        "The analysis unit is the seed. Completion is averaged equally over "
        "shares .20, .44, and .60 before paired comparison. The primary "
        "family tests whether each context candidate's mean advantage over "
        "global FCSG is smaller than the preregistered +1-point practical "
        "benefit margin; Holm correction controls three comparisons.",
        "",
        "| Context candidate | Mean | H0 mean | Δ | 95% CI | "
        "one-sided upper | Holm p | Rules out +1 pp |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for _, row in primary.iterrows():
        lines.append(
            f"| `{row['candidate']}` | "
            f"{100 * row['candidate_mean']:.2f}% | "
            f"{100 * row['reference_mean']:.2f}% | "
            f"{100 * row['candidate_minus_reference']:+.2f} pp | "
            f"[{100 * row['two_sided_95_low']:+.2f}, "
            f"{100 * row['two_sided_95_high']:+.2f}] | "
            f"{100 * row['one_sided_95_upper']:+.2f} pp | "
            f"{row['p_non_superiority_holm']:.4g} | "
            f"{'yes' if row['rules_out_one_point_benefit'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"Primary claim: "
            f"{'confirmed' if primary_confirmed else 'inconclusive'}.",
            "",
            "Mechanism anchor (`fcsg_ctx_t2_s50` minus H0 at share .44): "
            f"missing-skill difference "
            f"{100 * mechanism['missing_difference']:+.2f} pp; "
            f"relation-failure difference "
            f"{100 * mechanism['relation_difference']:+.2f} pp. "
            f"Registered tradeoff: "
            f"{'confirmed' if mechanism['tradeoff_confirmed'] else 'not confirmed'}.",
            "",
            "The density interaction is secondary and is reported regardless "
            "of direction. No additional method or threshold is selected "
            "from these results.",
        ]
    )
    (indir / "final_confirmation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        f"[phase7-analysis] primary_confirmed={primary_confirmed} "
        f"tradeoff_confirmed={mechanism['tradeoff_confirmed']} "
        f"decision={report['decision']}"
    )


if __name__ == "__main__":
    main()
