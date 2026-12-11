"""Aggregate B8 relational-density runs.

Reads runs produced by scripts/run_regime_map.py and writes:

- regime_map.csv / regime_map.md: final held-out success by share and method;
- regime_contrasts.csv: paired FCSG-minus-comparator effects with a
  deterministic paired bootstrap 95% interval;
- regime_diagnostics.csv: final negative-edge, recurrence, conflict, and
  substitute diagnostics; and
- aggregate_log.json: included and skipped work items.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indir", type=Path, default=Path("runs/b8_regime_map")
    )
    parser.add_argument(
        "--focal-method",
        default="fcsg",
        help="Method used as the numerator in paired contrasts.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def parse_share(path: Path) -> float:
    match = re.fullmatch(r"share_(\d+)p(\d+)", path.name)
    if not match:
        raise ValueError(f"unrecognized share directory: {path}")
    return float(f"{match.group(1)}.{match.group(2)}")


def bootstrap_mean_interval(
    differences: np.ndarray, n_samples: int, seed: int
) -> tuple[float, float]:
    if len(differences) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(differences), size=(n_samples, len(differences))
    )
    sampled_means = differences[indices].mean(axis=1)
    low, high = np.quantile(sampled_means, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    args = parse_args()
    records: list[dict] = []
    skipped: dict[str, str] = {}
    final_rounds: set[int] = set()

    for share_dir in sorted(args.indir.glob("share_*")):
        try:
            share = parse_share(share_dir)
        except ValueError as exc:
            skipped[str(share_dir)] = str(exc)
            continue
        for seed_dir in sorted(share_dir.glob("seed_*")):
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
                frame = pd.read_csv(seed_dir / "eval_metrics.csv")
            except Exception as exc:
                skipped[str(seed_dir)] = (
                    f"unreadable eval metrics ({exc.__class__.__name__})"
                )
                continue
            if frame.empty or "round" not in frame:
                skipped[str(seed_dir)] = "empty or malformed eval metrics"
                continue
            final_round = int(frame["round"].max())
            final_rounds.add(final_round)
            final = frame[frame["round"] == final_round]
            for _, row in final.iterrows():
                records.append(
                    {
                        "share": share,
                        "seed": seed,
                        "final_round": final_round,
                        **row.to_dict(),
                    }
                )

    if not records:
        raise SystemExit(f"no readable B8 records under {args.indir}")
    if len(final_rounds) != 1:
        raise SystemExit(
            f"inconsistent final rounds across B8 work items: {final_rounds}"
        )
    raw = pd.DataFrame(records)

    summary_rows = []
    diagnostic_rows = []
    diagnostic_columns = [
        "learned_negative_edges",
        "failure_recurrence_rate",
        "missing_prereq_rate",
        "missing_required_rate",
        "missing_prerequisite_rate",
        "conflict_rate",
        "substitute_rate",
        "executor_mismatch_rate",
        "pending_negative_pairs",
        "learned_context_relations",
        "pending_context_relations",
    ]
    for (share, method), group in raw.groupby(["share", "method"]):
        success = group["success_rate"].astype(float)
        summary_rows.append(
            {
                "relational_task_share": share,
                "method": method,
                "n_seeds": group["seed"].nunique(),
                "heldout_success_mean": success.mean(),
                "heldout_success_sd": success.std(ddof=1),
            }
        )
        diagnostic = {
            "relational_task_share": share,
            "method": method,
            "n_seeds": group["seed"].nunique(),
        }
        for column in diagnostic_columns:
            if column in group:
                values = group[column].astype(float)
                diagnostic[f"{column}_mean"] = values.mean()
                diagnostic[f"{column}_sd"] = values.std(ddof=1)
        diagnostic_rows.append(diagnostic)

    summary = pd.DataFrame(summary_rows).sort_values(
        ["relational_task_share", "heldout_success_mean"],
        ascending=[True, False],
    )
    summary.to_csv(args.indir / "regime_map.csv", index=False)
    pd.DataFrame(diagnostic_rows).sort_values(
        ["relational_task_share", "method"]
    ).to_csv(args.indir / "regime_diagnostics.csv", index=False)

    contrast_rows = []
    for share in sorted(raw["share"].unique()):
        share_frame = raw[raw["share"] == share]
        fcsg = (
            share_frame[share_frame["method"] == args.focal_method]
            .set_index("seed")["success_rate"]
            .astype(float)
        )
        comparators = sorted(
            set(share_frame["method"].unique()) - {args.focal_method}
        )
        for comparator in comparators:
            other = (
                share_frame[share_frame["method"] == comparator]
                .set_index("seed")["success_rate"]
                .astype(float)
            )
            paired_seeds = sorted(set(fcsg.index) & set(other.index))
            differences = np.array(
                [fcsg.loc[seed] - other.loc[seed] for seed in paired_seeds],
                dtype=float,
            )
            low, high = bootstrap_mean_interval(
                differences,
                args.bootstrap_samples,
                seed=20260726
                + int(round(float(share) * 100))
                + sum(ord(char) for char in comparator),
            )
            contrast_rows.append(
                {
                    "relational_task_share": share,
                    "focal_method": args.focal_method,
                    "comparator": comparator,
                    "n_paired": len(differences),
                    "focal_minus_comparator_mean": differences.mean(),
                    # Backward-compatible name used by the manuscript figure
                    # script. For non-default candidate audits, consult the
                    # focal_method column.
                    "fcsg_minus_comparator_mean": differences.mean(),
                    "paired_diff_sd": differences.std(ddof=1)
                    if len(differences) > 1
                    else float("nan"),
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                }
            )
    contrasts = pd.DataFrame(contrast_rows).sort_values(
        ["relational_task_share", "comparator"]
    )
    contrasts.to_csv(args.indir / "regime_contrasts.csv", index=False)

    methods = sorted(summary["method"].unique())
    markdown = [
        "# Relational-density regime map",
        "",
        "Final-round held-out completion (mean ± sample SD across seeds). "
        "All methods within a seed/round use identical held-out task items.",
        "",
        "| Relational share | "
        + " | ".join(methods)
        + " |",
        "|" + "---|" * (len(methods) + 1),
    ]
    for share in sorted(summary["relational_task_share"].unique()):
        cells = []
        for method in methods:
            row = summary[
                (summary["relational_task_share"] == share)
                & (summary["method"] == method)
            ]
            if row.empty:
                cells.append("--")
            else:
                mean = float(row["heldout_success_mean"].iloc[0]) * 100
                sd = float(row["heldout_success_sd"].iloc[0]) * 100
                cells.append(
                    f"{mean:.2f} ± {sd:.2f}"
                    if not math.isnan(sd)
                    else f"{mean:.2f}"
                )
        markdown.append(f"| {share:.2f} | " + " | ".join(cells) + " |")
    markdown.extend(
        [
            "",
            f"Paired {args.focal_method}-minus-comparator effects and "
            "deterministic paired bootstrap intervals are in "
            "`regime_contrasts.csv`. The best "
            "observed comparator at a share is descriptive rather than a "
            "pre-registered hypothesis.",
        ]
    )
    (args.indir / "regime_map.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )

    log = {
        "indir": str(args.indir),
        "final_round": next(iter(final_rounds)),
        "work_items_used": int(
            raw[["share", "seed"]].drop_duplicates().shape[0]
        ),
        "seeds_by_share": {
            f"{share:.2f}": sorted(
                int(seed)
                for seed in raw.loc[raw["share"] == share, "seed"].unique()
            )
            for share in sorted(raw["share"].unique())
        },
        "methods": methods,
        "focal_method": args.focal_method,
        "bootstrap_samples": args.bootstrap_samples,
        "skipped": skipped,
    }
    (args.indir / "aggregate_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(
        f"[aggregate_b8] wrote regime_map.csv/md, regime_contrasts.csv, "
        f"regime_diagnostics.csv, and aggregate_log.json to {args.indir}"
    )


if __name__ == "__main__":
    main()
