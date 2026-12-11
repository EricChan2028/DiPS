"""Audit the frozen Phase-10 top-k ranking semantics without changing it.

The prospective H8 implementation ranks eligible context buckets by
decreasing Jaccard similarity and then sums their weighted contributions.
This evaluator-only replay compares that score with a contribution-ranked
top-3 alternative at every recorded relational diagnosis state.

The script imports the hash-locked replay implementation, instruments its
read-only diagnostic call, and writes separate audit artifacts.  It never
changes policy state, frozen source files, or the original replay outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

import analyze_phase10_replay as replay
from evo_skill_graph.graph import SkillGraph


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDIR = Path("runs/phase10_remediation_v2")
DEFAULT_PREFIX = "phase10_topk_ranking_audit"
TOLERANCE = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indir", type=Path, default=DEFAULT_INDIR)
    parser.add_argument("--output-prefix", default=DEFAULT_PREFIX)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_frozen_hashes() -> dict[str, str]:
    config_path = REPO_ROOT / "configs" / "phase10_remediation_v2.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    checked: dict[str, str] = {}
    errors: list[str] = []
    for relative, expected in config["frozen_code_sha256"].items():
        path = REPO_ROOT / relative
        observed = sha256(path)
        checked[relative] = observed
        if observed != expected:
            errors.append(f"{relative}: {observed} != {expected}")
    if errors:
        raise RuntimeError(
            "Frozen Phase-10 source hashes do not match:\n"
            + "\n".join(errors)
        )
    return checked


def compare_rankings(
    graph: SkillGraph,
    top_k: int,
    source: str,
    target: str,
    edge_type: str,
    context: tuple[str, ...],
    implemented_weight: float,
) -> dict[str, float | bool | int]:
    rows: list[tuple[float, tuple[str, ...], float]] = []
    for stored_context in graph._relation_contexts(
        source, target, edge_type, positive=False
    ):
        similarity = graph._context_similarity(context, stored_context)
        if similarity < graph.context_similarity_threshold:
            continue
        count = graph.contextual_negative_evidence[
            (edge_type, source, target, stored_context)
        ]
        rows.append(
            (similarity, stored_context, similarity * count)
        )

    by_similarity = sorted(rows, key=lambda row: (-row[0], row[1]))
    by_contribution = sorted(
        rows, key=lambda row: (-row[2], row[1])
    )
    similarity_weight = sum(row[2] for row in by_similarity[:top_k])
    contribution_weight = sum(
        row[2] for row in by_contribution[:top_k]
    )
    if abs(similarity_weight - implemented_weight) > TOLERANCE:
        raise RuntimeError(
            "instrumented similarity-ranked score disagrees with "
            f"frozen implementation: {similarity_weight} vs "
            f"{implemented_weight}"
        )
    max_weight = by_contribution[0][2] if by_contribution else 0.0
    threshold = graph.negative_evidence_threshold
    return {
        "eligible_bucket_count_before": len(rows),
        "top3_similarity_weight_before": similarity_weight,
        "top3_contribution_weight_before": contribution_weight,
        "top3_weight_difference_before": (
            contribution_weight - similarity_weight
        ),
        "top3_similarity_below_max_before": (
            similarity_weight + TOLERANCE < max_weight
        ),
        "top3_activation_disagreement_before": (
            (similarity_weight >= threshold)
            != (contribution_weight >= threshold)
        ),
    }


def main() -> None:
    args = parse_args()
    indir = resolve(args.indir)
    prefix = str(args.output_prefix)
    frozen_hashes = verify_frozen_hashes()

    final_audit = json.loads(
        (indir / "final_audit.json").read_text(encoding="utf-8")
    )
    if not final_audit.get("passed"):
        raise SystemExit("Phase-10 structural/hash audit did not pass")

    original_weight_under = replay.relation_weight_under
    captures: list[dict[str, Any]] = []

    def instrumented_weight_under(
        graph: SkillGraph,
        mode: str,
        top_k: int,
        source: str,
        target: str,
        edge_type: str,
        context: tuple[str, ...],
    ) -> float:
        value = original_weight_under(
            graph,
            mode,
            top_k,
            source,
            target,
            edge_type,
            context,
        )
        if mode == "topk_sum" and top_k == 3:
            captures.append(
                compare_rankings(
                    graph,
                    top_k,
                    source,
                    target,
                    edge_type,
                    context,
                    value,
                )
            )
        return value

    all_rows: list[dict[str, Any]] = []
    reconstruction_errors: list[str] = []
    items = 0
    replay.relation_weight_under = instrumented_weight_under
    try:
        for share_dir in sorted(indir.glob("share_*")):
            share = replay.parse_value(share_dir.name, "share")
            for noise_dir in sorted(share_dir.glob("noise_*")):
                noise = replay.parse_value(noise_dir.name, "noise")
                for seed_dir in sorted(noise_dir.glob("seed_*")):
                    seed = int(seed_dir.name.split("_", 1)[1])
                    available = set(
                        pd.read_csv(seed_dir / "metrics.csv")["method"]
                    )
                    for method in replay.CONTEXT_METHODS:
                        if method not in available:
                            continue
                        captures.clear()
                        events, _summary, local_errors = replay.reconstruct(
                            seed_dir,
                            share,
                            noise,
                            seed,
                            method,
                        )
                        if len(captures) != len(events):
                            reconstruction_errors.append(
                                f"{share:.2f}/{noise:.2f}/seed_{seed}/"
                                f"{method}: captures={len(captures)}, "
                                f"events={len(events)}"
                            )
                            continue
                        for event, diagnostic in zip(
                            events, captures, strict=True
                        ):
                            all_rows.append({**event, **diagnostic})
                        reconstruction_errors.extend(
                            f"{share:.2f}/{noise:.2f}/seed_{seed}/"
                            f"{method}: {error}"
                            for error in local_errors
                        )
                        items += 1
    finally:
        replay.relation_weight_under = original_weight_under

    frame = pd.DataFrame(all_rows)
    events_path = indir / f"{prefix}_events.csv"
    frame.to_csv(events_path, index=False)

    weight_disagreement = (
        frame["top3_weight_difference_before"].abs() > TOLERANCE
    )
    report = {
        "analysis": "phase10-topk-ranking-semantics-v1",
        "evaluator_only": True,
        "frozen_policy": (
            "rank eligible buckets by decreasing Jaccard similarity, "
            "then sum at most three weighted contributions"
        ),
        "alternative_checked": (
            "rank eligible buckets by decreasing weighted contribution"
        ),
        "scope": (
            "recorded relational diagnosis states reconstructed by the "
            "frozen replay; not every candidate relation queried during "
            "retrieval"
        ),
        "items_reconstructed": items,
        "relational_events": int(len(frame)),
        "maximum_eligible_bucket_count": int(
            frame["eligible_bucket_count_before"].max()
        ),
        "weight_disagreement_count": int(weight_disagreement.sum()),
        "activation_disagreement_count": int(
            frame["top3_activation_disagreement_before"].sum()
        ),
        "similarity_top3_below_max_count": int(
            frame["top3_similarity_below_max_before"].sum()
        ),
        "reconstruction_errors": reconstruction_errors,
        "passed": (
            items == 630
            and len(frame) == 29166
            and not reconstruction_errors
            and not weight_disagreement.any()
            and not frame[
                "top3_activation_disagreement_before"
            ].any()
        ),
        "frozen_source_hashes": frozen_hashes,
        "events_sha256": sha256(events_path),
    }
    audit_path = indir / f"{prefix}.json"
    audit_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[topk-ranking-audit] items={items} events={len(frame)} "
        f"max_eligible={report['maximum_eligible_bucket_count']} "
        f"weight_disagreements={report['weight_disagreement_count']} "
        f"activation_disagreements="
        f"{report['activation_disagreement_count']} "
        f"passed={report['passed']}"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
