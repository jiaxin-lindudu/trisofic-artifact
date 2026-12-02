"""Recompute the eFDPC center-only audit from sealed partition aggregates."""

import json
from math import isfinite
from pathlib import Path

from supplemental_partition_stats import (
    MEAN_AUROC,
    MEAN_PRECISION,
    PARTITIONS,
    RANDOM_PRECISION,
    check_summary,
    paired_changes,
)


ARMS = ("matched_q6", "native")
METRICS = (MEAN_PRECISION, RANDOM_PRECISION, MEAN_AUROC)
COMPARATORS = ("kfed", "wkm", "wgmm")
COUNT_FIELDS = (
    "units",
    "native_q6_nearest_tail_matches",
    "affine_view_matches",
    "pre_filter_peaks",
    "nonfinite_preencode_supports",
)
EXPECTED_SUPPORT_COUNTS = {
    "digits": (0, 5000),
    "reuters": (5076, 10000),
    "usps": (4880, 24792),
}
INITIALIZATIONS = 5


def valid_number(value, lower, upper):
    return type(value) in (int, float) and isfinite(value) and lower <= value <= upper


def verify_partition_rows(dataset, rows, reported, reported_counts):
    if len(rows) != PARTITIONS:
        raise ValueError((dataset, "expected ten independent partitions"))
    for row in rows:
        if set(row) != {*ARMS, "reference_lifts", "counts"}:
            raise ValueError((dataset, "unexpected partition fields"))
        for arm in ARMS:
            scores = row[arm]
            if set(scores) != set(METRICS) or not all(valid_number(v, 0.0, 1.0) for v in scores.values()):
                raise ValueError((dataset, arm, "expected finite proportions"))
        refs = row["reference_lifts"]
        if set(refs) != set(COMPARATORS) or not all(valid_number(v, -1.0, 1.0) for v in refs.values()):
            raise ValueError((dataset, "missing or invalid matched comparator lift"))
        counts = row["counts"]
        if (set(counts) != set(COUNT_FIELDS)
                or any(type(value) is not int or value < 0 for value in counts.values())
                or any(counts[field] != INITIALIZATIONS for field in COUNT_FIELDS[:3])
                or not 0 <= counts["nonfinite_preencode_supports"] <= counts["pre_filter_peaks"]
                or counts["pre_filter_peaks"] == 0):
            raise ValueError((dataset, "invalid retained scope counts"))
        if any(row["native"][metric] != row["matched_q6"][metric]
               for metric in (MEAN_PRECISION, RANDOM_PRECISION)):
            raise ValueError((dataset, "native and q6 nearest-tail aggregates differ"))

    totals = {field: sum(row["counts"][field] for row in rows) for field in COUNT_FIELDS}
    if (totals != reported_counts
            or (totals["nonfinite_preencode_supports"], totals["pre_filter_peaks"])
            != EXPECTED_SUPPORT_COUNTS[dataset]):
        raise ValueError((dataset, "archived pre-encoding support counts differ", totals))

    scores = {}
    for arm in ARMS:
        for metric in METRICS:
            scores[f"{arm}.{metric}"] = [row[arm][metric] for row in rows]
        scores[f"{arm}.top_1pct_minus_random"] = paired_changes(
            scores[f"{arm}.{MEAN_PRECISION}"], scores[f"{arm}.{RANDOM_PRECISION}"]
        )
    candidate = scores["matched_q6.top_1pct_minus_random"]
    for method in COMPARATORS:
        scores[f"eFDPC_minus_{method}_lift"] = paired_changes(
            candidate, [row["reference_lifts"][method] for row in rows]
        )
    if set(scores) != set(reported):
        raise ValueError((dataset, "unexpected archived metric roster"))
    for metric, estimates in scores.items():
        check_summary(estimates, reported[metric], (dataset, metric))


def verify_efdpc(directory: Path) -> None:
    """Check both views, paired lift contrasts, and pre-encoding support counts."""
    partitions = json.loads((directory / "efdpc_partition_scores.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "efdpc_audit.json").read_text(encoding="utf-8"))
    datasets = set(EXPECTED_SUPPORT_COUNTS)
    if (set(partitions) != datasets or set(summary["settings"]) != datasets
            or set(summary["counts"]) != datasets or summary["condition"] != "clean only"
            or summary["partitions_per_dataset"] != PARTITIONS
            or summary["initializations_per_partition"] != INITIALIZATIONS
            or summary["matched_units"] != len(datasets) * PARTITIONS * INITIALIZATIONS
            or summary["upstream"]["author_rounds"] != 1 or summary["upstream"]["shufflers"] != 3):
        raise ValueError("Unexpected eFDPC archived design")
    for dataset, rows in partitions.items():
        verify_partition_rows(dataset, rows, summary["settings"][dataset], summary["counts"][dataset])
    print("eFDPC: ten-partition means, 95% intervals, paired contrasts, and support counts verified.")
