"""Recompute supplementary statistics from published partition-level scores."""

import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev


PARTITIONS = 10
T_975_DF_9 = 2.2621571627409915
# Stored intervals use the original quantile implementation. Allow its rounding
# difference while preserving substantially more precision than the manuscript.
SUMMARY_ABS_TOL = 1e-11
JITTER_ARMS = ("q6", "gaussian_010", "gaussian_030")
JOINT_PRECISION = "joint_precision_at_1pct"
RANDOM_PRECISION = "random_pair_precision"
MEAN_PRECISION = "mean_distance_precision_at_1pct"
MEAN_AUROC = "mean_distance_auroc"


def check_summary(values, reported, label):
    if len(values) != PARTITIONS or reported.get("n_partitions", PARTITIONS) != PARTITIONS:
        raise ValueError((label, "expected ten partitions"))
    estimate = mean(values)
    half_width = T_975_DF_9 * stdev(values) / sqrt(PARTITIONS)
    recomputed = (estimate, estimate - half_width, estimate + half_width)
    archived = (reported["mean"], *reported["ci95"])
    if len(archived) != 3 or not all(
        isclose(actual, expected, rel_tol=0.0, abs_tol=SUMMARY_ABS_TOL)
        for actual, expected in zip(recomputed, archived)
    ):
        raise ValueError((label, recomputed, archived))


def score_columns(rows, fields, dataset):
    if len(rows) != PARTITIONS or not all(set(row) == set(fields) for row in rows):
        raise ValueError((dataset, "unexpected partition score rows"))
    columns = {field: [row[field] for row in rows] for field in fields}
    if not all(isfinite(value) and 0.0 <= value <= 1.0 for values in columns.values() for value in values):
        raise ValueError((dataset, "partition scores must be finite proportions"))
    return columns


def paired_changes(candidate, control):
    return [left - right for left, right in zip(candidate, control, strict=True)]


def verify_jitter_partitions(partitions, summary):
    if set(partitions) != set(summary) or set(partitions) != {"reuters", "usps"}:
        raise ValueError("Unexpected jitter datasets")
    for dataset, rows in partitions.items():
        scores = score_columns(rows, (*JITTER_ARMS, RANDOM_PRECISION), dataset)
        for arm in JITTER_ARMS:
            archived = summary[dataset][arm]
            for values, metric in ((scores[arm], JOINT_PRECISION), (scores[RANDOM_PRECISION], RANDOM_PRECISION)):
                check_summary(values, archived["metrics"][metric], (dataset, arm, metric))
            if arm != "q6":
                changes = paired_changes(scores[arm], scores["q6"])
                check_summary(changes, archived["paired_delta"][JOINT_PRECISION], (dataset, arm, "paired delta"))


def verify_kfed_partitions(partitions, summary):
    if set(partitions) != set(summary) or set(partitions) != {"digits", "reuters", "usps"}:
        raise ValueError("Unexpected k-FED datasets")
    for dataset, rows in partitions.items():
        scores = score_columns(rows, (MEAN_PRECISION, RANDOM_PRECISION, MEAN_AUROC), dataset)
        scores["top_1pct_minus_random"] = paired_changes(scores[MEAN_PRECISION], scores[RANDOM_PRECISION])
        for metric, values in scores.items():
            check_summary(values, summary[dataset][metric], (dataset, metric))


def verify_partition_summaries(directory: Path) -> None:
    """Check partition means and paired 95% Student-t intervals against the archive."""
    jitter = json.loads((directory / "jitter_partition_scores.json").read_text(encoding="utf-8"))
    jitter_summary = json.loads((directory / "jitter_classifiers.json").read_text(encoding="utf-8"))
    verify_jitter_partitions(jitter, jitter_summary["datasets"])
    print("Jitter: recomputed means and paired 95% Student-t intervals from ten partitions per dataset.")
    kfed = json.loads((directory / "kfed_partition_scores.json").read_text(encoding="utf-8"))
    kfed_summary = json.loads((directory / "kfed_audit.json").read_text(encoding="utf-8"))
    verify_kfed_partitions(kfed, kfed_summary["settings"])
    print("k-FED: recomputed means and paired 95% Student-t intervals from ten partitions per dataset.")
