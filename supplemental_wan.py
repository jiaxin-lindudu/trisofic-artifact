"""Recompute the Reuters WAN figures from sanitized archived timing pairs."""

import json
from math import isfinite
from pathlib import Path
from statistics import median


ARMS = ("signed_paillier", "signed_clear_q6")
METHODS = ("wkm", "wgmm")
PARTITIONS = range(1860001, 1860006)
ROUND = "round_to_last_receipt_ack_sec"
ACK = "publication_last_ack_sec"
ARM_METRICS = (
    ROUND, ACK, "publication_send_sec", "client_verify_max_sec",
    "setup_sec", "publication_fanout_bytes", "round_application_bytes",
)
TOPOLOGY = {
    "hosts": 3,
    "controller_os": "Windows",
    "verifier_os": "Linux",
    "arbiter_os": "Linux",
    "logical_cpus": {"controller_clients": 10, "verifier": 2, "arbiter": 2},
    "transport": "SSH-forwarded TCP",
    "verifier_arbiter_controller_relay": True,
    "round_clock": "verifier monotonic",
    "setup_in_round": False,
    "ssh_overhead_in_application_bytes": False,
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _nonnegative_number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _check_arm(arm, method):
    require(all(_nonnegative_number(arm[key]) for key in ARM_METRICS),
            "Invalid WAN measurements")
    require(0 < arm["publication_send_sec"] <= arm[ACK] < arm[ROUND],
            "Invalid WAN publication interval")
    require(0 < arm["client_verify_max_sec"] <= arm[ACK], "Invalid client verification time")
    require(arm["setup_sec"] > 0, "Missing WAN setup time")
    require(type(arm["publication_fanout_bytes"]) is int
            and type(arm["round_application_bytes"]) is int
            and 0 < arm["publication_fanout_bytes"] <= arm["round_application_bytes"],
            "Invalid WAN application bytes")
    require(arm["publication_copies"] == 50
            and arm["fit_predictions_equal"] is True and arm["test_predictions_equal"] is True,
            "WAN receipt parity or publication count")
    errors = arm["max_abs_errors"]
    expected = {"center"} if method == "wkm" else {"center", "covariance", "mixture_weight"}
    require(set(errors) == expected and all(_nonnegative_number(x) for x in errors.values()),
            "Invalid WAN model deviations")


def summarize_wan(pairs):
    """Validate the frozen pair grid and derive precise metrics for the paper."""
    keys = [(record["method"], record["partition"]) for record in pairs]
    require(len(keys) == 10 and set(keys) == {(m, p) for m in METHODS for p in PARTITIONS},
            "Expected five frozen WAN partitions for each method")
    require(all(record["initialization"] == 41 and record["archive_validation_passed"] is True
                for record in pairs), "WAN archive parity or initialization")
    cells = []
    errors = []
    for method in METHODS:
        rows = sorted((record for record in pairs if record["method"] == method),
                      key=lambda record: record["partition"])
        arms = [row[arm] for row in rows for arm in ARMS]
        for arm in arms:
            _check_arm(arm, method)
            errors.append(arm["max_abs_errors"])
        ratios = [row[ARMS[0]][ROUND] / row[ARMS[1]][ROUND] for row in rows]
        pre_publication = [
            (row[ARMS[0]][ROUND] - row[ARMS[0]][ACK])
            / (row[ARMS[1]][ROUND] - row[ARMS[1]][ACK])
            for row in rows
        ]
        cell = {
            "method": method,
            "n": len(rows),
            "paired_ratios": ratios,
            "paired_ratio_median": median(ratios),
            "paired_ratio_range": [min(ratios), max(ratios)],
            "pre_publication_paired_ratio_median": median(pre_publication),
            "pre_publication_paired_ratio_range": [min(pre_publication), max(pre_publication)],
            "pooled_setup_median_sec": median(arm["setup_sec"] for arm in arms),
            "publication_last_ack_range_sec": [min(a[ACK] for a in arms), max(a[ACK] for a in arms)],
            "client_verify_max_sec": max(a["client_verify_max_sec"] for a in arms),
        }
        for arm in ARMS:
            cell[arm] = {key: median(row[arm][key] for row in rows) for key in ARM_METRICS}
        cells.append(cell)

    slow_record = max((row for row in pairs if row["method"] == "wgmm"),
                      key=lambda row: row["signed_clear_q6"][ROUND])
    return {
        "completed_pairs": len(pairs),
        "cells": cells,
        "max_center_deviation": max(value["center"] for value in errors),
        "max_wgmm_covariance_deviation": max(x["covariance"] for x in errors if "covariance" in x),
        "max_wgmm_mixture_weight_deviation": max(x["mixture_weight"] for x in errors if "mixture_weight" in x),
        "slow_cleartext_wgmm_round": {
            "partition": slow_record["partition"],
            ROUND: slow_record["signed_clear_q6"][ROUND],
            ACK: slow_record["signed_clear_q6"][ACK],
        },
    }


def _check_manuscript_figures(derived):
    expected = {
        "wkm": ("8.607", "1.989", "4.27", "4.14", "4.66", "5.84", "7.3"),
        "wgmm": ("45.851", "45.376", "1.01", "0.32", "1.43", "1.92", "25.1"),
    }
    for cell in derived["cells"]:
        values = (
            f'{cell[ARMS[0]][ROUND]:.3f}', f'{cell[ARMS[1]][ROUND]:.3f}',
            f'{cell["paired_ratio_median"]:.2f}',
            *(f"{value:.2f}" for value in cell["paired_ratio_range"]),
            f'{cell["pre_publication_paired_ratio_median"]:.2f}',
            f'{cell["pooled_setup_median_sec"]:.1f}',
        )
        require(values == expected[cell["method"]], (cell["method"], "WAN published figures"))

    wgmm = next(cell for cell in derived["cells"] if cell["method"] == "wgmm")
    require(tuple(f"{x:.2f}" for x in wgmm["pre_publication_paired_ratio_range"]) == ("0.80", "2.84"),
            "WGMM pre-publication paired range")
    require(tuple(f"{x:.1f}" for x in wgmm["publication_last_ack_range_sec"]) == ("18.9", "145.7"),
            "WGMM publication range")
    require(f'{wgmm[ARMS[0]]["publication_fanout_bytes"] / 1e6:.2f}' == "75.80"
            and wgmm["client_verify_max_sec"] <= 0.99, "WGMM publication bytes or verification time")
    slow = derived["slow_cleartext_wgmm_round"]
    require((f"{slow[ROUND]:.3f}", f"{slow[ACK]:.3f}") == ("190.661", "145.668"),
            "WGMM slow cleartext round")
    require(f'{derived["max_center_deviation"]:.2e}' == "2.24e-16"
            and derived["max_wgmm_covariance_deviation"] == derived["max_wgmm_mixture_weight_deviation"] == 0,
            "WAN model deviations")


def verify_wan(directory: Path) -> None:
    """Recompute the manuscript figures and verify the exported scope."""
    records = json.loads((directory / "reuters_wan_pairs.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "reuters_wan.json").read_text(encoding="utf-8"))
    require(summary["dataset"] == "Reuters" and summary["alpha"] == 0.05
            and summary["initialization"] == 41 and summary["clients"] == 50
            and summary["topology"] == TOPOLOGY, "WAN deployment scope")
    derived = summarize_wan(records)
    require(derived == summary["measurements"], "WAN pair records disagree with the export summary")
    _check_manuscript_figures(derived)
    print("Reuters WAN: 10 matched archive pairs, round and pre-publication ratios, publication, and slow round checked.")
