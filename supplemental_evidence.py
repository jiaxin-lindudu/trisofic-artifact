"""Check the public aggregate records behind the supplementary claims."""

import json
from math import isclose
from pathlib import Path
from statistics import median

from supplemental_dual_replay import verify_dual_replays
from supplemental_efdpc import verify_efdpc
from supplemental_latest import verify_latest_supplements
from supplemental_partition_stats import verify_partition_summaries
from supplemental_wan import verify_wan


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_record(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def verify_reuters_ipc(record, pairs):
    require(record["all_pass"] is True, "Reuters IPC checks")
    require(record["completed_pairs"] == record["planned_pairs"] == 10, "Reuters IPC pairing")
    require(
        (record["client_count"], record["initialization"], record["logical_cpu_count"]) == (50, 41, 6),
        "Reuters IPC evaluation scope",
    )
    require(f'{record["max_center_error"]:.2e}' == "1.94e-16", "Reuters IPC max center difference")
    cells = {cell["method"]: cell for cell in record["cells"]}
    require(set(cells) == {"wkm", "wgmm"} and len(record["cells"]) == 2, "Reuters IPC methods")
    by_pair = {(row["method"], row["partition"]): row for row in pairs}
    partitions = range(1860001, 1860006)
    require(
        len(pairs) == 10 and set(by_pair) == {(method, p) for method in cells for p in partitions},
        "Reuters IPC archived pair grid",
    )
    require(all(row["initialization"] == 41 for row in pairs), "Reuters IPC pair initialization")
    arms = ("signed_paillier", "signed_clear_q6")
    max_center_error = max(row[arm]["center_max_abs"] for row in pairs for arm in arms)
    require(max_center_error == record["max_center_error"], "Reuters IPC center maximum matches archived pairs")
    round_sec = "round_to_last_receipt_ack_sec"
    timing_fields = (
        "setup_sec", round_sec, "publication_fanout_bytes",
        "publication_last_receive_sec", "publication_last_accept_sec",
    )
    expected = {"wkm": ("6.610", "1.170", "5.65"), "wgmm": ("18.267", "8.582", "2.17")}
    expected_pre = {"wkm": ("6.267", "0.854", "7.26"), "wgmm": ("14.586", "4.740", "3.09")}
    setup = []
    for method, cell in cells.items():
        ratios = cell["paired_ratios"]
        require(len(ratios) == cell["n"] == 5, (method, "Reuters IPC partition count"))
        records = [by_pair[method, p] for p in partitions]
        for recorded_ratio, row in zip(ratios, records):
            derived = row["signed_paillier"][round_sec] / row["signed_clear_q6"][round_sec]
            require(isclose(recorded_ratio, derived, rel_tol=1e-10), (method, row["partition"], "Reuters IPC pair ratio"))
        for arm in arms:
            for field in timing_fields:
                derived = median(row[arm][field] for row in records)
                require(isclose(cell[arm][field], derived, rel_tol=1e-10), (method, arm, field, "Reuters IPC median"))
        ratio = cell["paired_ratio_median"]
        require(isclose(ratio, median(ratios), abs_tol=1e-12), (method, "Reuters IPC paired median"))
        encrypted, clear = cell["signed_paillier"], cell["signed_clear_q6"]
        setup.extend([encrypted["setup_sec"], clear["setup_sec"]])
        actual = (
            f"{encrypted[round_sec]:.3f}",
            f"{clear[round_sec]:.3f}",
            f"{ratio:.2f}",
        )
        require(actual == expected[method], (method, "Reuters IPC round timing"))
        # Use the whole recorded publication-to-verification interval, including fan-out.
        pre_verification = {
            arm: [row[arm][round_sec] - row[arm]["publication_last_accept_sec"] for row in records]
            for arm in arms
        }
        before_encrypted, before_clear = (pre_verification[arm] for arm in arms)
        require(all(value > 0 for value in before_encrypted + before_clear), "Reuters IPC interval ordering")
        pre_ratio = median(enc / clr for enc, clr in zip(before_encrypted, before_clear))
        actual_pre = (f"{median(before_encrypted):.3f}", f"{median(before_clear):.3f}", f"{pre_ratio:.2f}")
        require(actual_pre == expected_pre[method], (method, "Reuters IPC paired pre-verification timing"))
        if method == "wgmm":
            shares = [median(row[arm]["publication_last_accept_sec"] / row[arm][round_sec] for row in records) for arm in arms]
            require(tuple(f"{100 * share:.1f}" for share in shares) == ("20.2", "44.8"), "WGMM verification shares")
    require((f"{min(setup):.1f}", f"{max(setup):.1f}") == ("9.7", "11.8"), "Reuters IPC setup")
    wgmm = cells["wgmm"]
    encrypted, clear = wgmm["signed_paillier"], wgmm["signed_clear_q6"]
    require(f'{encrypted["publication_fanout_bytes"] / 1e6:.2f}' == "75.80", "WGMM publication MB")
    for arm, expected_time in ((encrypted, ("0.656", "3.751")), (clear, ("0.643", "3.721"))):
        actual_time = (f'{arm["publication_last_receive_sec"]:.3f}', f'{arm["publication_last_accept_sec"]:.3f}')
        require(actual_time == expected_time, "WGMM publication timing")
    print("Reuters IPC: 10 matched pairs, full-round and pre-verification ratios (WKM 7.26x, WGMM 3.09x), setup, and publication timings checked.")


def verify_usps_pilot(record):
    require(record["passed"] is True, "USPS pilot checks")
    require(record["partition_count"] == record["initialization_count"] == 1, "USPS pilot scope")
    require(record["wire_sessions"] == record["fit_and_test_matches"] == 4, "USPS pilot prediction checks")
    require(record["signed_frames"] == 420 and record["application_frames"] == 424, "USPS pilot frame counts")
    require(record["rejection_checks_passed"] == 12, "USPS pilot rejection count")
    require(f'{record["max_center_error"]:.2e}' == "4.44e-16", "USPS pilot max center difference")
    print("USPS pilot: single partition and initialization, four prediction comparisons and transcript counts checked.")


def numeric_interval(statistic, scale=1.0, digits=2):
    return tuple(f"{v * scale:.{digits}f}" for v in (statistic["mean"], *statistic["ci95"]))


def verify_jitter(record):
    require(record["input_units"] == 100 and record["global_refit_count"] == 0, "Jitter scope")
    require(
        record["new_jitter_joint_fits"] == 8 and record["q6_control_fits"] == 4 and record["joint_fits"] == 12,
        "Jitter classifier fit counts",
    )
    expected = {
        "reuters": (
            "47.26", "1.51",
            ("37.54", ("-9.72", "-12.27", "-7.17")),
            ("26.22", ("-21.04", "-23.91", "-18.16")),
        ),
        "usps": (
            "99.00", "1.81",
            ("88.98", ("-10.02", "-13.60", "-6.43")),
            ("63.62", ("-35.38", "-41.08", "-29.68")),
        ),
    }
    metric = "joint_precision_at_1pct"
    for dataset, (clean_pct, random_pct, *effects) in expected.items():
        rows = record["datasets"][dataset]
        control = rows["q6"]["metrics"]
        require(f'{control[metric]["mean"] * 100:.2f}' == clean_pct, (dataset, "jitter q6 control"))
        require(f'{control["random_pair_precision"]["mean"] * 100:.2f}' == random_pct, (dataset, "jitter reference"))
        for arm, (noisy_pct, effect) in zip(("gaussian_010", "gaussian_030"), effects):
            noisy = rows[arm]["metrics"][metric]["mean"]
            paired = rows[arm]["paired_delta"][metric]
            require(f"{noisy * 100:.2f}" == noisy_pct, (dataset, arm, "jitter share"))
            require(numeric_interval(paired, 100) == effect, (dataset, arm, "jitter interval"))
            require(isclose(noisy - control[metric]["mean"], paired["mean"], abs_tol=1e-12), (dataset, arm, "jitter delta"))
    print("Jitter classifiers: archived q6 controls, chance levels, and paired top-1% means and intervals checked.")


def verify_kfed(record):
    evidence = record["evidence"]
    for key in ("reconstructed_units", "receipt_digest_matches", "matched_affine_views"):
        require(evidence[key] == 150, ("k-FED archive units", key))
    require(evidence["encrypted_rounds"] == 0, "k-FED offline scope")
    expected = {"digits": ("0.00", "7.69"), "reuters": ("0.00", "1.01"), "usps": ("1.07", "1.51")}
    for dataset, pair in expected.items():
        metrics = record["settings"][dataset]
        observed = metrics["mean_distance_precision_at_1pct"]["mean"]
        chance = metrics["random_pair_precision"]["mean"]
        require((f"{observed * 100:.2f}", f"{chance * 100:.2f}") == pair, (dataset, "k-FED tail"))
        require(isclose(observed - chance, metrics["top_1pct_minus_random"]["mean"], abs_tol=1e-12), (dataset, "k-FED lift"))
    usps = record["settings"]["usps"]
    require(numeric_interval(usps["top_1pct_minus_random"], 100) == ("-0.44", "-0.91", "0.03"), "k-FED USPS tail lift")
    require(numeric_interval(usps["mean_distance_auroc"], digits=4) == ("0.6638", "0.6467", "0.6809"), "k-FED USPS AUROC")
    print("k-FED audit: 150 matched units, nearest-tail shares and random references, and USPS AUROC checked.")


def verify_supplements(directory: Path, wire_dir: Path) -> None:
    """Recompute archived metrics and replay retained signatures offline."""
    verify_reuters_ipc(read_record(directory, "reuters_ipc.json"), read_record(directory, "reuters_ipc_pairs.json"))
    verify_usps_pilot(read_record(directory, "usps_signed.json"))
    verify_jitter(read_record(directory, "jitter_classifiers.json"))
    verify_kfed(read_record(directory, "kfed_audit.json"))
    verify_partition_summaries(directory)
    verify_wan(directory)
    verify_efdpc(directory)
    verify_dual_replays(wire_dir, read_record(directory, "dual_signature.json"))
    verify_latest_supplements(directory)
