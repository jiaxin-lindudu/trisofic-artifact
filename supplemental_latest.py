"""Validate the eight offline archive summaries (E1, E2, DFMR/RTKM 12 rows, view worlds, heterogeneity, timing, prior confirm, boundary closures)."""

import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from supplemental_revision_checks import verify_revision_supplements


T_DF4_95 = 2.7764451051977987  # Two-sided 95% Student-t critical value, df=4.


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _read(directory: Path, name: str):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def _check_t95_from_partitions(entry: dict, label: str) -> None:
    parts = [p["mean"] if isinstance(p, dict) else p for p in entry["partition_means"]]
    require(len(parts) == 5, (label, "expected 5 partitions"))
    avg = mean(parts)
    hw = T_DF4_95 * stdev(parts) / (len(parts) ** 0.5)
    require(isclose(avg, entry["mean"], abs_tol=1e-12), (label, "mean mismatch"))
    require(isclose(avg - hw, entry["ci95"][0], abs_tol=1e-12), (label, "ci95 low mismatch"))
    require(isclose(avg + hw, entry["ci95"][1], abs_tol=1e-12), (label, "ci95 high mismatch"))


def verify_linkage_coverage(record: dict) -> None:
    require(record["valid"] is True and record["schema"] == "ifipsec2027.e1.coverage.v1", "E1 schema/valid")
    clean = record["paper"]["clean_mean"]
    expected_rows = {
        ("digits", "wkm"): ("0.00", "0.00", "0.00/10", "--", "--"),
        ("digits", "wgmm"): ("35.76", "3.97", "2.28/10", "93.83", "0.831"),
        ("reuters", "wkm"): ("0.39", "0.26", "0.78/50", "100.00", "0.972"),
        ("reuters", "wgmm"): ("70.88", "47.02", "25.30/50", "21.53", "0.529"),
        ("usps", "wkm"): ("5.35", "2.97", "12.74/50", "82.06", "0.882"),
        ("usps", "wgmm"): ("100.00", "55.42", "35.12/50", "15.85", "0.353"),
        ("usps", "efdpc"): ("9.33", "5.16", "25.92/50", "52.66", "0.721"),
    }
    for (ds, method), row in expected_rows.items():
        m = clean[ds][method]
        actual = (
            f'{100 * m["precision"]:.2f}',
            f'{100 * m["true_pair_recall"]:.2f}',
            f'{m["n_covered_ge1"]:.2f}/{m["n_clients"]:.0f}',
            "--" if m["top_group_share"] is None else f'{100 * m["top_group_share"]:.2f}',
            "--" if m["gini_all"] is None else f'{m["gini_all"]:.3f}',
        )
        require(actual == row, ("E1 row", ds, method, actual, row))

    expected_deltas = {
        "reuters": {
            "precision": ("-0.060", "-0.197", "+0.076"),
            "true_pair_recall": ("-0.040", "-0.130", "+0.050"),
            "coverage_ge1": ("+1.240", "-0.021", "+2.501"),
        },
        "usps": {
            "precision": ("+0.000", "+0.000", "+0.000"),
            "true_pair_recall": ("+0.000", "+0.000", "+0.000"),
            "coverage_ge1": ("+0.600", "+0.128", "+1.072"),
        },
    }
    for ds, fields in expected_deltas.items():
        paired = record["paper"]["paired_max_single"][ds]
        for field, want in fields.items():
            item = paired[field]
            require(item["n_partitions"] == 10 and item["n_valid_units"] == 50, (ds, field, "E1 paired counts"))
            got = tuple(f"{v * 100:+.3f}" for v in (item["mean"], *item["ci95"]))
            require(got == want, ("E1 paired delta", ds, field, got, want))
    print("Linkage coverage (E1): 7 clean-coverage rows and paired max-single Reuters/USPS deltas checked.")


def verify_disjoint_linkage(record: dict) -> None:
    require(record["valid"] is True and record["overall_gate"] == "failed_observed_gate", "E2 gate status")
    paper = record["paper"]
    expected_rows = {
        ("reuters", "A"): (5300, ["0.80", "62.69", "41.59", "22.00", "40.10"]),
        ("reuters", "B"): (5300, ["1.05", "56.32", "37.36", "20.00", "36.42"]),
        ("usps", "A"): (4649, ["6.24", "98.19", "54.42", "29.40", "91.92"]),
        ("usps", "B"): (4649, ["6.18", "97.31", "53.93", "31.16", "94.54"]),
        ("mnist", "A"): (7500, ["3.56", "100.00", "55.42", "35.04", "100.00"]),
        ("mnist", "B"): (7500, ["3.79", "100.00", "55.40", "33.48", "99.93"]),
    }
    joint_passes = 0
    for (ds, pool), (n_samples, want_row) in expected_rows.items():
        cell = paper[ds][pool]
        require(cell["n_samples"] == n_samples, (ds, pool, "sample count"))
        require(cell["gate"]["training_free_pair"] is True, (ds, pool, "training_free_pair"))
        require((cell["ref4a_joint"] is None) == (ds == "mnist"), (ds, pool, "ref4a presence"))
        for key in ("wgmm_joint", "wgmm_mean_minus_chance", "wgmm_minus_wkm_mean"):
            _check_t95_from_partitions(cell[key], f"{ds}/{pool}/{key}")
        for mkey in ("precision", "true_pair_recall", "n_covered_ge1"):
            _check_t95_from_partitions(cell["wgmm_mean"][mkey], f"{ds}/{pool}/wgmm_mean.{mkey}")
        _check_t95_from_partitions(cell["wkm_mean"]["precision"], f"{ds}/{pool}/wkm_mean.precision")
        if cell["joint_minus_ref4a"] is not None:
            _check_t95_from_partitions(cell["joint_minus_ref4a"], f"{ds}/{pool}/joint_minus_ref4a")
        joint_passes += int(cell["gate"]["joint_vs_historical"] == "pass")
        got_row = [
            f'{cell["wkm_mean"]["precision"]["mean"] * 100:.2f}',
            f'{cell["wgmm_mean"]["precision"]["mean"] * 100:.2f}',
            f'{cell["wgmm_mean"]["true_pair_recall"]["mean"] * 100:.2f}',
            f'{cell["wgmm_mean"]["n_covered_ge1"]["mean"]:.2f}',
            f'{cell["wgmm_joint"]["mean"] * 100:.2f}',
        ]
        require(got_row == want_row, ("E2 row", ds, pool, got_row, want_row))
    require(joint_passes == 3, ("E2 joint passes", joint_passes))
    exc = paper["reuters"]["B"]["joint_minus_ref4a"]
    require(exc["mean"] < -0.10 and exc["ci95"][0] < -0.10 < exc["ci95"][1], "Reuters Pool B margin crossing")
    require((f'{exc["mean"] * 100:.2f}', f'{exc["ci95"][0] * 100:.2f}', f'{exc["ci95"][1] * 100:.2f}') == ("-10.83", "-16.22", "-5.45"), exc)
    print("Disjoint linkage (E2): 6 pool rows, recomputed Student-t intervals, 6/6 single-field gates, and 3/4 joint passes checked.")


def verify_external_robust(record: dict) -> None:
    require(record["schema"] == "trisofic.external_robust.v2", "External robust v2 schema")
    require(
        record["unit_counts"] == {"dfmr_receipts": 100, "dfmr_digits_units": 50, "rtkm_receipts": 100, "rtkm_fair_units": 100},
        "External robust unit counts",
    )
    require(record["partitions"] == list(range(1860001, 1860006)), "External robust partitions")
    expected_table = {
        "gesture/WGMM": ["0.0837", "7.84", "0.0857", "8.45", "+0.0020", "+0.62"],
        "gesture/DFMR": ["0.0995", "13.46", "0.0990", "15.27", "-0.0005", "+1.81"],
        "reuters/WGMM": ["0.7637", "88.11", "0.6774", "26.67", "-0.0863", "-61.44"],
        "reuters/DFMR": ["0.1487", "20.07", "0.1722", "20.00", "+0.0234", "-0.07"],
        "digits/WGMM": ["0.6279", "79.34", "0.6212", "77.55", "-0.0068", "-1.79"],
        "digits/DFMR": ["0.4264", "59.47", "0.4052", "59.71", "-0.0211", "+0.23"],
        "reuters/WKM": ["0.3696", "0.00", "0.3388", "1.72", "-0.0308", "+1.72"],
        "reuters/RTKM": ["0.1168", "18.43", "0.1411", "18.65", "+0.0243", "+0.22"],
        "reuters/UKM": ["0.0204", "17.24", "0.0115", "16.18", "-0.0089", "-1.06"],
        "digits/WKM": ["0.6549", "82.88", "0.6511", "82.66", "-0.0038", "-0.23"],
        "digits/RTKM": ["0.6006", "82.46", "0.5946", "80.10", "-0.0060", "-2.36"],
        "digits/UKM": ["0.5918", "81.59", "0.5868", "82.88", "-0.0050", "+1.30"],
    }
    rows = record["table_rows"]
    require(set(rows) == set(expected_table), "External robust row keys")
    for key, want_cells in expected_table.items():
        row = rows[key]
        pm = row["partition_means"]
        means = row["means"]
        c_ari, c_rec = pm["clean-f0"]["ari"], pm["clean-f0"]["low_support_recall"]
        f_ari, f_rec = pm["mean_shift-f20"]["ari"], pm["mean_shift-f20"]["low_support_recall"]
        d_ari, d_rec = pm["forged_minus_clean"]["ari"], pm["forged_minus_clean"]["low_support_recall"]
        for arr in (c_ari, c_rec, f_ari, f_rec, d_ari, d_rec):
            require(len(arr) == 5, (key, "expected 5 partition means"))
        require(all(isclose(b - a, d, abs_tol=1e-12) for a, b, d in zip(c_ari, f_ari, d_ari)), (key, "ari delta"))
        require(all(isclose(b - a, d, abs_tol=1e-12) for a, b, d in zip(c_rec, f_rec, d_rec)), (key, "rec delta"))
        recomputed = [
            f"{mean(c_ari):.4f}",
            f"{mean(c_rec) * 100:.2f}",
            f"{mean(f_ari):.4f}",
            f"{mean(f_rec) * 100:.2f}",
            f"{mean(d_ari):+.4f}",
            f"{mean(d_rec) * 100:+.2f}",
        ]
        require(recomputed == want_cells == row["formatted_table_cells"], (key, recomputed, want_cells))
        require(isclose(mean(c_ari), means["clean_ari"], abs_tol=1e-12), (key, "clean_ari mean"))
    for stratum, entry in record["dfmr_paired_contrasts"].items():
        for metric in ("ari", "low_support_recall"):
            _check_t95_from_partitions(entry["paired_DFMR_minus_retained"][metric], f"{stratum}/{metric}")
    require(record["rtkm_iteration_caps"] == {"reuters": 50, "digits": 0}, "RTKM caps")
    require(record["dfmr_non_nominal_component_runs"] == 16, "DFMR non-nominal components")
    dd = record["dfmr_digits"]
    require(dd["clean-f0"]["median_retained_clients"] == 6.0 and dd["mean_shift-f20"]["median_retained_clients"] == 6.0, "DFMR Digits clients")
    require(f'{dd["clean-f0"]["dfmr_posterior"]["ari"]["mean"]:.4f}' == "0.2911", "DFMR Digits clean posterior")
    require(f'{dd["mean_shift-f20"]["dfmr_posterior"]["ari"]["mean"]:.4f}' == "0.2729", "DFMR Digits forged posterior")
    print("External robust baselines: all 72 Table 4 cells (12 rows incl. Digits DFMR & matched-restart RTKM/UKM) and strata checked.")


def verify_view_worlds_digits(record: dict) -> None:
    analytic = record["analytic"]
    require(analytic["q6_grid_exact"] is True, "q6 grid exact flag")
    expected_lb = analytic["beta"] * abs(analytic["V"] - analytic["v"]) / 2.0
    require(isclose(expected_lb, 3.0 / 512.0, abs_tol=1e-15), "analytic 3/512 bound")
    require(isclose(analytic["one_world_lower_bound"], 3.0 / 512.0, abs_tol=1e-15), "stored 3/512 bound")

    expected_digits = {
        "wkm": ("0.35610", "0.54584"),
        "wgmm": ("0.32916", "0.56241"),
    }
    for method, (want_mean, want_max) in expected_digits.items():
        res = record["method_results"][method]
        require(res["pairs"] == 25 and res["distinct_truthful_center_sets"] == 25, (method, "25 distinct pairs"))
        require(all(v == 0.0 for v in res["max_abs_output_difference"].values()), (method, "identical submitted outputs"))
        for metric_name, mdict in res["truthful_target_difference"].items():
            parts = mdict["paired_partition_means"]
            avg = mean(parts)
            hw = T_DF4_95 * stdev(parts) / (len(parts) ** 0.5)
            require(isclose(avg, mdict["mean"], abs_tol=1e-12), (method, metric_name, "mean"))
            require(isclose(avg - hw, mdict["t95"][0], abs_tol=1e-12), (method, metric_name, "t95 low"))
            require(isclose(avg + hw, mdict["t95"][1], abs_tol=1e-12), (method, metric_name, "t95 high"))
        mcenter = res["truthful_target_difference"]["matched_mean_center_distance"]
        require((f'{mcenter["mean"]:.5f}', f'{mcenter["max_pair"]:.5f}') == (want_mean, want_max), (method, "Digits replay"))

    require(len(record["archived_wire"]) == 4, "4 archived wire fixtures")
    for w in record["archived_wire"]:
        require(w["signed_frames"] == 105 and w["raw_frame_count"] == 106, w["case"])
    print("Digits view-worlds replay: Proposition 1 (3/512), 25 WKM/WGMM counterfactual pairs (0.35610 / 0.32916), and 4 wire digests checked.")


def verify_heterogeneity_sweep(record: dict) -> None:
    require(record["regression_max_error_lt_1e12"] is True, "Heterogeneity E1 regression")
    cells = record["cells"]
    require(len(cells) == 18 and all(c["n_units"] == 25 for c in cells.values()), "18 heterogeneity cells x 25 units")
    want = {
        ("usps", "wgmm"): [("100.00", "34.96", "0.00"), ("100.00", "49.88", "0.00"), ("100.00", "50.00", "0.00")],
        ("usps", "wkm"): [("5.49", "12.92", "0.42"), ("0.37", "1.36", "0.52"), ("0.00", "0.00", "0.63")],
        ("usps", "kfed"): [("1.07", "1.68", "0.58"), ("0.00", "0.00", "0.78"), ("0.00", "0.00", "0.89")],
        ("reuters", "wgmm"): [("68.16", "24.44", "0.29"), ("100.00", "47.48", "0.00"), ("100.00", "49.96", "0.00")],
        ("reuters", "wkm"): [("0.38", "0.76", "0.64"), ("0.00", "0.00", "0.56"), ("0.00", "0.00", "0.52")],
        ("reuters", "kfed"): [("0.00", "0.00", "1.08"), ("0.00", "0.00", "1.10"), ("0.00", "0.00", "1.28")],
    }
    for (ds, method), triples in want.items():
        for setting, expected in zip(("0.05", "0.5", "iid"), triples):
            c = cells[f"{ds}_{setting}_{method}"]
            got = (
                f'{c["fields"]["mean"]["precision_1pct"]["mean"] * 100:.2f}',
                f'{c["fields"]["mean"]["n_covered_ge1_1pct"]["mean"]:.2f}',
                f'{c["structure"]["intra_over_global_ratio"]["mean"]:.2f}',
            )
            require(got == expected, ("Table 8 cell", ds, method, setting, got, expected))
    print("Heterogeneity sweep: 18 cells (450 units) and all Table 8 triples checked.")


def verify_timing_decomposition(record: dict) -> None:
    wan_no = record["wan_ssh"]["wgmm_excl_p1860005_outlier"]
    out = record["wan_ssh"]["outlier_case"]["arms"]
    require(f'{out["signed_clear_q6"]["round_total_sec"]:.3f}' == "190.661", "WAN outlier round")
    require(f'{out["signed_clear_q6"]["pub_tail_sec"]:.3f}' == "145.668", "WAN outlier pub")
    require(f'{wan_no["ratio_pre_pub"]["median"]:.2f}' == "2.15", "WAN WGMM pre-pub median")
    require(f'{record["local_ipc"]["wgmm_all5"]["ratio_pre_pub"]["median"]:.2f}' == "3.09", "IPC WGMM pre-pub median")
    shares = [row["crypto_prep_share_pct"] for row in record["same_host_table2b"]]
    require(f"{min(shares):.1f}" == "19.5" and f"{max(shares):.1f}" == "82.6", "Same-host crypto shares")
    print("Timing decomposition: WAN outlier, pre-publication ratios (2.15x / 3.09x), and Table 2B crypto shares checked.")


def verify_prior_ablation_and_confirm(record: dict) -> None:
    pa = record["prior_ablation"]["reuters"]
    require(f'{pa["prune_empty_bgm"]["privacy.mean.1pct.precision"]["absolute"]["mean"] * 100:.2f}' == "0.99", "Prune-empty mean")
    require(f'{pa["prune_empty_bgm"]["privacy.diagonal.1pct.precision"]["absolute"]["mean"] * 100:.2f}' == "89.21", "Prune-empty diag backfire")
    hc = record["hard_confirm"]["by_dataset"]
    require(f'{hc["mnist"]["active_emp_hard"]["privacy.max_single.1pct.precision"]["absolute"]["mean"] * 100:.2f}' == "8.83", "HC MNIST")
    require(f'{hc["usps"]["active_emp_hard"]["privacy.max_single.1pct.precision"]["absolute"]["mean"] * 100:.2f}' == "8.15", "HC USPS")
    require(f'{hc["reuters"]["active_emp_hard"]["privacy.max_single.1pct.precision"]["absolute"]["mean"] * 100:.2f}' == "3.80", "HC Reuters")
    require(f'{hc["usps"]["active_emp_hard"]["utility.test_ari"]["delta_vs_frozen"]["mean"]:.5f}' == "-0.00635", "HC USPS ARI delta")
    require(f'{hc["usps"]["active_emp_hard"]["utility.test_low_support_recall"]["delta_vs_frozen"]["mean"] * 100:.2f}' == "-1.33", "HC USPS LSR delta")
    require(f'{hc["usps_disjoint"]["active_emp_hard"]["privacy.joint.1pct.precision"]["absolute"]["mean"] * 100:.2f}' == "13.35", "HC USPS disjoint")
    print("Prior ablation & hard confirmation: prune-empty diagonal rise (89.21%) and hard empirical moment bounds checked.")


def verify_boundary_closures(record: dict) -> None:
    cal = record["independent_calibration"]["by_pair"]
    passed = sum(
        int(v["operating_point_0_05"]["calibrated"]["fp"] <= 1 and v["operating_point_0_05"]["calibrated"]["tp"] >= 13)
        for v in cal.values()
    )
    require(len(cal) == 4 and passed == 0, "Independent calibration 0/4 gates")
    tps = [v["empirical_max_tp_at_1_fp"] for v in cal.values()]
    require(min(tps) == 4 and max(tps) == 6, "Calibration ex-post upper bound")
    cred = record["execution_credential_receipt"]["methods"]
    rejected = sum(
        1 for mv in cred.values() for cname, cv in mv.items()
        if cname != "clean" and cv["native_accepted"] and not cv["credential_accepted"]
    )
    require(rejected == 5, "Execution credential 5/5 rejections")
    fl = record["wgmm_anonymous_flow_closure"]
    require(fl["total_pools"] == 130 and fl["harmful_merges_blocked_tp"] == 156 and fl["cost_eligible_triggers_above_2pct"] == 199, "Flow closure counts")
    print("Boundary closures: 0/4 calibration, 5/5 credential rejection, and 130-pool flow mask closure checked.")


def verify_latest_supplements(directory: Path) -> None:
    verify_linkage_coverage(_read(directory, "linkage_coverage.json"))
    verify_disjoint_linkage(_read(directory, "disjoint_linkage.json"))
    verify_external_robust(_read(directory, "external_robust.json"))
    verify_view_worlds_digits(_read(directory, "view_worlds_digits.json"))
    verify_heterogeneity_sweep(_read(directory, "heterogeneity_sweep.json"))
    verify_timing_decomposition(_read(directory, "timing_decomposition.json"))
    verify_prior_ablation_and_confirm(_read(directory, "prior_ablation_and_confirm.json"))
    verify_boundary_closures(_read(directory, "boundary_closures.json"))
    verify_revision_supplements(directory)
