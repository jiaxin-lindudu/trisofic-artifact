"""Numeric rechecks for the December 2026 TriSOFIC revision supplements."""
from __future__ import annotations

import json
from math import isclose
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _read(directory: Path, name: str):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def _pct(stat):
    return f'{stat["mean"] * 100:.2f}'


def verify_quota_dose(directory: Path) -> None:
    rec = _read(directory, "quota_dose_response.json")
    require(rec["schema"] == "trisofic.ifipsec2027.quota-dose-response.v1", "Dose-response schema")
    require(rec["n_units"] == 300 and rec["fractions"] == [10, 20, 30], "Dose-response design")
    require(rec["not_applicable"]["fraction"] == 40, "40% N/A marker")
    cells = rec["cells"]
    wgmm = cells["reuters_0.05_wgmm"]
    for fraction in ("10", "20", "30"):
        cell = wgmm[fraction]
        require(cell["clean"]["mean"] > 0.75, "Reuters WGMM clean anchor")
        for mode in ("concentrate_100pct", "coordinated_dir"):
            delta = cell[f"delta_{mode}"]
            require(isclose(delta["mean"], cell[mode]["mean"] - cell["clean"]["mean"], abs_tol=1e-12),
                    ("ARI delta", fraction, mode))
    conc20 = wgmm["20"]["delta_concentrate_100pct"]
    coord20 = wgmm["20"]["delta_coordinated_dir"]
    require(f'{conc20["mean"]:.3f}' == "-0.096" and f'{coord20["mean"]:.3f}' == "-0.083",
            "Reuters WGMM 20% paired ARI")
    require(conc20["ci_hi"] < 0 and coord20["ci_hi"] < 0, "20% CIs exclude zero")
    digits = cells["digits_0.5_wkm"]["10"]["delta_concentrate_100pct"]
    require(f'{digits["mean"]:.3f}' == "-0.038" and digits["ci_hi"] < 0, "Digits WKM 10% boundary")
    recall = rec["recall_checks"]["reuters_0.05_wgmm"]
    require(f'{recall["clean"]["mean"]:.2f}' == "88.11", "Reuters WGMM clean recall")
    require(f'{recall["concentrate_100pct"]["mean"]:.2f}' == "38.01", "Reuters WGMM concentration recall")
    require(f'{recall["coordinated_dir"]["mean"]:.2f}' == "4.15", "Reuters WGMM coordinated recall")
    require(recall["coordinated_dir"]["ci95"][0] < 0 < recall["coordinated_dir"]["ci95"][1],
            "Coordinated recall interval spans zero")
    print("Dose-response: 300 paired units; Reuters WGMM ARI -0.096/-0.083, recall 38.01/4.15; Digits WKM -0.038; 40% N/A.")


def verify_baseline_table(directory: Path) -> None:
    rec = _read(directory, "baseline_comparison.json")
    require(rec["schema"] == "trisofic.ifipsec2027.p0p2.baseline_table.v1", "Baseline schema")
    require(len(rec["cells"]) == 15 and len(rec["paired_vs_cosa"]) == 15, "15 clean settings")
    require(set(rec["source_units"].values()) == {375}, "375 source units per method")
    require(rec["hyperparameters"]["fkdc"]["laplace_scale"] == 0.1, "FKDC scale")
    reuters = rec["cells"]["reuters_0.05"]
    require(f'{reuters["cosa_wgmm"]["ari"]["mean"]:.4f}' == "0.7637", "Reuters WGMM clean ARI")
    require(f'{reuters["cosa_wgmm"]["lsr"]["mean"]:.2f}' == "88.11", "Reuters WGMM clean LSR")
    usps = rec["paired_vs_cosa"]["usps_iid"]["cosa_wgmm_minus_kfed_ari"]
    require(f'{usps["mean"]:.3f}' == "-0.027" and usps["ci_hi"] < 0, "USPS IID WGMM-kFED bound")
    print("Clean baselines: 15 settings x 4 methods; Reuters WGMM 0.7637/88.11 and USPS IID -0.027 checked.")


def verify_protocol_hardening(directory: Path) -> None:
    rec = _read(directory, "protocol_hardening.json")
    require(rec["schema"] == "trisofic.ifipsec2027.p0p1.protocol_audit.v1", "Hardening schema")
    tests = rec["adversarial_tests"]
    require(all(tests[f"test_{i}_{name}"]["passed"] for i, name in (
        (1, "mitm_key_substitution"), (2, "tampered_arbiter_result"),
        (3, "range_25_attack"), (4, "malformed_slot_unattributed_dos"))), "Four hardening tests")
    modes = rec["publication_modes"]
    expected = {"dual_full_json": 101008350, "dual_upper_f64_b64": 24196350,
                "dual_centers_only": 1029500, "legacy_double_json": 176508950}
    require({k: v["publication_to_clients_bytes"] for k, v in modes.items()} == expected,
            "Publication byte ladder")
    attempt = rec["third_guard_attempt"]
    require(attempt["status"] == "tested_and_rolled_back" and attempt["guard_bits"] == 3, "Third-guard rollback")
    wrap = attempt["test4_interior_slot_wrap"]
    require(all(not case["arbiter_aborted"] for case in wrap.values()), "Interior-slot wrap negative result")
    require(attempt["test3_range25_aborted"] and attempt["test1_rejected"] and attempt["test2_rejected"],
            "Third-guard positive checks")
    boundaries = rec["decode_boundary_controls"]["reuters_0.05_wgmm"]
    require(f'{boundaries["slack_2x_inflate"]["lsr"]["mean"]:.2f}' == "70.30", "Slack-2x recall")
    require(f'{boundaries["boundary_16"]["lsr"]["mean"]:.2f}' == "0.00", "Boundary-16 recall")
    require(f'{boundaries["boundary_16"]["ari"]["mean"]:.4f}' == "0.6839", "Boundary-16 ARI")
    require(f'{boundaries["boundary_31"]["center_shift"]["mean"]:.4f}' == "87.6879", "Boundary-31 shift")
    require(boundaries["boundary_31"]["lsr"]["mean"] == 0.0, "Boundary-31 recall")
    fixed = rec["fixed_prior_summary"]["reuters"]
    require((f'{fixed["alpha_0.05"]["strongest_precision_1pct"] * 100:.2f}',
             f'{fixed["alpha_0.5"]["strongest_precision_1pct"] * 100:.2f}',
             f'{fixed["iid"]["strongest_precision_1pct"] * 100:.2f}') == ("2.32", "2.57", "0.00"),
            "Fixed-prior precision")
    require((f'{fixed["alpha_0.05"]["coverage_1pct"]:.2f}',
             f'{fixed["alpha_0.5"]["coverage_1pct"]:.2f}',
             f'{fixed["iid"]["coverage_1pct"]:.2f}') == ("1.16", "0.08", "0.00"),
            "Fixed-prior coverage")
    print("Hardening: four tests, 176.51/101.01/24.20/1.03 MB ladder, rolled-back third guard, decode boundaries, and fixed-prior summary checked.")


def verify_tie_free_linkage(directory: Path) -> None:
    rec = _read(directory, "tie_free_linkage.json")
    require(rec["schema"] == "trisofic.ifipsec2027.tie-free-linkage.v1", "Tie-free schema")
    cells = rec["cells"]
    require(f'{cells["digits_wgmm"]["tie_free_precision_mean"]:.4f}' == "0.1392", "Digits tie-free")
    require(f'{cells["reuters_wgmm"]["tie_free_precision_mean"]:.4f}' == "0.3453", "Reuters tie-free")
    require(cells["usps_wgmm"]["n_units_with_no_pairs_below_cut"] == 50, "USPS tie-only units")
    require(cells["usps_wgmm"]["tie_free_precision"].startswith("not_estimable"), "USPS tie-free status")
    print("Tie-free linkage: Digits 0.1392, Reuters 0.3453; USPS WGMM is tie-only in 50/50 units.")


def verify_signed_run_inventory(directory: Path) -> None:
    rec = _read(directory, "signed_run_inventory.json")
    require(rec["schema"] == "trisofic.ifipsec2027.signed-run-inventory.v1", "Inventory schema")
    cohorts = rec["cohorts"]
    require(sum(cohorts.values()) == rec["entries_total"] == 2913, "Inventory entries")
    require(rec["entries_total"] - rec["duplicate_reused_letter_receipt"] == rec["distinct_sessions"] == 2912,
            "Distinct sessions")
    require(rec["process_level_receipts"]["total"] == 114, "Process-level receipts")
    print("Signed-run inventory: 300+2,600+10+3 entries, 2,912 distinct sessions, 114 process-level receipts.")


def verify_revision_supplements(directory: Path) -> None:
    verify_quota_dose(directory)
    verify_baseline_table(directory)
    verify_protocol_hardening(directory)
    verify_tie_free_linkage(directory)
    verify_signed_run_inventory(directory)
