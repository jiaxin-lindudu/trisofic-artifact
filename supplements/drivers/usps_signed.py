"""Run a frozen USPS stand-alone ablation pair per method, with offline replay."""

import json
import os
from itertools import product
from pathlib import Path
import sys
from time import perf_counter
import traceback

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
PROJECT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(PROJECT))

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import paper_ablation_signed_reuters as b1
from experiments import paper_ablation_wire_verify as replay
from experiments import paper_overnight_frozen_signed as overnight
from experiments.secure_cosa_local_runtime import atomic_json, file_sha256


OUT = PROJECT / "results/ifipsec2027_r1_usps_signed_20261201"
RUNS = (1860001, 41)


def plan():
    archive_index = b1.read(b1.RECEIPT_INDEX)
    cases = []
    for method, condition in product(b1.ARMS, (b1.CLEAN, b1.MEAN)):
        case = overnight.make_case(None, "usps", "0.05", *RUNS, method, condition, {})
        case["id"] = case["case_id"]
        case["archive_arm"] = b1.ARMS[method]
        if case["sha256"]["unit"] != archive_index[f'original/{case["job_id"]}.json']:
            raise ValueError(f'{case["case_id"]}: receipt differs from the sealed index')
        cases.append(case)
    result = dict(
        design="Representative USPS signed ablation and offline replay at one preselected archived partition/init.",
        dataset="usps", alpha=0.05, partition=RUNS[0], initialization=RUNS[1],
        conditioning="One matched clean and center-forgery case per stand-alone ablation (quota WKM and original_F WGMM).",
        signed_topology="Same host, actual three protocol processes, one role simulating clients.",
        precision=6, bits=2048, packing="batch", max_abs_tolerance=b1.TOLERANCE,
        cases=cases, sealed_index_sha256=file_sha256(b1.RECEIPT_INDEX),
        builders={method: b1.builder_spec(method) for method in b1.ARMS},
        source_sha256={**b1.source_bindings(), "driver": file_sha256(__file__),
                       "wire_replay": file_sha256(replay.__file__)},
        script_budget="One controller plus the three protocol roles, one BLAS thread per process.",
    )
    path = OUT / "plan.json"
    if path.exists():
        if b1.read(path) != result:
            raise ValueError("Existing results use a different signed plan")
    else:
        atomic_json(path, result)
    return result, file_sha256(path)


def checked_input(case):
    paths = {key: Path(value) for key, value in case["files"].items()}
    if any(file_sha256(path) != case["sha256"][key] for key, path in paths.items()):
        raise ValueError("Archive changed after the plan was frozen")
    archive = b1.read(paths["unit"])
    job = archive["job"]
    expected_job = (case["job_id"], "usps", "0.05", *RUNS, case["method"], 6, 10, 50)
    fields = ("job_id", "dataset", "setting", "partition_seed", "init_seed", "method", "precision", "n_init", "N")
    if (tuple(job[field] for field in fields) != expected_job
            or archive["plan_v2_sha256"] != case["sha256"]["numeric_plan"]):
        raise ValueError("Unexpected frozen USPS recipe")
    unit = b1.inputs.load_unit(job)
    if unit[6:] != (archive["holdout_sha256"], archive["partition_sha256"]):
        raise ValueError("USPS split/partition differs from the archived receipt")
    # Reconstruct when cache is unavailable, retaining the independently sealed order.
    payload, declarations, quotas, order = overnight.restore(case, archive, unit, paths)
    packed, _ = b1.numeric.packed(payload, declarations, job["method"], quotas, order, 6, "enrollment")
    binding = b1.transport._relative_input_hash(*packed, 6)
    if binding != archive["conditions"][case["condition"]]["transport_input_digest"]:
        raise ValueError("Reconstructed ablation input differs from its sealed numerical receipt")
    return archive, unit[1:5], (payload, declarations, quotas, order), packed, binding


def run_case(case, plan_hash, builder):
    receipt = OUT / "receipts" / f'{case["case_id"]}.json'
    capture = OUT / "wire" / case["case_id"]
    if receipt.exists():
        result = b1.read(receipt)
        if result["plan_sha256"] != plan_hash or not result["passed"]:
            raise ValueError(f'{case["case_id"]}: previous result is incompatible')
        return result
    if capture.exists():
        raise ValueError(f'{capture}: retained incomplete run requires a fresh destination')

    start = perf_counter()
    evidence = None
    try:
        archive, arrays, original, packed, binding = checked_input(case)
        job = archive["job"]
        method = job["method"]
        config = (method, job["k"], job["init_seed"], job["n_init"], 6)
        if method == "wkm":
            model, _ = b1.methods.aggregate_records(*packed, *config, **builder["kwargs"])
        else:
            models, _ = b1.original_f(*packed, *config, **builder["kwargs"])
            model = models[case["archive_arm"]]
        # Reproduce the archived stand-alone plaintext before starting the protocol.
        b1.archive_quality(model, case, archive, arrays, packed, original[3])
        evidence, paired = b1.signed_round(case, archive, arrays, original, builder, capture)
        checks, clear, _, predicted = b1.protocol_checks(case, evidence, paired, arrays, b1.TOLERANCE)
        if evidence["job"]["builder"] != builder or evidence["job"]["weight_policy"] != "enrollment":
            raise ValueError("Unexpected stand-alone model or quota policy in the signed round")
        archived = b1.archive_quality(clear, case, archive, arrays, packed, original[3])
        stored = archive["conditions"][case["condition"]]["arms"][case["archive_arm"]]
        if any(predicted[split] != stored[f"{split}_prediction_sha256"] for split in predicted):
            raise ValueError("Signed predictions differ from the sealed fixed-point arm")
        wire = replay.reverify(capture)
        # Report counts and checks. The source transcript and its public keys remain the artifact.
        wire.pop("negative_fixtures", None)
        if not wire["passed"] or wire["signed_frames"] != 2 * job["N"] + 5:
            raise ValueError("Offline transcript check failed")
        result = dict(case_id=case["case_id"], plan_sha256=plan_hash, passed=True,
                      method=method, condition=case["condition"], builder=builder, clear_archive=archived,
                      archived_fixture_binding=binding, checks=checks, protocol=evidence, wire_replay=wire,
                      signed_prediction_sha256=predicted, elapsed_seconds=perf_counter() - start)
        atomic_json(receipt, result)
        return result
    except Exception:
        atomic_json(OUT / "failures" / f'{case["case_id"]}.json',
                    dict(case_id=case["case_id"], plan_sha256=plan_hash, passed=False,
                         protocol=evidence, error=traceback.format_exc()))
        raise


def main():
    study, plan_hash = plan()
    rows = []
    with threadpool_limits(1):
        for case in study["cases"]:
            print(f'Start {case["case_id"]}', flush=True)
            result = run_case(case, plan_hash, study["builders"][case["method"]])
            rows.append(result)
            print(f'Passed {result["case_id"]} in {result["elapsed_seconds"]:.1f} s', flush=True)
    wire_rows = [row["wire_replay"] for row in rows]
    summary = dict(plan_sha256=plan_hash, passed=len(rows) == 4, cases=[row["case_id"] for row in rows],
                   fit_and_test_matches=sum(row["checks"]["fit_predictions_identical"] and
                                           row["checks"]["test_predictions_identical"] for row in rows),
                   wire_sessions=len(wire_rows), signed_frames=sum(row["signed_frames"] for row in wire_rows),
                   application_frames=sum(row["captured_application_frames"] for row in wire_rows),
                   rejection_checks_passed=sum(sum(row["negative_checks"].values()) for row in wire_rows),
                   numeric_error_by_case={row["case_id"]: row["protocol"]["errors"] for row in rows},
                   clean_archived_metrics={row["method"]: row["clear_archive"]["metrics"]["test"]
                                           for row in rows if row["condition"] == b1.CLEAN},
                   seconds_by_case={row["case_id"]: row["elapsed_seconds"] for row in rows})
    atomic_json(OUT / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("passed", "fit_and_test_matches", "wire_sessions",
                                                     "signed_frames", "application_frames")}), flush=True)


if __name__ == "__main__":
    main()
