"""Measure Table 4B joint aggregate rankings on the exact sealed jitter recipe."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
PROJECT = Path(os.environ.get("TRISOFIC_WORKSPACE", Path.cwd())).resolve()
AUDIT_HELPERS = Path(os.environ.get("TRISOFIC_AUDIT_HELPERS", PROJECT / "analysis" / "arbiter_view"))
LOCAL_TRANSFORM_HELPERS = Path(os.environ.get(
    "TRISOFIC_LOCAL_TRANSFORM_HELPERS", PROJECT / "analysis" / "local_transform"
))
sys.path[:0] = [str(PROJECT), str(AUDIT_HELPERS), str(LOCAL_TRANSFORM_HELPERS)]

import audit_wgmm_mean_sensitivity as prior
import audit_local_wgmm as table4b
import numpy as np
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from experiments.secure_cosa_local_runtime import atomic_json, file_sha256


OUT = PROJECT / "results/ifipsec2027_r1_jitter_joint_20261201"
ARMS = ("q6", "gaussian_010", "gaussian_030")
JOINT = ("joint_auroc", "joint_precision_at_1pct")
SINGLE = ("mean_auroc", "mean_top1", "weight_auroc", "weight_top1",
          "diagonal_auroc", "diagonal_top1", "random_top1")
IDENTITY = ("dataset", "cohort", "partition_seed", "initialization")


def load(path):
    return prior.common.load_json(path)


def freeze():
    old_plan = load(prior.OUTPUT / "plan.json")
    old_summary = load(prior.OUTPUT / "summary.json")
    old_hash = file_sha256(prior.OUTPUT / "plan.json")
    case_ids = [prior.job_id(case) for case in prior.CASES]
    if (old_plan["job_ids"] != case_ids or old_summary["plan_sha256"] != old_hash
            or old_summary["unit_count"] != len(case_ids) or old_summary["missing_units"] != 0
            or any(old_plan["recipe"][a] != list(prior.RECIPE[a]) for a in ARMS)
            or old_plan["sources_sha256"]["source"] != file_sha256(prior.__file__)
            or old_plan["sources_sha256"]["archive_metric_helper"] != file_sha256(prior.common.__file__)):
        raise ValueError("The source plan or reproducible transformation differs from the sealed jitter run")
    table_summary = table4b.OUT / "summary.json"
    plan = dict(
        condition=prior.CONDITION, arms=list(ARMS), datasets=[s[0] for s in prior.SETTINGS],
        study="Aggregate-only cross-cohort same-source pair ranking on clean public benchmark fixtures.",
        sealed_plan_sha256=old_hash, sealed_summary_sha256=file_sha256(prior.OUTPUT / "summary.json"),
        sealed_units_sha256={case: file_sha256(prior.OUTPUT / "units" / (case + ".json")) for case in case_ids},
        table4b_summary_sha256=file_sha256(table_summary), driver_sha256=file_sha256(__file__),
        table4b_source_sha256=file_sha256(table4b.__file__), logistic_source_sha256=file_sha256(prior.b2.__file__),
        features=list(prior.b2.FEATURES["wgmm"]), solver=prior.b2.LOGISTIC,
        cohorts=[list(direction) for direction in prior.b2.HOLDOUT_DIRECTIONS],
        classes="No named identity labels. Simulated ownership supplies pair truth for aggregate ranking only.",
        estimator="Unweighted L2 logistic regression with scalers fitted on training cohorts only.",
        units_per_dataset=50, partition_interval="Paired Student-t interval over 10 partition means conditional on cohort fits.",
        accounting="2 datasets x 2 train/evaluation directions x (1 q6 control + 2 Gaussian doses) = 12 fits.",
    )
    path = OUT / "plan.json"
    if path.exists():
        if load(path) != plan:
            raise ValueError("Existing audit folder is bound to a different plan")
    else:
        prior.write_frozen(path, plan)
    return plan, load(table_summary)["by_dataset"], file_sha256(path)


def reconstruct(case, plan):
    name = prior.job_id(case)
    path = prior.OUTPUT / "units" / f"{name}.json"
    saved = load(path)
    if file_sha256(path) != plan["sealed_units_sha256"][name] or saved["plan_sha256"] != plan["sealed_plan_sha256"]:
        raise ValueError(f"Sealed unit changed: {name}")
    # Table 4B already adopts this read-only way to recreate the USPS clean summary bundle.
    with patch.object(prior.uploads, "fit_and_mutate", table4b.clean_only_fit):
        job, _, packed, truth, clean, binding = prior.clean_fixture(case)
    clean_digests = clean["arms"]["retained"]
    if (binding != saved["binding"] or name != job["job_id"] or any(
            saved["baseline"][key] != clean_digests[key]
            for key in ("model_sha256", "fit_prediction_sha256", "test_prediction_sha256"))):
        raise ValueError(f"Sealed q6 input and prediction bindings differ: {name}")
    x, weights, covariance = packed
    base = table4b.audit_features(x, weights, covariance)
    distances = base[:, 0]
    positive = distances[distances > 0]
    scale = float(np.median(positive) / (prior.common.SCALE * np.sqrt(x.shape[1])))
    if not len(positive) or scale != saved["calibration_coordinate_scale"]:
        raise ValueError(f"Sealed calibration scale differs: {name}")
    seed = int.from_bytes(sha256(f"{prior.SEED_DOMAIN}:{name}".encode("ascii")).digest()[:8], "little")
    draws = np.random.default_rng(seed).standard_normal(x.shape)
    all_means = {"q6": distances}
    for arm in ARMS:
        archived = saved["variants"][arm]
        if arm != "q6":
            changed, clipped = prior.transformed_means(x, draws, scale, arm)
            rmse = float(np.sqrt(np.mean((changed - x) ** 2)))
            if rmse != archived["input_mean_rmse"] or clipped != archived["input_mean_clipped_fraction"]:
                raise ValueError(f"Sealed transformed input differs: {name} {arm}")
            all_means[arm] = pdist(np.rint(changed * prior.common.SCALE).astype(np.int64))
        measured = prior.common.separation(all_means[arm], truth)
        if measured != (archived["mean_auroc"], archived["mean_top1"]):
            raise ValueError(f"Sealed original rank scores differ: {name} {arm}")
    fixed = saved["fixed_fields"]
    if (prior.common.separation(base[:, 1], truth) != (fixed["weight_auroc"], fixed["weight_top1"])
            or prior.common.separation(base[:, 2], truth) != (fixed["diagonal_auroc"], fixed["diagonal_top1"])
            or float(truth.mean()) != fixed["random_top1"]):
        raise ValueError(f"Sealed unchanged fields or source grouping differ: {name}")
    identity = {key: saved[key] for key in IDENTITY}
    return identity, truth, base[:, 1:], all_means, {
        arm: {key: saved["variants"][arm][key] for key in prior.METRICS[2:]}
        for arm in ARMS
    }


def fit_arms(rows, dataset, baseline):
    outcomes, logs = {}, {}
    for arm in ARMS:
        entries = [dict(**identity, truth=truth, data=np.column_stack((means[arm], fixed)))
                   for identity, truth, fixed, means, _ in rows]
        outcomes[arm], logs[arm] = prior.b2.benchmark_group(entries, prior.b2.FEATURES["wgmm"], {}, "jitter")
        del entries
    key_fields = IDENTITY[1:]
    metrics = (*JOINT, "random_pair_precision", "mean_distance_auroc", "mean_distance_precision_at_1pct",
               "weight_gap_auroc", "weight_gap_precision_at_1pct", "diagonal_distance_auroc",
               "diagonal_distance_precision_at_1pct", *prior.METRICS[2:])
    out = {}
    for arm in ARMS:
        unit_rows = []
        deltas = []
        for identity, _, _, _, utility in rows:
            key = tuple(identity[field] for field in key_fields)
            values = {**outcomes[arm][key], **utility[arm]}
            reference = {**outcomes["q6"][key], **utility["q6"]}
            unit_rows.append({**identity, **{metric: values[metric] for metric in metrics}})
            deltas.append({**identity, **{metric: values[metric] - reference[metric] for metric in metrics}})
        with patch.object(prior.common, "SETTINGS", tuple(s for s in prior.SETTINGS if s[0] == dataset)):
            parts, means = prior.common.summarize(unit_rows, metrics)
            paired_parts, paired = prior.common.summarize(deltas, metrics)
        out[arm] = dict(metrics=means[dataset], paired_delta=paired[dataset], units=unit_rows,
                        partition_means=parts, paired_partition_deltas=paired_parts,
                        cohort_fit=logs[arm])
        if arm == "q6":
            for metric in (*JOINT, "random_pair_precision"):
                recorded = baseline["q6"]["metrics"][metric]["mean"]
                if abs(recorded - means[dataset][metric]["mean"]) > 1e-9:
                    raise ValueError(f"Table 4B q6 aggregate failed exact tolerance at {dataset} {metric}")
    return out


def main():
    start = perf_counter()
    plan, reference, plan_hash = freeze()
    summary_path = OUT / "summary.json"
    if summary_path.exists():
        raise FileExistsError("This joint diagnostic is already sealed")
    result = {}
    with threadpool_limits(1):
        for dataset in plan["datasets"]:
            path = OUT / f"{dataset}.json"
            if path.exists():
                prior_result = load(path)
                if prior_result["plan_sha256"] != plan_hash:
                    raise ValueError(f"Previously completed dataset binds another plan: {dataset}")
                result[dataset] = prior_result["variants"]
                continue
            rows = []
            for count, case in enumerate((case for case in prior.CASES if case[0] == dataset), 1):
                rows.append(reconstruct(case, plan))
                if count % 5 == 0:
                    print(f"{dataset} {count}/50 sealed jitter fixtures reproduced", flush=True)
            result[dataset] = fit_arms(rows, dataset, reference[dataset])
            atomic_json(path, dict(plan_sha256=plan_hash, variants=result[dataset]))
            print(f"{dataset} 6 cross-cohort fits completed", flush=True)
    outcome = dict(plan_sha256=plan_hash, datasets=result, input_units=100, joint_fits=12,
                   new_jitter_joint_fits=8, q6_control_fits=4, global_refit_count=0,
                   sealed_utility_metrics_reused=True, clean_usps_batches_reconstructed=50,
                   elapsed_seconds=perf_counter()-start)
    atomic_json(summary_path, outcome)
    print(json.dumps({dataset: {arm: {metric: result[dataset][arm]["metrics"][metric]["mean"]
                                      for metric in JOINT} for arm in ARMS} for dataset in result}), flush=True)


if __name__ == "__main__":
    main()
