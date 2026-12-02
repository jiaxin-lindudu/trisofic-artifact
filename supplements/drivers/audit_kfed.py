"""Reproduce pinned k-FED receipts and score aggregate, center-only batch linkage."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
from math import ceil, sqrt
import os
from pathlib import Path
import sys
from time import perf_counter

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True

PROJECT = Path(os.environ.get("TRISOFIC_WORKSPACE", Path.cwd())).resolve()
AUDIT_HELPERS = Path(os.environ.get("TRISOFIC_AUDIT_HELPERS", PROJECT / "analysis" / "arbiter_view"))
sys.path[:0] = [str(PROJECT), str(AUDIT_HELPERS)]

import numpy as np
import scipy
from scipy.spatial.distance import pdist
from scipy.stats import t
import sklearn
from threadpoolctl import threadpool_limits

import audit_archive as prior
from baselines.author_reproductions import adapters, loader
from experiments import paper_author_cluster_baselines as campaign
from experiments import secure_cosa_paper_extension_numeric as extension
from experiments import secure_cosa_paper_inputs as inputs

SETTINGS = (*prior.SETTINGS, ("usps", "0.05", 50, 128))
SCORES = ("random_pair_precision", "mean_distance_auroc", "mean_distance_precision_at_1pct")
INDEX = prior.load_json(prior.INDEX)
OUTPUT = PROJECT / "results/ifipsec2027_r2_external_kfed_20261201"


@lru_cache(maxsize=1)
def pinned_author():
    """Retain the existing source-verification gate in each worker."""
    return loader.load_kfed(), loader.source_record("kfed")


def rank_metrics(coordinates, origins):
    u, v = np.triu_indices(len(origins), 1)
    # Labels stay inside the synthetic-client benchmark and never enter the score.
    same = origins[u] == origins[v]
    auc, top = prior.separation(pdist(coordinates), same)
    return dict(zip(SCORES, (float(same.mean()), auc, top)), pairs=len(same), same_client_pairs=int(same.sum()))


def run_one(case):
    cohort, folder, setting, partition, initialization = case
    dataset, alpha, n_clients, dimension = setting
    stem = f"{dataset}-{alpha}-p{partition}-i{initialization}"
    directory = PROJECT / folder
    author_path = directory.parent / "author_clustering/kfed" / f"{stem}.json"
    author_receipt = prior.load_json(author_path)
    frozen_path = directory / "units_v2" / f"{stem}-wkm.json"
    frozen_receipt = prior.load_json(frozen_path)
    if prior.digest(frozen_path) != INDEX[f"{cohort}/{stem}-wkm.json"]:
        raise ValueError(f"Frozen comparison receipt changed: {stem}")

    if cohort == "original":
        job = inputs.make_job(dataset, alpha, partition, initialization, "wkm")
        args, xf, xt, _, _, owners, holdout, split = inputs.load_unit(job)
    else:
        job = extension.make_job(cohort, dataset, alpha, partition, initialization, "wkm")
        args, xf, xt, _, _, owners, holdout, split = extension.load_unit(cohort, job)
    binding = (holdout, split)
    for rec in (author_receipt["input"], frozen_receipt, frozen_receipt["input"]):
        if binding != (rec["holdout_sha256"], rec["partition_sha256"]):
            raise ValueError(f"Common input binding failed: {stem}")
    author_input = author_receipt["input"]
    if (author_receipt["status"] != "ok" or len(owners) != n_clients or xf.shape[1] != dimension
            or (author_input["dataset"], author_input["setting"], author_input["partition_seed"],
                author_input["init_seed"], author_input["k"], author_input["features"])
            != (dataset, alpha, partition, initialization, args.components, dimension)):
        raise ValueError(f"Invalid baseline receipt or run grid: {stem}")

    ns, source = pinned_author()
    old = author_receipt["result"]
    if old["source"] != source or old["adapter_sha256"] != prior.digest(Path(adapters.__file__)):
        raise ValueError(f"Pinned author baseline configuration changed: {stem}")
    registered = [owners[c] for c in sorted(owners)]
    clients = [xf[np.asarray(indices, dtype=np.int64)] for indices in registered]
    dev_k = int(ceil(sqrt(args.components)))
    counts = [min(dev_k, len(client)) for client in clients]
    if min(counts) <= 0 or old["settings"]["local_k"] != dev_k:
        raise ValueError(f"Local center count cannot be reconstructed: {stem}")

    with threadpool_limits(1):
        np.random.seed(initialization)
        uploaded, fitted = ns["kfed"](clients, dev_k, int(args.components))
        hashes = {
            "center_sha256": campaign._hash_array(fitted),
            "fit_prediction_sha256": campaign._hash_array(adapters.nearest(xf, fitted)),
            "test_prediction_sha256": campaign._hash_array(adapters.nearest(xt, fitted)),
        }
        if any(value != old[k] for k, value in hashes.items()):
            raise ValueError(f"k-FED cluster/prediction digest did not reproduce for {stem}")
        if (uploaded.shape != (sum(counts), dimension) or len(uploaded) != old["settings"]["uploaded_centers"]
                or not np.isfinite(uploaded).all()):
            raise ValueError(f"Unexpected author upload format: {stem}")

        q6 = np.rint(uploaded * prior.SCALE).astype(np.int64)
        origins = np.repeat(np.arange(n_clients), counts)
        rng = np.random.default_rng(np.random.SeedSequence((partition, initialization, 20261201)))
        order = rng.permutation(len(uploaded))
        shift = rng.integers(-prior.SCALE, prior.SCALE + 1, size=dimension)
        scores = rank_metrics(q6[order] + shift, origins[order])
        invariant = rank_metrics(q6, origins)
        if scores != invariant:
            raise ValueError(f"Shuffling or shared translation changed aggregate separation: {stem}")
        full_precision = rank_metrics(uploaded, origins)

    return dict(dataset=dataset, setting=alpha, cohort=cohort, partition_seed=partition,
                initialization=initialization, client_count=n_clients, local_k=dev_k,
                global_k=int(args.components), uploaded_centers=len(uploaded), **scores,
                full_precision_auroc=full_precision["mean_distance_auroc"],
                full_precision_top_1pct=full_precision["mean_distance_precision_at_1pct"],
                clipping_applied=False, outside_cosa_coordinate_range=int(np.count_nonzero(np.abs(uploaded) > 16.0)),
                affine_view_metric_parity=True, fitted_digests=hashes, holdout_sha256=holdout, partition_sha256=split,
                kfed_receipt_sha256=prior.digest(author_path), cosa_wkm_receipt_sha256=prior.digest(frozen_path))


def interval(values):
    values = np.array(values, dtype=float)
    center = float(values.mean())
    radius = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / sqrt(len(values)))
    return dict(mean=center, ci95=[center - radius, center + radius], n_partitions=len(values))


def aggregate(rows, sealed):
    metric_names = (*SCORES, "full_precision_auroc", "full_precision_top_1pct")
    partitions = {}
    for dataset, _, _, _ in SETTINGS:
        for cohort, _, seeds in prior.BATCHES:
            for partition in seeds:
                units = [row for row in rows if (row["dataset"], row["cohort"], row["partition_seed"])
                         == (dataset, cohort, partition)]
                if sorted(r["initialization"] for r in units) != list(prior.INITIALIZATIONS):
                    raise ValueError("Missing initialization in the audit grid")
                partitions[dataset, cohort, partition] = {
                    k: float(np.mean([row[k] for row in units])) for k in metric_names
                }
    result = {}
    metrics = (*metric_names, "top_1pct_minus_random", "auroc_minus_half")
    for dataset, _, _, _ in SETTINGS:
        keys = [key for key in partitions if key[0] == dataset]
        if len(keys) != 10:
            raise ValueError("Expected ten partitions per dataset")
        for key in keys:
            score = partitions[key]
            score["top_1pct_minus_random"] = score["mean_distance_precision_at_1pct"] - score["random_pair_precision"]
            score["auroc_minus_half"] = score["mean_distance_auroc"] - .5
        entries = {k: interval([partitions[key][k] for key in keys]) for k in metrics}
        for method in ("wkm", "wgmm"):
            table4 = sealed[method]
            lift = {
                key: table4[key]["mean_distance_precision_at_1pct"] - table4[key]["random_pair_precision"]
                for key in keys
            }
            entries[f"frozen_cosa_{method}"] = {
                **{k: interval([table4[key][k] for key in keys]) for k in SCORES},
                "top_1pct_minus_random": interval([lift[key] for key in keys]),
                "kfed_minus_cosa_lift": interval([partitions[key]["top_1pct_minus_random"] - lift[key] for key in keys]),
            }
        result[dataset] = entries
    return result, [{"dataset": a, "cohort": b, "partition_seed": c, **x}
                    for (a, b, c), x in sorted(partitions.items())]


def run():
    started = perf_counter()
    cases = [(cohort, folder, setting, partition, initialization)
             for cohort, folder, seeds in prior.BATCHES
             for setting, partition, initialization in product(SETTINGS, seeds, prior.INITIALIZATIONS)]
    if OUTPUT.exists():
        raise FileExistsError(f"Do not replace completed measurements: {OUTPUT}")
    # Two single-threaded workers leave room for the independent system/protocol studies.
    with ProcessPoolExecutor(max_workers=2) as workers:
        rows = []
        for row in workers.map(run_one, cases, chunksize=1):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(f"{len(rows)}/{len(cases)} digest-matched k-FED units", flush=True)
    archives = [PROJECT / "results" / name / "summary.json"
                for name in ("arbiter_view_audit_b2_20261127", "arbiter_view_audit_usps_20261127")]
    sources = [prior.load_json(path) for path in archives]
    sealed = {method: {
        (row["dataset"], row["cohort"], row["partition_seed"]): row
        for archive in sources for row in archive["partition_means"][method]["clean-f0"]
    } for method in ("wkm", "wgmm")}
    summaries, partition_means = aggregate(rows, sealed)
    report = dict(
        scope=dict(primary_dataset="reuters", conditions=["clean-f0"], number_of_pairs=len(cases),
                   original_and_replication=True, manual_precision=6, near_pair_fraction=prior.NEAR_FRACTION,
                   uploads=["local centers"], withheld_feature_arms=["weight", "covariance", "joint"],
                   affine_view="Evaluator-only coordinate rounding followed by permutation and common translation",
                   interval="Student-t at 95% across ten partition means, each from five initializations",
                   evidence_unit="Method-specific batch association with simulated identities on public datasets"),
        upstream=loader.source_record("kfed"),
        reference_paper="https://proceedings.mlr.press/v139/dennis21a.html",
        references={str(path.relative_to(PROJECT)): prior.digest(path) for path in archives},
        digests=dict(script=prior.digest(Path(__file__)), design=prior.digest(Path(__file__).with_name("protocol.md")),
                     sealed_receipt_index=prior.digest(prior.INDEX), ranking=prior.digest(Path(prior.__file__))),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        evidence=dict(reconstructed_units=len(rows), receipt_digest_matches=len(rows),
                      matched_affine_views=sum(row["affine_view_metric_parity"] for row in rows), encrypted_rounds=0,
                      workers=2, threads_per_worker=1, elapsed_seconds=perf_counter()-started),
        settings=summaries, partition_means=partition_means, units=rows)
    OUTPUT.mkdir(parents=True)
    p = OUTPUT / "summary.json"
    with p.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(p)


if __name__ == "__main__":
    run()
