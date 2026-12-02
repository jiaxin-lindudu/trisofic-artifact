"""Score author eFDPC's reconstructed server view on the frozen Table 4A grid.

This reference driver requires the full research workspace, its retained protocol,
and the upstream checkout. Set TRISOFIC_WORKSPACE and TRISOFIC_AUDIT_HELPERS
for the original archive modules, TRISOFIC_EFDPC_WORK for the audit directory
containing protocol.md, and TRISOFIC_EFDPC_SOURCE for the authors' checkout.
TRISOFIC_EFDPC_RESULTS selects the output directory.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from math import sqrt
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
PROJECT = Path(os.environ.get("TRISOFIC_WORKSPACE", Path.cwd())).resolve()
WORK = Path(os.environ.get("TRISOFIC_EFDPC_WORK", PROJECT / "analysis" / "efdpc_audit")).resolve()
SOURCE = Path(os.environ.get("TRISOFIC_EFDPC_SOURCE", WORK / "author-source")).resolve()
RESULTS = Path(os.environ.get("TRISOFIC_EFDPC_RESULTS", PROJECT / "results" / "efdpc_audit")).resolve()
AUDIT_HELPERS = Path(os.environ.get("TRISOFIC_AUDIT_HELPERS", PROJECT / "analysis" / "arbiter_view"))
COMMIT = "0c2d97b16ce323f2a763fafb13e46aaf3add7391"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(WORK / "matplotlib")
sys.path[:0] = [str(SOURCE), str(PROJECT), str(AUDIT_HELPERS)]

import federated_server as author
from model import shuffler_privacy
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import torch
import audit_archive as prior
from experiments import secure_cosa_paper_extension_numeric as extension
from experiments import secure_cosa_paper_inputs as inputs

SETTINGS = (*prior.SETTINGS, ("usps", "0.05", 50, 128))
METRICS = ("mean_distance_auroc", "mean_distance_precision_at_1pct", "random_pair_precision", "top_1pct_minus_random")
ARMS = ("matched_q6", "native")
INDEX = prior.load_json(prior.INDEX)


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def nonces(payload):
    return list(zip(payload._sh_hi.detach().cpu().tolist(), payload._sh_lo.detach().cpu().tolist()))


def rank(coords, origins):
    ii, jj = np.triu_indices(len(origins), k=1)
    together = origins[ii] == origins[jj]
    jointly = int(together.sum())
    if not 0 < jointly < len(together):
        raise ValueError(f"Both same- and different-client pairs required: {jointly}/{len(together)}")
    chance = float(together.mean())
    auc, precision = prior.separation(pdist(coords), together)
    return dict(zip(METRICS, (auc, precision, chance, precision - chance)),
                pairs=len(together), same_client_pairs=jointly)


def fit_observed(clients, cluster_count, initialization):
    """Observe only API boundaries and independently check reconstruction by nonce."""
    torch.manual_seed(initialization)
    np.random.seed(initialization)
    lib = shuffler_privacy.ShufflerPrivacy
    original_share = lib.client_make_shuffler_payloads
    original_reconstruct = lib.aggregator_reconstruct_from_shufflers_inplace
    owner_by_key = {}
    client_counts = []
    reconstructed = []
    affected_supports = 0
    affected_clients = 0
    local_centers_by_key = {}

    def record_origin(self, *, num_shufflers, federated_model_params):
        nonlocal affected_supports, affected_clients
        payloads = original_share(self, num_shufflers=num_shufflers,
                                  federated_model_params=federated_model_params)
        parent = self.parent
        count = int(parent.c)
        client = len(client_counts)
        client_counts.append(count)
        if count <= 0:
            return payloads
        keys = nonces(payloads[0])
        if len(payloads) != 3 or len(set(keys)) != count or any(nonces(p) != keys for p in payloads):
            raise ValueError("Local peak-to-share binding mismatch")
        if set(keys).intersection(owner_by_key):
            raise ValueError("Nonce repeated across clients")
        invalid = int((~torch.isfinite(parent.n[:count])).sum().item())
        affected_supports += invalid
        affected_clients += bool(invalid)
        centers = numpy(parent.mu[:count]).copy()
        if not np.isfinite(centers).all():
            raise ValueError("Nonfinite local peak center")
        for key, center in zip(keys, centers):
            owner_by_key[key] = client
            local_centers_by_key[key] = center
        return payloads

    def record_server(self, *, shufflers, require_all=True):
        result = original_reconstruct(self, shufflers=shufflers, require_all=require_all)
        model = self.parent
        if not require_all or len(shufflers) != 3 or len(client_counts) != len(clients):
            raise ValueError("Unexpected shuffler or client roster")
        maps = [{key: i for i, key in enumerate(nonces(s))} for s in shufflers]
        if any(len(mapping) != int(s.c) or mapping.keys() != owner_by_key.keys()
               for mapping, s in zip(maps, shufflers)):
            raise ValueError("Shuffled nonce roster differs")
        keys = list(set.intersection(*(set(mapping) for mapping in maps)))
        if len(keys) != int(model.c):
            raise ValueError("Reconstructed peak count differs")

        # Independently sum the actual shuffled shares in the author's integer ring.
        aggregate = None
        sizes = None
        for shuffler, lookup in zip(shufflers, maps):
            order = [lookup[key] for key in keys]
            pieces = numpy(shuffler._sh_qmu)[order]
            masses = numpy(shuffler._sh_qn)[order]
            aggregate = pieces.copy() if aggregate is None else (aggregate + pieces) % shuffler_privacy._M
            sizes = masses.copy() if sizes is None else (sizes + masses) % shuffler_privacy._M
        decoded = numpy(self._decode(torch.from_numpy(aggregate)))
        decoded_supports = np.maximum(numpy(self._decode(torch.from_numpy(sizes))), 0.0)
        order = np.lexsort(decoded.T[::-1])
        centers = numpy(model.mu[:model.c]).copy()
        supports = numpy(model.n[:model.c]).copy()
        if not np.array_equal(centers, decoded[order]) or not np.array_equal(supports, decoded_supports[order]):
            raise ValueError("Independent reconstruction differs from the server view")
        local_centers = np.stack([local_centers_by_key[key] for key in keys])[order]
        if not np.allclose(centers, local_centers, atol=0.5 / shuffler_privacy._SCALE, rtol=0):
            raise ValueError("Reconstructed centers do not match the originating peaks")
        owners = np.asarray([owner_by_key[key] for key in keys], dtype=np.int64)[order]
        reconstructed.append((centers, owners, supports))
        return result

    with patch.object(lib, "client_make_shuffler_payloads", record_origin), \
            patch.object(lib, "aggregator_reconstruct_from_shufflers_inplace", record_server), torch.no_grad():
        model = author.fit_efdpc(clients, cluster_count, rounds=1, num_shufflers=3, device="cpu")
    if len(reconstructed) != 1:
        raise ValueError("Expected one server reconstruction")
    centers, owners, supports = reconstructed[0]
    return model, centers, owners, dict(client_count=len(clients), transmitted_peaks=len(centers),
                                      min_peaks_per_client=min(client_counts), max_peaks_per_client=max(client_counts),
                                      nonfinite_preencode_supports=affected_supports,
                                      clients_with_nonfinite_supports=affected_clients,
                                      zero_reconstructed_supports=int((supports == 0).sum()),
                                      global_surviving_uploads=int(model.c))


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_one(case):
    cohort, folder, dataset, alpha, expected_clients, dimension, partition, initialization = case
    case_key = f"{dataset}-{alpha}-p{partition}-i{initialization}"
    dataset_dir = PROJECT / folder
    frozen_path = dataset_dir / "units_v2" / f"{case_key}-wkm.json"
    frozen = prior.load_json(frozen_path)
    if prior.digest(frozen_path) != INDEX[f"{cohort}/{case_key}-wkm.json"]:
        raise ValueError(f"Frozen comparison receipt changed: {case_key}")
    if cohort == "original":
        job = inputs.make_job(dataset, alpha, partition, initialization, "wkm")
        args, xf, xt, yf, yt, owners, holdout, split = inputs.load_unit(job)
    else:
        job = extension.make_job(cohort, dataset, alpha, partition, initialization, "wkm")
        args, xf, xt, yf, yt, owners, holdout, split = extension.load_unit(cohort, job)
    for receipt in (frozen, frozen["input"]):
        if (holdout, split) != (receipt["holdout_sha256"], receipt["partition_sha256"]):
            raise ValueError(f"Input/split binding mismatch: {case_key}")
    if len(owners) != expected_clients or xf.shape[1] != dimension:
        raise ValueError(f"Unexpected split shape: {case_key}")
    clients = [xf[np.asarray(owners[c], dtype=np.int64)] for c in sorted(owners)]
    if not all(len(client) > 0 for client in clients):
        raise ValueError(f"An empty frozen partition client was supplied: {case_key}")

    t0 = perf_counter()
    with threadpool_limits(1):
        model, peaks, origin, scope = fit_observed(clients, int(args.components), initialization)
        taken = perf_counter() - t0
        q6 = np.rint(peaks.astype(np.float64) * prior.SCALE).astype(np.int64)
        view = rank(q6, origin)
        native = rank(peaks, origin)
        rng = np.random.default_rng(np.random.SeedSequence((partition, initialization, 20261202)))
        permutation = rng.permutation(len(origin))
        translation = rng.integers(-prior.SCALE, prior.SCALE + 1, size=dimension)
        matched = rank(q6[permutation] + translation, origin[permutation])
        if view != matched:
            raise ValueError(f"Common translation/permutation altered q6 ranks: {case_key}")
        predictions = []
        for x, y in ((xf, yf), (xt, yt)):
            labels = author.predict_efdpc(model, np.array(x, copy=True))
            predictions.append({k: adjusted_rand_score(y, v) for k, v in labels.items()})

    return dict(dataset=dataset, alpha=alpha, cohort=cohort, partition=partition, initialization=initialization,
                matched_q6=view, native=native, affine_view_parity=True, runtime_sec=taken,
                holdout_sha256=holdout, partition_sha256=split, comparison_receipt_sha256=INDEX[f"{cohort}/{case_key}-wkm.json"],
                d=dimension, local_k_requested=int(args.components), author_batch_size=int(sqrt(len(xf))),
                fit_ari=predictions[0], test_ari=predictions[1], **scope)


def interval(values):
    n = len(values)
    center = float(np.mean(values))
    radius = float(t.ppf(.975, n - 1) * np.std(values, ddof=1) / sqrt(n))
    return dict(mean=center, ci95=[center - radius, center + radius], n_partitions=n)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["cohort"], row["partition"]].append(row)
    archives = [prior.load_json(PROJECT / "results" / n / "summary.json")
                for n in ("arbiter_view_audit_b2_20261127", "arbiter_view_audit_usps_20261127")]
    comparison = {method: {
        (row["dataset"], row["cohort"], row["partition_seed"]):
        row["mean_distance_precision_at_1pct"] - row["random_pair_precision"]
        for a in archives for row in a["partition_means"][method]["clean-f0"]
    } for method in ("wkm", "wgmm")}
    prior_external = prior.load_json(PROJECT / "results/ifipsec2027_r2_external_kfed_20261201/summary.json")
    comparison["kfed"] = {
        (row["dataset"], row["cohort"], row["partition_seed"]): row["top_1pct_minus_random"]
        for row in prior_external["partition_means"]
    }
    by_data = defaultdict(list)
    for (dataset, cohort, partition), members in sorted(groups.items()):
        if sorted(row["initialization"] for row in members) != list(prior.INITIALIZATIONS):
            raise ValueError(f"Partition does not contain all five initializations: {dataset}, {cohort}, {partition}")
        stats = {f"{arm}.{metric}": mean(r[arm][metric] for r in members)
                 for arm, metric in product(ARMS, METRICS)}
        stats.update({
            f"eFDPC_minus_{k}_lift": stats["matched_q6.top_1pct_minus_random"] - a[dataset, cohort, partition]
            for k, a in comparison.items()
        })
        stats.update({f"test_ari.{k}": mean(r["test_ari"][k] for r in members) for k in ("peaks", "groups")})
        by_data[dataset].append(dict(cohort=cohort, partition=partition, **stats))
    intervals = {}
    for dataset, partitions in by_data.items():
        if len(partitions) != 10:
            raise ValueError(f"Expected ten independent partition means: {dataset}")
        keys = [k for k in partitions[0] if k not in ("cohort", "partition")]
        intervals[dataset] = {key: interval([row[key] for row in partitions]) for key in keys}
    return {"settings": intervals, "partition_means": by_data}


def main():
    parser = ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    opts = parser.parse_args()
    head = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT or subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True).strip():
        raise ValueError("The author checkout must match the frozen clean revision")
    t0 = perf_counter()
    roster = [(cohort, folder, *setting, partition, init)
              for cohort, folder, seeds in prior.BATCHES
              for setting, partition, init in product(SETTINGS, seeds, prior.INITIALIZATIONS)]
    if opts.pilot:
        roster = [c for c in roster if c[0] == "original" and c[-2:] == (1860001, 41)]
    out = RESULTS / ("pilot" if opts.pilot else "full")
    out.mkdir(parents=True)
    manifest = dict(evidence_scope="Archived Table 4A split and observer-only same-client peak association",
                    upstream="https://github.com/mihaozbot/eFDPC", commit=COMMIT, author_rounds=1,
                    shufflers=3, worker_count=opts.workers, threads_per_worker=1, device="cpu",
                    pilot=opts.pilot, roster=roster, python=sys.version.split()[0],
                    torch=torch.__version__, numpy=np.__version__, protocol_sha256=prior.digest(WORK/"protocol.md"),
                    runner_sha256=prior.digest(Path(__file__)))
    save(out / "protocol.json", manifest)
    rows = []
    with ProcessPoolExecutor(max_workers=opts.workers, initializer=worker_init) as pool:
        futures = {pool.submit(run_one, case): case for case in roster}
        for f in as_completed(futures):
            case = futures[f]
            row = f.result()
            save(out / (f"{case[0]}-{case[2]}-p{case[-2]}-i{case[-1]}.json"), row)
            rows.append(row)
            if opts.pilot or len(rows) % 25 == 0:
                print(f"{len(rows)}/{len(roster)} {row['dataset']} {row['runtime_sec']:.2f}s", flush=True)
    rows.sort(key=lambda row: (row["dataset"], row["cohort"], row["partition"], row["initialization"]))
    summary = dict(expected=len(roster), completed=len(rows), elapsed_sec=perf_counter()-t0,
                   condition="clean only", units=rows)
    if not opts.pilot:
        summary.update(summarize(rows))
    save(out / "summary.json", summary)


if __name__ == "__main__":
    main()
