"""Self-contained reference for TriSOFIC's frozen WKM/WGMM core.

This file implements the mathematical operators used by the paper:
public-mass preprocessing, the anchored fixed-point representation, weighted
K-means, and weighted GMM moment matching. It is intentionally smaller than the
private experiment tree: the adaptive flow-veto branch (``outside_majority`` /
``lighter_branch``) and its restart pool are documented in the manuscript and
remain in the private tree; they are not reproduced here. The constants below
are the frozen values used by the reported runs.

Run ``python -B reference_cosa.py`` for a synthetic smoke test. The public
``minimal_repro.py`` is the end-to-end protocol-path demo; this file is the
algorithmic reference for the aggregation equations.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class ReferenceConfig:
    precision: int = 6
    secure_bits: int = 2
    max_abs_value: float = 16.0
    key_bits: int = 2048
    tv_budget: float = 0.05
    ridge: float = 1e-6
    n_init: int = 10
    decode_bound: int = 17


# Frozen dataset-specific cluster counts used in the paper.
DATASET_K = {"digits": 10, "reuters": 10, "usps": 10, "gesture": 5, "letter": 26}


def positive_threshold(values, policy: str = "adaptive") -> tuple[float, dict]:
    """Public positive-mass cap: 2*median, or max(2*median, 2*q75)."""
    positive = np.sort(np.asarray(values, dtype=float)[np.asarray(values) > 0])
    if not len(positive):
        raise ValueError("no positive public client mass")
    median = float(np.median(positive))
    rank = int(ceil(0.75 * len(positive))) - 1
    q75 = float(positive[rank])
    threshold = 2 * median if policy == "fixed" else max(2 * median, 2 * q75)
    return threshold, {"median": median, "q75": q75,
                       "q75_definition": "nearest rank ceil(0.75*N)",
                       "coefficient": 2.0}


def preprocess_masses(raw_masses, client_counts, method: str,
                      weight_policy: str = "enrollment",
                      registered_quotas=None, sample_masses=None):
    """Apply the verifier-visible mass policy before anonymization.

    WKM raw records are cluster masses; WGMM raw records are mixture masses.
    The cap uses declared sample counts, not the sum of pruned mixtures.
    """
    raw = np.asarray(raw_masses, dtype=float)
    counts = np.asarray(client_counts, dtype=int)
    if (method not in ("wkm", "wgmm") or raw.ndim != 1 or not len(raw)
            or counts.ndim != 1 or np.any(counts <= 0)
            or int(counts.sum()) != len(raw) or not np.isfinite(raw).all()
            or np.any(raw < 0) or raw.sum() <= 0):
        raise ValueError("invalid public mass inputs")
    offsets = np.r_[0, np.cumsum(counts)]
    groups = [raw[offsets[i]:offsets[i + 1]].copy() for i in range(len(counts))]
    if method == "wgmm":
        if sample_masses is None:
            raise ValueError("WGMM requires declared sample masses")
        totals = np.asarray(sample_masses, dtype=float)
        if totals.shape != counts.shape or np.any(totals < 0) or not np.isfinite(totals).all():
            raise ValueError("invalid WGMM sample masses")
    else:
        totals = np.array([g.sum() for g in groups])

    adjusted = totals.copy()
    threshold = None
    if weight_policy in ("fixed", "adaptive"):
        threshold, _ = positive_threshold(totals, weight_policy)
        adjusted = np.minimum(totals, threshold)
    elif weight_policy == "enrollment":
        quota = np.asarray(registered_quotas, dtype=float)
        if quota.shape != totals.shape or np.any(quota < 0) or not np.isfinite(quota).all():
            raise ValueError("enrollment policy needs one registered quota per client")
        adjusted = np.minimum(totals, quota)
    else:
        raise ValueError("unknown weight policy")

    if adjusted.sum() <= 0:
        raise ValueError("public policy removed all usable mass")
    result = []
    for index, group in enumerate(groups):
        if totals[index] <= 0:
            if np.any(group):
                raise ValueError("zero declared mass with nonzero records")
            result.append(np.zeros_like(group))
            continue
        if method == "wgmm":
            mixture = group / totals[index]
            result.append(mixture * (adjusted[index] / (adjusted.sum() + 1e-10)))
        else:
            result.append(group * (adjusted[index] / totals[index]))
    return np.concatenate(result), {
        "policy": weight_policy,
        "threshold": threshold,
        "capped_client_count": int(np.count_nonzero(adjusted < totals)),
        "reported_total": float(totals.sum()),
        "processed_total": float(adjusted.sum()),
        "component_counts_preserved": True,
    }


def anchored_grid(points, precision: int):
    """Lexicographic-minimum integer anchor; returns relative points and origin."""
    scale = 10 ** int(precision)
    scaled = np.asarray(points, dtype=float) * scale
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2 ** 51:
        raise ValueError("points exceed exact integer-offset range")
    grid = np.rint(scaled).astype(np.int64)
    origin_index = min(range(len(grid)), key=lambda i: tuple(grid[i]))
    origin = grid[origin_index].copy()
    return (grid - origin).astype(float) / scale, origin.astype(float) / scale


def weighted_kmeans(points, masses, k: int, seed: int = 0, n_init: int = 10,
                    precision: int = 6):
    """Anchored weighted K-means: Eq.(1) with public masses as sample weights."""
    relative, origin = anchored_grid(points, precision)
    weights = np.asarray(masses, dtype=float)
    weights = weights / (weights.sum() + 1e-10)
    fit = KMeans(n_clusters=int(k), random_state=int(seed), n_init=int(n_init)).fit(
        relative, sample_weight=weights)
    return {"centers": fit.cluster_centers_ + origin,
            "labels": fit.labels_,
            "inertia": float(fit.inertia_)}


def weighted_gmm(points, masses, covariances, k: int, seed: int = 0,
                 n_init: int = 10, precision: int = 6,
                 ridge: float = ReferenceConfig.ridge):
    """Weighted GMM moment matching: grouped means plus E[Sigma]+Cov(mu)."""
    points = np.asarray(points, dtype=float)
    masses = np.asarray(masses, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    if covariances.shape != (len(points), points.shape[1], points.shape[1]):
        raise ValueError("one full covariance per record is required")
    km = weighted_kmeans(points, masses, k, seed, n_init, precision)
    labels = km["labels"]
    centers = np.zeros((k, points.shape[1]))
    covs = np.zeros((k, points.shape[1], points.shape[1]))
    weights = np.zeros(k)
    for group in range(k):
        take = (labels == group) & (masses > 0)
        if not take.any():
            star = int(np.argmax(masses))
            centers[group] = points[star]
            covs[group] = covariances[star] + ridge * np.eye(points.shape[1])
            continue
        w = masses[take]
        s = w.sum()
        mu = (w[:, None] * points[take]).sum(axis=0) / s
        diff = points[take] - mu
        cov = np.einsum("i,iab->ab", w, covariances[take]) / s
        cov += np.einsum("i,ia,ib->ab", w, diff, diff) / s
        cov += ridge * np.eye(points.shape[1])
        centers[group] = mu
        covs[group] = cov
        weights[group] = s
    total = weights.sum()
    weights = weights / total if total > 0 else np.full(k, 1.0 / k)
    return {"centers": centers, "covariances": covs, "weights": weights,
            "labels": labels}


def run_reference(means, masses, method: str, k: int, covariances=None,
                  seed: int = 0, n_init: int = 10, precision: int = 6):
    """Dispatch to the reference WKM or WGMM operator."""
    if method == "wkm":
        return weighted_kmeans(means, masses, k, seed, n_init, precision)
    if method == "wgmm":
        if covariances is None:
            raise ValueError("WGMM requires covariances")
        return weighted_gmm(means, masses, covariances, k, seed, n_init, precision)
    raise ValueError("method must be wkm or wgmm")


def smoke_test() -> dict:
    rng = np.random.default_rng(7)
    points = rng.normal(size=(18, 4))
    masses = rng.integers(5, 20, size=18).astype(float)
    covs = np.array([np.eye(4) * 0.05 for _ in range(18)])
    wkm = run_reference(points, masses, "wkm", 3, seed=1, n_init=2)
    wgmm = run_reference(points, masses, "wgmm", 3, covariances=covs, seed=1, n_init=2)
    if wkm["centers"].shape != (3, 4) or wgmm["covariances"].shape != (3, 4, 4):
        raise AssertionError("reference shapes")
    if not np.isfinite(wkm["centers"]).all() or not np.isfinite(wgmm["covariances"]).all():
        raise AssertionError("reference non-finite output")
    return {"wkm_centers": wkm["centers"].shape, "wgmm_covariances": wgmm["covariances"].shape,
            "config": ReferenceConfig().__dict__, "dataset_k": DATASET_K}


if __name__ == "__main__":
    print(smoke_test())
