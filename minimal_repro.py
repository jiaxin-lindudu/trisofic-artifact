"""Public-data end-to-end reproducer for the TriSOFIC hardened wire path.

The script uses only public data (``sklearn.datasets.load_digits``), local WKM
summaries per client, 2048-bit Paillier ciphertext-domain blinding and
rerandomization, Ed25519 signed frames, q6 fixed-point packing, anchored weighted
k-means aggregation, and fail-closed range decoding.

It is a public-data protocol-path check, not a replacement for the paper's full
benchmark suite (which runs 5 partitions x 5 starts over Digits, USPS, Gesture,
Reuters, and Letter with the full BGM/WKM/WGMM adaptive solver).

Run from the artifact root::

    python -B minimal_repro.py

Exit code 0 means all checks passed, including Test 4's deliberately negative
interior-slot-wrap check (recording that a carry into an adjacent slot evades
the tightened range decoder while leaking a +1e-6 carry, whereas a last-slot
overflow is caught cleanly).
"""
from __future__ import annotations

import json
import math
import secrets

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA


SCALE = 10**6
BIAS = 1 << 24
SLOT_BITS = 27
SLOT_MASK = (1 << SLOT_BITS) - 1
PUBLIC_MAX = 16
DECODE_BOUND = 17
K = 4
N_CLIENTS = 4
SEED = 20261208

# Fixed 1024-bit primes keep the demo deterministic and avoid runtime key search.
P = 155888083603064214007181255795063281614967590852003102920087476846350086488896599291139600167665281239608248101747884895384738448308451028421688898534051505483997978057088951291789035017481370742529440931884680504752107297661896549800461370128591161050744329841835448353595956762745168525320096571577056764261
Q = 94979888974978803623068561415491495166890350603227412638867337106876847489377941838146571997374312505366740687044479807604321044007129997276495851606990209868521189890552920926995639919265602096615811179276223299531561768408173456798659853630543548362695933061297303308267147503900230382046036397292657198307
N = P * Q
N2 = N * N
LAMBDA = math.lcm(P - 1, Q - 1)
MU = pow(LAMBDA, -1, N)


class Paillier:
    """Additive Paillier with packed fixed-point integers per ciphertext."""

    def encrypt(self, value: int) -> int:
        r = secrets.randbelow(N - 1) + 1
        return ((1 + N * value) * pow(r, N, N2)) % N2

    def decrypt(self, ciphertext: int) -> int:
        u = pow(ciphertext, LAMBDA, N2)
        return (((u - 1) // N) * MU) % N

    def rerandomize(self, ciphertext: int) -> int:
        r = secrets.randbelow(N - 1) + 1
        return (ciphertext * pow(r, N, N2)) % N2


def encode_slot(value: float) -> int:
    integer = int(round(float(value) * SCALE)) + BIAS
    if not 0 <= integer <= SLOT_MASK:
        raise ValueError("packed field exceeds the q6 slot mask")
    return integer


def encode_vector(values: np.ndarray) -> int:
    """q6 packing: one biased, masked 27-bit field per coordinate."""
    packed = 0
    for slot, value in enumerate(np.asarray(values, dtype=float).ravel()):
        packed += encode_slot(float(value)) << (SLOT_BITS * slot)
    return packed


def decode_vector(raw: int, n_slots: int, bound: int = DECODE_BOUND, additions: int = 2) -> np.ndarray:
    """Decode with T accumulated biases, failing closed on bit overflow or bound excess."""
    if raw < 0 or (raw >> (SLOT_BITS * n_slots)):
        raise ValueError("decode aborted: slot bit overflow across packed boundary")
    out = np.empty(n_slots, dtype=float)
    for slot in range(n_slots):
        field = (raw >> (SLOT_BITS * slot)) & SLOT_MASK
        value = (field - additions * BIAS) / SCALE
        if abs(value) > bound + 1e-12:
            raise ValueError(f"decode aborted: slot {slot} value {value:.6f} exceeds +/-{bound}")
        out[slot] = value
    return out


def canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def signed(private: Ed25519PrivateKey, round_id: str, kind: str, payload: dict) -> dict:
    body = {"round": round_id, "kind": kind, "payload": payload}
    return {"body": body, "sig": private.sign(canonical(body)).hex()}


def verify(public: Ed25519PublicKey, frame: dict) -> bool:
    try:
        public.verify(bytes.fromhex(frame["sig"]), canonical(frame["body"]))
        return True
    except Exception:
        return False


def local_summaries():
    digits = load_digits()
    raw = digits.data.astype(float) / 16.0
    x = PCA(n_components=10, random_state=SEED).fit_transform(raw)
    rng = np.random.default_rng(SEED)
    shards = np.array_split(rng.permutation(len(x)), N_CLIENTS)
    records = []
    quotas = []
    for i, idx in enumerate(shards):
        km = KMeans(n_clusters=K, n_init=2, random_state=SEED + i).fit(x[idx])
        counts = np.bincount(km.labels_, minlength=K).astype(float)
        records.append((km.cluster_centers_, counts))
        quotas.append(float(len(idx)))
    return records, quotas, x


def cap_by_quotas(records, quotas) -> tuple[np.ndarray, np.ndarray]:
    """Enforce enrollment quotas (D_hat = min(D_i, R_i)) and return flat summaries."""
    flat_means = []
    flat_masses = []
    for (means, counts), quota in zip(records, quotas):
        declared = float(counts.sum())
        d_hat = min(declared, quota)
        scale = d_hat / declared if declared > 0 else 0.0
        flat_means.append(means)
        flat_masses.append(counts * scale)
    return np.vstack(flat_means), np.concatenate(flat_masses)


def aggregate_anchored_wkm(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Shift-equivariant anchored weighted k-means aggregation."""
    grid = np.rint(points * SCALE).astype(np.int64)
    anchor_idx = min(range(len(grid)), key=lambda i: tuple(grid[i]))
    anchor = grid[anchor_idx].astype(float) / SCALE
    rel = (grid - grid[anchor_idx]).astype(float) / SCALE
    km = KMeans(n_clusters=K, n_init=5, random_state=SEED).fit(rel, sample_weight=weights)
    return km.cluster_centers_ + anchor


def run() -> dict:
    paillier = Paillier()
    records, quotas, x = local_summaries()
    dim = x.shape[1]

    # Clean quota-capped records vs 10x mass inflation (same fixed contents).
    clean_means, clean_masses = cap_by_quotas(records, quotas)
    inflated_records = [(m, c * 10.0) for m, c in records]
    _, inflated_masses = cap_by_quotas(inflated_records, quotas)
    quota_inflation_invariant = bool(np.allclose(clean_masses, inflated_masses, atol=1e-12, rtol=0.0))

    # Plaintext q6 reference on a shuffled record order (anonymous arbiter view).
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(clean_means))
    q6_means_perm = np.rint(clean_means[order] * SCALE) / SCALE
    q6_masses_perm = clean_masses[order]
    q6_centers = aggregate_anchored_wkm(q6_means_perm, q6_masses_perm)

    # Encrypted TriSOFIC wire flow: client encrypts per-summary means (T=1);
    # verifier draws uniform 6-decimal shift b, performs homomorphic ciphertext
    # blinding (c_r * Enc(b) mod N^2, T=2) + rerandomization, and shuffles order.
    client_cts = [paillier.encrypt(encode_vector(row)) for row in clean_means]
    b = np.rint(rng.uniform(-1.0, 1.0, size=dim) * SCALE) / SCALE
    enc_b = paillier.encrypt(encode_vector(b))
    blinded_cts = [
        paillier.rerandomize((client_cts[idx] * enc_b) % N2)
        for idx in order
    ]

    # Arbiter decrypts shuffled records with tightened hardened bound [-17, 17].
    arb_decoded = np.stack([
        decode_vector(paillier.decrypt(ct), dim, bound=DECODE_BOUND, additions=2)
        for ct in blinded_cts
    ])
    arb_centers = aggregate_anchored_wkm(arb_decoded, q6_masses_perm)

    # Verifier publishes arbiter's signed result and compact shift b; client unblinds.
    client_centers = arb_centers - b
    q6_center_max_abs_error = float(np.max(np.abs(client_centers - q6_centers)))

    pred_enc = np.argmin(((x[:200, None, :] - client_centers[None, :, :]) ** 2).sum(axis=2), axis=1)
    pred_q6 = np.argmin(((x[:200, None, :] - q6_centers[None, :, :]) ** 2).sum(axis=2), axis=1)
    prediction_parity = bool(np.array_equal(pred_enc, pred_q6))

    # Ed25519 frames: arbiter key offer, verifier permit, arbiter result & MITM/tamper rejection.
    arbiter_key = Ed25519PrivateKey.generate()
    verifier_key = Ed25519PrivateKey.generate()
    key_offer = signed(arbiter_key, "r1", "arbiter_key_offer", {"n_bits": N.bit_length(), "key_id": "demo"})
    permit = signed(verifier_key, "r1", "permit", {"n_records": len(order), "digest": "demo"})
    result = signed(arbiter_key, "r1", "arbiter_result", {"centers": arb_centers.tolist()})
    key_ok = verify(arbiter_key.public_key(), key_offer)
    permit_ok = verify(verifier_key.public_key(), permit)
    result_ok = verify(arbiter_key.public_key(), result)

    wrong_key = Ed25519PrivateKey.generate().public_key()
    substituted_key_rejected = not verify(wrong_key, key_offer)
    tampered = {"body": {"round": "r1", "kind": "arbiter_result", "payload": {"centers": [[9.0] * dim]}}, "sig": result["sig"]}
    tampered_result_rejected = not verify(arbiter_key.public_key(), tampered)

    # Test 3: Out-of-range value 25.0 + ciphertext blinding must abort under hardened
    # [-17, 17] while legacy [-32, 32] accepts it.
    v_25 = np.zeros(dim, dtype=float)
    v_25[0] = 25.0
    raw_25 = paillier.decrypt((paillier.encrypt(encode_vector(v_25)) * enc_b) % N2)
    range_25_hardened_aborted = False
    try:
        decode_vector(raw_25, dim, bound=DECODE_BOUND, additions=2)
    except ValueError:
        range_25_hardened_aborted = True
    legacy_32_accepted = bool(abs(float(decode_vector(raw_25, dim, bound=32, additions=2)[0]) - (25.0 + float(b[0]))) < 1e-12)

    # Test 4: Real ciphertext-domain interior-slot wrap negative result vs last-slot abort.
    b_wrap = np.zeros(dim, dtype=float)
    b_wrap[0] = 0.5
    b_wrap[1] = 0.25
    enc_b_wrap = paillier.encrypt(encode_vector(b_wrap))

    # Interior slot 0 holds (2^27 - 1), slots 1..dim-1 encode 1.0. Homomorphic addition
    # of Enc(b_wrap) wraps slot 0 modulo 2^27 inside [-17, 17] and carries +1e-6 into slot 1.
    packed_wrap = ((1 << SLOT_BITS) - 1) + sum(
        encode_slot(1.0) << (SLOT_BITS * s) for s in range(1, dim)
    )
    raw_wrap = paillier.decrypt((paillier.encrypt(packed_wrap) * enc_b_wrap) % N2)
    dec_wrap = decode_vector(raw_wrap, dim, bound=DECODE_BOUND, additions=2)
    interior_wrap_not_aborted = True
    adjacent_slot_carry_1e6 = bool(abs((dec_wrap[1] - (1.0 + b_wrap[1])) - 1e-6) <= 1e-9)

    # Last slot overflow (slot dim-1 holds 2^27 - 1) escapes bit 27*dim and is caught cleanly.
    packed_last = sum(encode_slot(1.0) << (SLOT_BITS * s) for s in range(dim - 1)) + (
        ((1 << SLOT_BITS) - 1) << (SLOT_BITS * (dim - 1))
    )
    raw_last = paillier.decrypt((paillier.encrypt(packed_last) * enc_b_wrap) % N2)
    last_slot_overflow_aborted = False
    try:
        decode_vector(raw_last, dim, bound=DECODE_BOUND, additions=2)
    except ValueError:
        last_slot_overflow_aborted = True

    report = {
        "schema": "trisofic.artifact.minimal-repro.v1",
        "dataset": "sklearn.digits (public)",
        "clients": N_CLIENTS,
        "summary_records": len(order),
        "paillier_modulus_bits": N.bit_length(),
        "packed_slots_per_record": dim,
        "quota_tenfold_inflation_invariant": quota_inflation_invariant,
        "q6_center_max_abs_error": q6_center_max_abs_error,
        "ed25519_key_offer_verified": key_ok,
        "ed25519_permit_verified": permit_ok,
        "ed25519_result_verified": result_ok,
        "test1_substituted_key_rejected": substituted_key_rejected,
        "test2_tampered_result_rejected": tampered_result_rejected,
        "test3_range_25_hardened_aborted": range_25_hardened_aborted,
        "test3_legacy_32_accepted": legacy_32_accepted,
        "test4_interior_wrap_NOT_aborted": interior_wrap_not_aborted,
        "test4_adjacent_slot_carry_1e6": adjacent_slot_carry_1e6,
        "test4_last_slot_overflow_aborted": last_slot_overflow_aborted,
        "fit_prediction_parity": prediction_parity,
    }
    checks = [
        quota_inflation_invariant,
        key_ok,
        permit_ok,
        result_ok,
        substituted_key_rejected,
        tampered_result_rejected,
        range_25_hardened_aborted,
        legacy_32_accepted,
        interior_wrap_not_aborted,
        adjacent_slot_carry_1e6,
        last_slot_overflow_aborted,
        prediction_parity,
        q6_center_max_abs_error <= 1e-12,
    ]
    if not all(checks):
        raise AssertionError(json.dumps(report, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    run()
