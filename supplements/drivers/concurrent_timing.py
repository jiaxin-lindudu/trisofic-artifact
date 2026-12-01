"""Matched same-host IPC benchmark on frozen Reuters summaries with one PID per client."""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import platform
import secrets
from statistics import median
import struct
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

CPU_MASK = list(range(6))
CLIENT = "client"
VERIFIER = "independent_verifier"
ARBITER = "decryption_arbiter"
MAX_BYTES = 128 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


@functools.lru_cache(maxsize=1)
def messages():
    # Load the existing leaf module without importing the numerical solver in every client.
    source = ROOT / "trisofic/secure_cosa/verified_messages.py"
    spec = importlib.util.spec_from_file_location("benchmark_verified_messages", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(value):
    return messages().frame_digest(messages().canonical_bytes(value))


def sign(key, rid, kind, sender, recipient, payload):
    return messages().sign_frame(key, payload, round_id=rid, message_type=f"evidence_{kind}",
                                 sender=sender, recipient=recipient, max_bytes=MAX_BYTES)


def open_frame(key, raw, rid, kind, sender, recipient):
    return messages().verify_frame(key, raw, expected_round_id=rid, expected_message_type=f"evidence_{kind}",
                                   expected_sender=sender, expected_recipient=recipient,
                                   max_bytes=MAX_BYTES)["payload"]


def send(pipe, raw):
    require(len(raw) <= MAX_BYTES, "Application frame too large")
    frame = struct.pack(">I", len(raw)) + raw
    pipe.send_bytes(frame)
    return len(frame)


def receive(pipe):
    frame = pipe.recv_bytes(MAX_BYTES + 4)
    require(len(frame) >= 4 and struct.unpack(">I", frame[:4])[0] == len(frame) - 4, "Application length mismatch")
    return frame[4:]


def pin():
    import psutil

    process = psutil.Process()
    process.cpu_affinity(CPU_MASK)
    require(process.cpu_affinity() == CPU_MASK, "Unexpected child affinity")


def client_process(pipe, job, rid, mode, cid, local, own_key, roster, verifier_key):
    pin()
    from trisofic.crypto.fate_paillier import PaillierPublicKey
    from trisofic.crypto.packing import build_encryptor

    m = messages()
    own_key, verifier_key = m.load_private_key(own_key), m.load_public_key(verifier_key)
    pipe.send_bytes(b"R")
    config = receive(pipe)
    conf = open_frame(verifier_key, config, rid, "config", VERIFIER, CLIENT)
    require(conf["job"] == job and conf["roster"] == roster, "Unexpected signed room configuration")
    config_id = m.frame_digest(config)
    cfg = job["encoding"]
    if mode == "signed_paillier":
        public = PaillierPublicKey(int(conf["modulus"], 16))
        require(public.n.bit_length() == cfg["key_bits"] and digest(conf["modulus"]) == conf["key_id"],
                "Unexpected Paillier public key")
        encoder = build_encryptor(cfg["packing"], public, precision=cfg["precision"], secure_bits=cfg["secure_bits"],
                                  max_abs_value=cfg["max_abs_value"], expected_additions=2, verbose=False)
        width = (public.nsquare.bit_length() + 3) // 4

        def encode(values):
            return [format(int(x.ciphertext(False)), f"0{width}x") for x in encoder.encrypt_vector(values)[0]]
    else:
        require(conf["baseline"] == mode, "Unexpected q6 transport profile")
        scale = 10 ** cfg["precision"]

        def encode(values):
            return [round(float(x) * scale) for x in values]

    records = []
    for point, weight, diagonal in local["rows"]:
        row = dict(mean=encode(point), weight=weight)
        if diagonal is not None:
            row["variance"] = encode(diagonal)
        records.append(row)
    body = dict(config_id=config_id, records=records)
    if local["sample_mass"] is not None:
        body["sample_mass"] = local["sample_mass"]
    raw = sign(own_key, rid, "submission", cid, VERIFIER, body)
    send(pipe, raw)
    receipt = receive(pipe)
    require(open_frame(verifier_key, receipt, rid, "receipt", VERIFIER, cid) ==
            dict(config_id=config_id, submission_id=m.frame_digest(raw)), "Receipt does not bind the submission")
    publication = receive(pipe)
    received_ns = time.perf_counter_ns()
    published = open_frame(verifier_key, publication, rid, "publication", VERIFIER, CLIENT)
    require(published["config_id"] == config_id and set(published["manifest"]) == set(roster)
            and published["manifest"].get(cid) == m.frame_digest(receipt)
            and published["manifest_id"] == digest(published["manifest"])
            and published["model_id"] == digest(published["models"]), "Client publication binding failed")
    accepted_ns = time.perf_counter_ns()
    ack = struct.pack(">QQQQ", os.getpid(), received_ns, accepted_ns, len(publication) + 4)
    pipe.send_bytes(ack + bytes.fromhex(m.frame_digest(publication)))
    pipe.close()


def clear_admit(verifier, index, raw):
    cid = list(verifier.roster)[index]
    pubkey = messages().load_public_key(bytes.fromhex(verifier.roster[cid]))
    body = open_frame(pubkey, raw, verifier.round_id, "submission", cid, VERIFIER)
    job = verifier.job
    d, scale = job["aggregation"]["dimension"], 10 ** job["encoding"]["precision"]
    limit = round(job["encoding"]["max_abs_value"] * scale)
    expects_variance = job["aggregation"]["method"] == "wgmm"
    require(cid not in verifier.accepted and body["config_id"] == verifier.config_id
            and len(body["records"]) == verifier.counts[index], "Wrong cleartext admission binding")
    rows = []
    for row in body["records"]:
        mean, weight, variance = row["mean"], row["weight"], row.get("variance")
        require(len(mean) == d and all(type(x) is int and -limit <= x <= limit for x in mean)
                and (variance is not None) == expects_variance, "Wrong cleartext summary encoding")
        if variance is not None:
            require(len(variance) == d and all(type(x) is int and 0 <= x <= limit for x in variance),
                    "Wrong cleartext variance encoding")
        rows.append((mean, weight, variance))
    bound = messages().frame_digest(raw)
    receipt = sign(verifier.key, verifier.round_id, "receipt", VERIFIER, cid,
                   dict(config_id=verifier.config_id, submission_id=bound))
    verifier.accepted[cid] = (bound, rows, body.get("sample_mass"))
    verifier.receipts[cid] = receipt
    return receipt


def clear_prepare(verifier):
    import numpy as np
    from experiments import secure_cosa_evidence_transport as wire

    job = verifier.job
    scale = 10 ** job["encoding"]["precision"]
    bound = min(job["encoding"]["blinding_bound"], job["encoding"]["max_abs_value"] / 4)
    rng = secrets.SystemRandom()
    translation = [rng.randint(-int(bound * scale), int(bound * scale)) for _ in range(job["aggregation"]["dimension"])]
    all_rows = [row for cid in verifier.roster for row in verifier.accepted[cid][1]]
    sample = [verifier.accepted[cid][2] for cid in verifier.roster] if job["aggregation"]["method"] == "wgmm" else None
    masses, verifier.cap = wire._preprocess([r[1] for r in all_rows], verifier.counts, job, verifier.quotas, sample)
    verifier.shift = np.asarray(translation) / scale
    records = []
    for i in verifier.order:
        mean, _, variance = all_rows[i]
        row = dict(mean=[x + t for x, t in zip(mean, translation)], weight=float(masses[i]))
        if variance is not None:
            row["variance"] = variance
        records.append(row)
    batch = messages().canonical_bytes(dict(records=records))
    verifier.batch_id = messages().frame_digest(batch)
    verifier.manifest = {cid: messages().frame_digest(frame) for cid, frame in verifier.receipts.items()}
    permit = sign(verifier.key, verifier.round_id, "permit", VERIFIER, ARBITER,
                  dict(config_id=verifier.config_id, manifest_id=digest(verifier.manifest), batch_id=verifier.batch_id,
                       job_id=digest(job), verify_by=verifier.deadline))
    verifier.state = "authorized"
    return batch, permit


def arbiter_process(link, control, job, rid, mode, own_key, verifier_key):
    pin()
    import numpy as np
    from experiments import secure_cosa_evidence_transport as wire

    m = messages()
    own_key, verifier_key = m.load_private_key(own_key), m.load_public_key(verifier_key)
    link.send_bytes(b"R")
    require(link.recv_bytes(1) == b"G", "Arbiter did not receive the start signal")
    if mode == "signed_paillier":
        arbiter = wire._ArbiterRole(job, rid, own_key, verifier_key)
        offer = arbiter.offer
    else:
        offer = sign(own_key, rid, "key_offer", ARBITER, VERIFIER, dict(baseline=mode, job_id=digest(job)))
    offer_bytes = send(link, offer)
    permit, batch = receive(link), receive(link)
    if mode == "signed_paillier":
        result, audit = arbiter.compute(batch, permit)
        input_digest = audit["decoded_input_digest"]
        trace = audit["lloyd_trace"]
        require(all(audit["checks"].values()), "Frozen arbiter checks failed")
    else:
        authorization = open_frame(verifier_key, permit, rid, "permit", VERIFIER, ARBITER)
        require(authorization["job_id"] == digest(job) and authorization["batch_id"] == m.frame_digest(batch)
                and time.time() <= authorization["verify_by"], "Wrong cleartext permit")
        rows = m.parse_canonical(batch, max_bytes=MAX_BYTES)["records"]
        scale = 10 ** job["encoding"]["precision"]
        means = np.asarray([r["mean"] for r in rows], dtype=float) / scale
        weights = np.asarray([r["weight"] for r in rows])
        covariances = None
        if job["aggregation"]["method"] == "wgmm":
            diagonals = np.asarray([r["variance"] for r in rows], dtype=float) / scale
            d = means.shape[1]
            covariances = np.zeros((len(rows), d, d))
            idx = np.arange(d)
            covariances[:, idx, idx] = diagonals
        input_digest = wire._relative_input_hash(means, weights, covariances, job["encoding"]["precision"])
        model, _, trace = wire._aggregate(means, weights, covariances, job)
        result = sign(own_key, rid, "result", ARBITER, VERIFIER,
                      dict(config_id=authorization["config_id"], batch_id=authorization["batch_id"],
                           job_id=digest(job), models=wire._models_value(model, job)))
    result_bytes = send(link, result)
    control.send(dict(pid=os.getpid(), input_digest=input_digest, trace_sha256=digest(trace),
                      outbound=dict(key_offer=offer_bytes, arbiter_result=result_bytes)))
    control.close()
    link.close()


def verifier_process(links, arbiter, control, job, rid, mode, own_key, arbiter_key, roster, counts, quotas, order):
    pin()
    from experiments import secure_cosa_evidence_transport as wire

    m = messages()
    own_key, arbiter_key = m.load_private_key(own_key), m.load_public_key(arbiter_key)
    for link in [arbiter, *links]:
        require(link.recv_bytes(1) == b"R", "A benchmark role did not become ready")
    control.send_bytes(b"R")
    require(control.recv_bytes(1) == b"G", "Verifier did not receive start signal")
    started = time.perf_counter_ns()
    verifier = wire._VerifierRole(job, rid, own_key, arbiter_key, roster, counts, quotas, order)
    arbiter.send_bytes(b"G")
    offer = receive(arbiter)
    if mode == "signed_paillier":
        cfg_frame = verifier.configure(offer)
    else:
        require(open_frame(arbiter_key, offer, rid, "key_offer", ARBITER, VERIFIER) ==
                dict(baseline=mode, job_id=digest(job)), "Wrong cleartext key offer")
        cfg_frame = sign(own_key, rid, "config", VERIFIER, CLIENT,
                         dict(job=job, roster=roster, baseline=mode, deadline=verifier.deadline))
        verifier.config_id = m.frame_digest(cfg_frame)
    conf_bytes = sum(send(link, cfg_frame) for link in links)
    outstanding = {link: i for i, link in enumerate(links)}
    submission_bytes = receipt_bytes = 0
    while outstanding:
        for link in wait(list(outstanding)):
            i, raw = outstanding.pop(link), receive(link)
            submission_bytes += len(raw) + 4
            receipt_bytes += send(link, verifier.accept(i, raw) if mode == "signed_paillier" else clear_admit(verifier, i, raw))
    batch, permit = verifier.prepare() if mode == "signed_paillier" else clear_prepare(verifier)
    permit_bytes, batch_bytes = send(arbiter, permit), send(arbiter, batch)
    publication = verifier.publish(receive(arbiter))
    publication_hash = bytes.fromhex(m.frame_digest(publication))
    fanout_begin = time.perf_counter_ns()
    publication_bytes = sum(send(link, publication) for link in links)
    fanout_sent = time.perf_counter_ns()
    client_reports = []
    for link in links:
        ack = link.recv_bytes(64)
        require(len(ack) == 64 and ack[32:] == publication_hash, "Client accepted another publication")
        client_reports.append(struct.unpack(">QQQQ", ack[:32]))
    done = time.perf_counter_ns()
    require(publication_bytes == sum(row[3] for row in client_reports), "Client publication byte counts differ")
    require(len(set(row[0] for row in client_reports)) == len(roster), "Clients did not use independent processes")
    require(all(fanout_begin <= row[1] <= row[2] <= done for row in client_reports), "Client clock ordering differs")
    model = open_frame(m.load_public_key(m.public_key_bytes(own_key)), publication, rid, "publication", VERIFIER, CLIENT)["models"]
    control.send(dict(pid=os.getpid(), client_pids=[row[0] for row in client_reports], models=model,
                      publication_copies=len(client_reports), publication_payload_bytes=len(publication),
                      timing=dict(round_to_last_receipt_ack_sec=(done-started)/1e9,
                                  publication_send_sec=(fanout_sent-fanout_begin)/1e9,
                                  publication_last_receive_sec=(max(r[1] for r in client_reports)-fanout_begin)/1e9,
                                  publication_last_accept_sec=(max(r[2] for r in client_reports)-fanout_begin)/1e9),
                      outbound=dict(config=conf_bytes, submission=submission_bytes, receipt=receipt_bytes,
                                    batch=batch_bytes, permit=permit_bytes, publication=publication_bytes)))
    control.close()
    for link in [arbiter, *links]:
        link.close()


def run_mode(job, mode, clients, counts, quotas, order):
    import psutil

    m, ctx = messages(), mp.get_context("spawn")
    _key = m.generate_signing_key
    vk, ak = _key(), _key()
    client_keys = {f"client-{i:08d}": _key() for i in range(len(clients))}
    roster = {cid: m.public_key_bytes(key).hex() for cid, key in client_keys.items()}
    public_v, public_a = m.public_key_bytes(vk), m.public_key_bytes(ak)
    v_control, c_v = ctx.Pipe()
    a_control, c_a = ctx.Pipe()
    av, va = ctx.Pipe()
    endpoints = [ctx.Pipe() for _ in clients]
    rid = "ipc-evidence-" + secrets.token_hex(16)
    processes = [ctx.Process(target=verifier_process,
                             args=([left for left, _ in endpoints], va, c_v, job, rid, mode,
                                   m.private_key_bytes(vk), public_a, roster, counts, quotas, order)),
                 ctx.Process(target=arbiter_process,
                             args=(av, c_a, job, rid, mode, m.private_key_bytes(ak), public_v))]
    processes.extend(ctx.Process(target=client_process,
                                 args=(right, job, rid, mode, cid, local, m.private_key_bytes(key), roster, public_v))
                     for (_, right), (cid, key), local in zip(endpoints, client_keys.items(), clients))
    begun = time.perf_counter()
    available = psutil.virtual_memory().available
    root_process = psutil.Process()
    peak_rss = 0
    def collect(pipe, limit):
        nonlocal peak_rss
        end = time.monotonic() + limit
        while not pipe.poll(min(0.5, max(0, end-time.monotonic()))):
            running = root_process.children()
            try:
                peak_rss = max(peak_rss, sum(p.memory_info().rss for p in running))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            failed = [(p.pid, p.exitcode) for p in processes if p.exitcode not in (None, 0)]
            require(not failed, f"A role failed: {failed}")
            require(time.monotonic() < end, "Benchmark role timed out")

    try:
        for process in processes:
            process.start()
        for pipe in [av, va, c_v, c_a, *(p for pair in endpoints for p in pair)]:
            pipe.close()
        collect(v_control, 150)
        require(v_control.recv_bytes(1) == b"R", "Wrong readiness marker")
        setup = time.perf_counter()-begun
        v_control.send_bytes(b"G")
        collect(v_control, 160)
        verifier = v_control.recv()
        collect(a_control, 40)
        arbiter = a_control.recv()
        for child in processes:
            child.join(timeout=15)
            require(child.exitcode == 0, f"Child PID {child.pid} did not exit cleanly")
        linked = dict(**verifier.pop("outbound"), **arbiter.pop("outbound"))
        return dict(verifier=verifier, arbiter=arbiter, application_bytes_by_link=linked,
                    total_application_bytes=sum(linked.values()), setup_sec=setup, round_id=rid,
                    available_bytes_at_spawn=available, sampled_peak_child_rss_bytes=peak_rss)
    finally:
        v_control.close()
        a_control.close()
        for child in processes:
            if child.pid is not None and child.is_alive():
                child.terminate()
                child.join(timeout=10)


def execute(case, builder, plan_sha):
    import numpy as np
    from scipy.spatial.distance import cdist
    from experiments import paper_overnight_frozen_signed as archive
    from experiments import secure_cosa_evidence_transport as wire
    from experiments import secure_cosa_evidence_methods as methods
    from experiments import secure_cosa_paper_inputs as inputs
    from experiments import secure_cosa_paper_main as numeric
    from experiments import secure_cosa_paper_protocol as frozen
    from experiments.secure_cosa_local_runtime import file_sha256

    paths = {k: Path(p) for k, p in case["files"].items()}
    require(all(file_sha256(p) == case["sha256"][k] for k, p in paths.items()), "Frozen archive path content changed")
    saved = archive.read(paths["unit"])
    require(saved["plan_v2_sha256"] == case["sha256"]["numeric_plan"], "Frozen plan digest differs")
    archived_job = saved["job"]
    unit = inputs.load_unit(archived_job)
    _, fit, test, _, _, _, holdout, partition = unit
    require((holdout, partition) == (saved["holdout_sha256"], saved["partition_sha256"]), "Split binding differs")
    payload, declarations, quotas, order = archive.restore(case, saved, unit, paths)
    method = case["method"]
    means, weights, covariances, counts = methods.flatten_records(payload, declarations, method)
    counts, quotas = list(map(int, counts)), list(map(float, quotas))
    order = list(map(int, order))
    cfg = archived_job["secure_config"]
    job = dict(protocol_contract=wire.VERSION, aggregation=dict(method=method, k=int(archived_job["k"]),
               dimension=int(means.shape[1]), seed=int(archived_job["init_seed"]), n_init=int(archived_job["n_init"])),
               encoding=dict(packing="batch", key_bits=2048, precision=cfg["precision"], secure_bits=cfg["secure_bits"],
                             max_abs_value=cfg["max_abs_value"], blinding_bound=cfg.get("blinding_std", 1.)),
               builder=builder, mass_builder=wire._bind_spec(None,"preprocess_masses"), weight_policy="enrollment",
               registered_roster_commitment=digest(dict(client_counts=counts, registered_quotas=quotas)), timeout_sec=150., fault=None)
    require(len(counts) == 50, "Reuters 50-client design changed")
    diagonal = np.diagonal(covariances, axis1=1, axis2=2).tolist() if covariances is not None else [None] * len(weights)
    table = list(zip(means.tolist(), weights.tolist(), diagonal))
    clients = [dict(rows=table[start:stop], sample_mass=float(declarations[i]) if method=="wgmm" else None)
               for i,(start,stop) in enumerate(zip([0,*np.cumsum(counts)[:-1]],np.cumsum(counts)))]
    # Verify against the frozen numerical record before timing either arm.
    expected = saved["conditions"]["clean-f0"]
    arrays, _ = numeric.packed(payload, declarations, method, quotas, order, cfg["precision"], "enrollment")
    input_digest = wire._relative_input_hash(*arrays, cfg["precision"])
    require(input_digest == expected["transport_input_digest"], "Numeric q6 input digest differs")
    plain_models, _, trace = wire._aggregate(*arrays, job)
    name = frozen.MODEL_TAGS[method]
    q6_model = plain_models[name]
    require(numeric.model_hash(q6_model) == expected["arms"]["retained"]["model_sha256"], "Archived q6 model differs")
    models = {}
    for mode in case["arm_order"]:
        report = run_mode(job, mode, clients, counts, quotas, order)
        actual = report["arbiter"]
        require(actual["input_digest"] == input_digest, f"{mode} decrypted/clear input differs")
        require(actual["trace_sha256"] == digest(trace), f"{mode} per-update trace differs")
        result = wire._load_models(report["verifier"].pop("models"), job)[name]
        delta = dict(center=float(np.max(np.abs(result.cluster_centers_-q6_model.cluster_centers_))))
        if method == "wgmm":
            delta.update(covariance=float(np.max(np.abs(result.gmm_covariances_-q6_model.gmm_covariances_))),
                         mixture_weight=float(np.max(np.abs(result.gmm_weights_-q6_model.gmm_weights_))))
        require(max(delta.values()) <= wire.TOLERANCE, f"{mode} model error exceeds frozen paired tolerance")
        for label,data in (("fit",fit),("test",test)):
            predictions = cdist(data,result.cluster_centers_).argmin(axis=1)
            reference = cdist(data,q6_model.cluster_centers_).argmin(axis=1)
            require(np.array_equal(predictions, reference)
                    and numeric._array_hash(reference)==expected["arms"]["retained"][f"{label}_prediction_sha256"],
                    f"{mode} {label} predictions differ from the frozen record")
        require(report["verifier"]["publication_copies"]==len(counts), "No direct publication to every client")
        models[mode] = dict(**report, max_abs_errors=delta, fit_predictions_equal=True, test_predictions_equal=True)
        elapsed = report["verifier"]["timing"]["round_to_last_receipt_ack_sec"]
        print(f'{case["case_id"]} {mode} {elapsed:.3f}s, 50 independent publication copies', flush=True)
    return dict(case=case, pair=models, plan_sha256=plan_sha, archive_input_digest=input_digest, archive_validation_passed=True)


def summarize(rows, planned):
    out = []
    signed, plain = "signed_paillier", "signed_clear_q6"
    for method in ("wkm", "wgmm"):
        subset = [r["pair"] for r in rows if r["case"]["method"] == method]
        if not subset:
            continue
        result = dict(method=method,n=len(subset))
        for arm in (signed,plain):
            first = subset[0][arm]["verifier"]["timing"]
            result[arm] = {metric: median(r[arm]["verifier"]["timing"][metric] for r in subset) for metric in first}
            result[arm]["publication_fanout_bytes"] = median(r[arm]["application_bytes_by_link"]["publication"] for r in subset)
            result[arm]["round_application_bytes"] = median(r[arm]["total_application_bytes"] for r in subset)
            result[arm]["setup_sec"] = median(r[arm]["setup_sec"] for r in subset)
        key = "round_to_last_receipt_ack_sec"
        values = [r[signed]["verifier"]["timing"][key]/r[plain]["verifier"]["timing"][key] for r in subset]
        result["paired_ratio_median"] = median(values)
        result["paired_ratios"] = values
        out.append(result)
    return dict(planned_pairs=planned, completed_pairs=len(rows), all_pass=len(rows)==planned,
                cells=out)


def main():
    from threadpoolctl import threadpool_limits
    from experiments import paper_overnight_frozen_signed as archive
    from experiments import secure_cosa_paper_inputs as inputs
    from experiments import secure_cosa_paper_protocol as frozen
    from experiments.secure_cosa_local_runtime import atomic_json, file_sha256, local_result_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibration","run"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"results/ifipsec2027_r1_reuters_ipc")
    args = parser.parse_args()
    output = local_result_path(args.output)
    pin()
    builder = frozen.builder_spec()
    def make(seed, method):
        item = archive.make_case(None,"reuters","0.05",seed,41,method,"clean-f0",{})
        order = ["signed_clear_q6", "signed_paillier"]
        item["arm_order"] = order if (seed + (method == "wgmm")) % 2 else order[::-1]
        return item
    plan = dict(dataset="Reuters", client_count=50, initialization=41, alpha=0.05,
                topology="single Windows host, 50 concurrent client processes and one process for each server role using real Windows IPC",
                comparison=("Role-faithful signed 2048-bit Paillier round versus authenticated cleartext q6 over the same pipes. "
                            "Cleartext transmits q6 integer summaries and applies equivalent quota, shift, permutation and aggregation. "
                            "Both clients accept the signed publication via its model and manifest digests and their own receipt, "
                            "with numerical model validation in the server roles."),
                time_scope=("Key generation through last per-client verified-publication acknowledgement; setup and process exit measured or checked outside timing. "
                            "Receipts are accepted before publication. Publication metrics use common-clock instants when each client reads the frame and verifies it."),
                communication=("Exact bytes handed to the named pipe, including an explicit application length prefix per message. "
                               "All 50 configuration and publication copies counted. Bootstrap, timing acknowledgements and OS framing excluded."),
                scope="System benchmark fixed five partitions with initialization 41, matching Table 2B. No WAN inference.",
                builder=builder, driver_sha256=file_sha256(__file__), affinity=CPU_MASK, blas_threads=1,
                platform=platform.platform(), python=sys.version, cases=[make(seed,method) for method in ("wkm","wgmm") for seed in inputs.SEEDS],
                calibration=make(inputs.SEEDS[0],"wgmm"))
    planfile = output/"plan.json"
    if planfile.exists():
        require(archive.read(planfile)==plan, "Existing precommitted plan differs")
    else:
        atomic_json(planfile,plan)
    plan_sha=file_sha256(planfile)
    if args.stage=="run":
        check=archive.read(output/"calibration"/(plan["calibration"]["case_id"]+".json"))
        require(check["archive_validation_passed"] and check["plan_sha256"]==plan_sha,"Calibration gate failed")
    cases=plan["cases"] if args.stage=="run" else [plan["calibration"]]
    rows=[]
    with threadpool_limits(1):
        for case in cases:
            dst=output/args.stage/(case["case_id"]+".json")
            if dst.exists():
                row=archive.read(dst)
                require(row["plan_sha256"]==plan_sha and row["archive_validation_passed"],"Existing pair differs")
            else:
                atomic_json(output/"progress.json",dict(stage=args.stage,completed=len(rows),expected=len(cases),active=case["case_id"]))
                row=execute(case,builder,plan_sha)
                atomic_json(dst,row)
            rows.append(row)
            atomic_json(output/(args.stage+"_summary.json"),summarize(rows,len(cases)))
    atomic_json(output/"progress.json",dict(stage=args.stage,completed=len(rows),expected=len(cases),active=None))


if __name__=="__main__":
    main()
