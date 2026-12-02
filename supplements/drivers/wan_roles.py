"""Reuse the Reuters protocol roles over bounded, framed TCP links."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TRISOFIC_WORKSPACE", HERE.parents[1])).resolve()
IPC_SOURCE = Path(os.environ.get("TRISOFIC_WAN_IPC_SOURCE", HERE / "concurrent_timing.py")).resolve()
_spec = importlib.util.spec_from_file_location("trisofic_reference_ipc", IPC_SOURCE)
ipc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ipc)
ipc.ROOT = ROOT
sys.path.insert(0, str(ROOT))
MAX_PACKET = ipc.MAX_BYTES + 4
TIMEOUT = 240.0
ARBITER_STREAM = "arbiter"


class SocketLink:
    """Implement the message boundaries used by the original pipe transport."""

    def __init__(self, stream):
        self.stream = stream
        self.stream.settimeout(TIMEOUT)
        self.stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def fileno(self):
        return self.stream.fileno()

    def _read(self, size):
        buffer = bytearray(size)
        view = memoryview(buffer)
        while view:
            count = self.stream.recv_into(view)
            if not count:
                raise EOFError("Transport closed before the framed message was complete")
            view = view[count:]
        return buffer

    def recv_bytes(self, maxlength=MAX_PACKET):
        size = struct.unpack(">I", self._read(4))[0]
        ipc.require(size <= min(maxlength, MAX_PACKET), "Invalid TCP frame length")
        return bytes(self._read(size))

    def send_bytes(self, payload):
        ipc.require(len(payload) <= MAX_PACKET, "TCP frame exceeds configured size")
        self.stream.sendall(struct.pack(">I", len(payload)))
        self.stream.sendall(payload)

    def close(self):
        self.stream.close()


def connect(port, label, token):
    link = SocketLink(socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT))
    link.send_bytes(f"{token}:{label}".encode("ascii"))
    return link


def listen():
    stream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    stream.bind(("127.0.0.1", 0))
    stream.listen(64)
    stream.settimeout(TIMEOUT)
    return stream


def accepted_links(listener, roster, token):
    expected = {ARBITER_STREAM, *roster}
    links = {}
    try:
        while links.keys() != expected:
            stream, _ = listener.accept()
            peer = SocketLink(stream)
            try:
                capability, label = peer.recv_bytes(128).decode("ascii").split(":", 1)
                ipc.require(capability == token and label in expected and label not in links,
                            "Unexpected or duplicate role stream")
            except BaseException:
                peer.close()
                raise
            links[label] = peer
    except BaseException:
        for peer in links.values():
            peer.close()
        raise
    return [links[name] for name in roster], links[ARBITER_STREAM]


def configure_cpu(limit):
    import psutil

    process = psutil.Process()
    available = process.cpu_affinity()
    ipc.require(type(limit) is int and 0 < limit <= len(available), "Invalid CPU limit")
    ipc.CPU_MASK = available[:limit]
    return ipc.CPU_MASK


def client_worker(port, token, job, rid, mode, cid, local, key, roster, verifier_key, cpu_limit):
    configure_cpu(cpu_limit)
    ipc.client_process(connect(port, cid, token), job, rid, mode, cid, local, key, roster, verifier_key)


def verifier_round(links, arbiter, job, rid, mode, own_key, arbiter_key, roster, counts, quotas, order):
    import select

    from experiments import secure_cosa_evidence_transport as wire

    m = ipc.messages()
    own_key, arbiter_key = m.load_private_key(own_key), m.load_public_key(arbiter_key)
    for link in [arbiter, *links]:
        ipc.require(link.recv_bytes(1) == b"R", "A network role did not become ready")
    started = time.perf_counter_ns()
    verifier = wire._VerifierRole(job, rid, own_key, arbiter_key, roster, counts, quotas, order)
    arbiter.send_bytes(b"G")
    offer = ipc.receive(arbiter)
    if mode == "signed_paillier":
        configuration = verifier.configure(offer)
    else:
        ipc.require(ipc.open_frame(arbiter_key, offer, rid, "key_offer", ipc.ARBITER, ipc.VERIFIER)
                    == dict(baseline=mode, job_id=ipc.digest(job)), "Wrong cleartext key offer")
        configuration = ipc.sign(own_key, rid, "config", ipc.VERIFIER, ipc.CLIENT,
                                 dict(job=job, roster=roster, baseline=mode, deadline=verifier.deadline))
        verifier.config_id = m.frame_digest(configuration)

    config_bytes = sum(ipc.send(link, configuration) for link in links)
    outstanding = {link: i for i, link in enumerate(links)}
    submission_bytes = receipt_bytes = 0
    while outstanding:
        ready, _, _ = select.select(list(outstanding), [], [], TIMEOUT)
        ipc.require(bool(ready), "Timed out awaiting all client submissions")
        for link in ready:
            index, raw = outstanding.pop(link), ipc.receive(link)
            submission_bytes += len(raw) + 4
            receipt = verifier.accept(index, raw) if mode == "signed_paillier" else ipc.clear_admit(verifier, index, raw)
            receipt_bytes += ipc.send(link, receipt)

    batch, permit = verifier.prepare() if mode == "signed_paillier" else ipc.clear_prepare(verifier)
    permit_bytes, batch_bytes = ipc.send(arbiter, permit), ipc.send(arbiter, batch)
    result = ipc.receive(arbiter)
    publication = verifier.publish(result)
    expected_hash = bytes.fromhex(m.frame_digest(publication))
    fanout_begin = time.perf_counter_ns()
    publication_bytes = sum(ipc.send(link, publication) for link in links)
    fanout_sent = time.perf_counter_ns()
    acknowledgments = []
    waiting = set(links)
    while waiting:
        ready, _, _ = select.select(list(waiting), [], [], TIMEOUT)
        ipc.require(bool(ready), "Timed out awaiting signed-publication verification acknowledgments")
        for link in ready:
            waiting.remove(link)
            acknowledgment = link.recv_bytes(64)
            ipc.require(len(acknowledgment) == 64 and acknowledgment[32:] == expected_hash,
                        "A client acknowledged another publication")
            acknowledgments.append(struct.unpack(">QQQQ", acknowledgment[:32]))
    done = time.perf_counter_ns()
    ipc.require(len(set(row[0] for row in acknowledgments)) == len(roster), "Expected one PID per client")
    ipc.require(publication_bytes == sum(row[3] for row in acknowledgments), "Publication received-byte mismatch")
    ipc.require(all(row[1] <= row[2] for row in acknowledgments), "A client reported reversed local event ordering")
    models = ipc.open_frame(m.load_public_key(m.public_key_bytes(own_key)), publication, rid,
                            "publication", ipc.VERIFIER, ipc.CLIENT)["models"]
    return dict(
        pid=os.getpid(), client_pids=[x[0] for x in acknowledgments], models=models,
        publication_copies=len(acknowledgments), publication_payload_bytes=len(publication),
        result_bytes=len(result) + 4,
        timing=dict(round_to_last_receipt_ack_sec=(done - started) / 1e9,
                    publication_send_sec=(fanout_sent - fanout_begin) / 1e9,
                    publication_last_ack_sec=(done - fanout_begin) / 1e9,
                    client_verify_max_sec=max((row[2] - row[1]) / 1e9 for row in acknowledgments)),
        outbound=dict(config=config_bytes, submission=submission_bytes, receipt=receipt_bytes,
                      permit=permit_bytes, batch=batch_bytes, publication=publication_bytes),
    )


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":")), flush=True)


class ArbiterReport:
    def send(self, data):
        emit("result", data=data)

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("verifier", "arbiter"))
    args = parser.parse_args()
    configuration = json.loads(sys.stdin.readline())
    from experiments import secure_cosa_evidence_transport as wire
    from threadpoolctl import threadpool_limits

    wire._resolve(configuration["job"]["builder"])
    wire._resolve(configuration["job"]["mass_builder"])
    mask = configure_cpu(configuration["cpu_limit"])
    ipc.pin()
    shared = (configuration["job"], configuration["rid"], configuration["mode"],
              bytes.fromhex(configuration["own_key"]), bytes.fromhex(configuration["counterpart_key"]))
    with threadpool_limits(1):
        if args.role == "arbiter":
            link = connect(configuration["port"], ARBITER_STREAM, configuration["token"])
            ipc.arbiter_process(link, ArbiterReport(), *shared)
            return
        with listen() as listener:
            emit("listening", port=listener.getsockname()[1], affinity=mask)
            clients, arbiter = accepted_links(listener, configuration["roster"], configuration["token"])
            try:
                report = verifier_round(clients, arbiter, *shared, configuration["roster"],
                                        configuration["counts"], configuration["quotas"], configuration["order"])
                emit("result", data=report)
            finally:
                for link in [arbiter, *clients]:
                    link.close()


if __name__ == "__main__":
    main()
