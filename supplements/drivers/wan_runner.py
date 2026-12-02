"""Run the frozen Reuters comparison with local clients and two SSH role hosts."""

from __future__ import annotations

import functools
import importlib
import json
import multiprocessing as mp
from pathlib import Path, PurePosixPath
import platform
import secrets
import shlex
import socket
import sys
import threading
import time
from zipfile import ZIP_DEFLATED, ZipFile

import wan_roles as roles


ROOT = roles.ROOT
ipc = roles.ipc
RUN_DIR = Path(__file__).resolve().parent
DRIVER_PREFIX = "supplements/drivers/"
ROLE_PATH = DRIVER_PREFIX + "wan_roles.py"
READ_TIMEOUT = roles.TIMEOUT + 45


def worker_bundle(path: Path) -> list[str]:
    """Export the imported project Python sources, without inputs or credentials."""
    for source in (
        "experiments.secure_cosa_paper_protocol",
        "experiments.secure_cosa_evidence_methods",
        "trisofic.crypto.fate_paillier",
        "trisofic.crypto.packing",
    ):
        importlib.import_module(source)
    files = {
        ROLE_PATH: RUN_DIR / "wan_roles.py",
        DRIVER_PREFIX + "wan_runner.py": Path(__file__).resolve(),
        DRIVER_PREFIX + "concurrent_timing.py": roles.IPC_SOURCE,
    }
    drivers = set(files.values())
    for module in tuple(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if not source:
            continue
        resolved = Path(source).resolve()
        if resolved.suffix == ".py" and resolved.is_relative_to(ROOT) and resolved not in drivers:
            files[resolved.relative_to(ROOT).as_posix()] = resolved
    with ZipFile(path, mode="x", compression=ZIP_DEFLATED) as archive:
        for name, source in sorted(files.items()):
            archive.write(source, arcname=name)
    return sorted(files)


class RemoteRole:
    def __init__(self, ssh, root, executable, role, configuration):
        source = (PurePosixPath(root) / ROLE_PATH).as_posix()
        ipc_source = (PurePosixPath(root) / DRIVER_PREFIX / "concurrent_timing.py").as_posix()
        command = shlex.join(["env", f"TRISOFIC_WORKSPACE={root}", f"TRISOFIC_WAN_IPC_SOURCE={ipc_source}",
                              executable, "-B", "-u", source, role])
        entry, self.output, self.errors = ssh.exec_command(command, timeout=READ_TIMEOUT)
        self.channel = self.output.channel
        entry.write(json.dumps(configuration, separators=(",", ":")) + "\n")
        entry.flush()
        self.channel.shutdown_write()

    def read(self, expected):
        raw = self.output.readline()
        if not raw:
            details = self.errors.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"Remote role exited before {expected}: {details}")
        record = json.loads(raw)
        ipc.require(record.get("kind") == expected, f"Remote role sent an unexpected {record.get('kind')}")
        return record

    def finish(self):
        status = self.channel.recv_exit_status()
        if status:
            details = self.errors.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"Remote role exited with status {status}: {details}")

    def close(self):
        self.channel.close()


def _stop_writing(stream):
    try:
        stream.shutdown(socket.SHUT_WR)
    except OSError:
        pass


class SSHLinks:
    """Carry matching role streams without exposing application ports."""

    def __init__(self, verifier, arbiter, verifier_port):
        self.verifier, self.arbiter = verifier, arbiter
        self.verifier_port = verifier_port
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.links = set()
        self.bridges = []
        self.stats = {"clients": [0, 0], "arbiter_relay": [0, 0]}
        self.failures = []
        self.listener = None
        self.arbiter_port = None
        self.acceptor = None

    def start(self):
        self.listener = roles.listen()
        self.listener.settimeout(0.25)
        self.arbiter_port = self.arbiter.request_port_forward("127.0.0.1", 0, handler=self._incoming_arbiter)
        self.acceptor = threading.Thread(target=self._local_clients, daemon=True)
        self.acceptor.start()
        return self.listener.getsockname()[1], self.arbiter_port

    def _incoming_arbiter(self, channel, source, destination):
        self._schedule(channel, source, "arbiter_relay")

    def _local_clients(self):
        while not self.stopping.is_set():
            try:
                stream, source = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if not self.stopping.is_set():
                    raise
                break
            stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._schedule(stream, source, "clients")

    def _schedule(self, stream, source, kind):
        thread = threading.Thread(target=self._bridge, args=(stream, source, kind), daemon=True)
        with self.lock:
            if self.stopping.is_set():
                stream.close()
                return
            self.links.add(stream)
            self.bridges.append(thread)
            thread.start()

    def _pump(self, origin, destination, kind, index):
        count = 0
        try:
            while data := origin.recv(1 << 16):
                destination.sendall(data)
                count += len(data)
        except (OSError, EOFError) as error:
            if not self.stopping.is_set():
                with self.lock:
                    self.failures.append(f"{kind} relay: {type(error).__name__}")
        finally:
            with self.lock:
                self.stats[kind][index] += count
            _stop_writing(destination)

    def _bridge(self, stream, source, kind):
        remote = None
        try:
            remote = self.verifier.open_channel(
                "direct-tcpip", ("127.0.0.1", self.verifier_port), source, timeout=15,
            )
            with self.lock:
                self.links.add(remote)
            outgoing = threading.Thread(target=self._pump, args=(stream, remote, kind, 0), daemon=True)
            outgoing.start()
            self._pump(remote, stream, kind, 1)
            outgoing.join(timeout=5)
            if outgoing.is_alive():
                with self.lock:
                    self.failures.append(f"{kind} outgoing relay did not close")
        except Exception as error:
            if not self.stopping.is_set():
                with self.lock:
                    self.failures.append(f"{kind} setup: {type(error).__name__}")
        finally:
            stream.close()
            if remote is not None:
                remote.close()
            with self.lock:
                self.links.discard(stream)
                self.links.discard(remote)

    def finish(self):
        with self.lock:
            bridges = self.bridges.copy()
        for thread in bridges:
            thread.join(timeout=10)
            ipc.require(not thread.is_alive(), "An SSH stream did not finish")
        ipc.require(not self.failures, self.failures)
        return dict(
            local_clients_to_verifier=self.stats["clients"][0],
            verifier_to_local_clients=self.stats["clients"][1],
            arbiter_to_verifier_via_controller=self.stats["arbiter_relay"][0],
            verifier_to_arbiter_via_controller=self.stats["arbiter_relay"][1],
        )

    def close(self):
        self.stopping.set()
        if self.listener is not None:
            self.listener.close()
        if self.arbiter_port is not None and self.arbiter.is_active():
            self.arbiter.cancel_port_forward("127.0.0.1", self.arbiter_port)
        if self.acceptor is not None:
            self.acceptor.join(timeout=1)
        with self.lock:
            for stream in self.links:
                stream.close()


def _run_remote_mode(job, mode, clients, counts, quotas, order, *, verifier_ssh, arbiter_ssh,
                     verifier_root, arbiter_root, verifier_python, arbiter_python,
                     client_cpu_limit, verifier_cpu_limit, arbiter_cpu_limit):
    m = ipc.messages()
    vk, ak = m.generate_signing_key(), m.generate_signing_key()
    keys = {f"client-{i:08d}": m.generate_signing_key() for i in range(len(clients))}
    roster = {cid: m.public_key_bytes(key).hex() for cid, key in keys.items()}
    public_v, public_a = m.public_key_bytes(vk), m.public_key_bytes(ak)
    rid = "wan-evidence-" + secrets.token_hex(16)
    token = secrets.token_hex(24)
    shared = dict(job=job, rid=rid, mode=mode, token=token)
    begun = time.perf_counter()
    verifier, arbiter, relay, processes = None, None, None, []
    try:
        verifier = RemoteRole(
            verifier_ssh, verifier_root, verifier_python, "verifier",
            dict(**shared, cpu_limit=verifier_cpu_limit, own_key=m.private_key_bytes(vk).hex(),
                 counterpart_key=public_a.hex(), roster=roster, counts=counts, quotas=quotas, order=order),
        )
        listening = verifier.read("listening")
        relay = SSHLinks(verifier_ssh.get_transport(), arbiter_ssh.get_transport(), listening["port"])
        client_port, arbiter_port = relay.start()
        arbiter = RemoteRole(
            arbiter_ssh, arbiter_root, arbiter_python, "arbiter",
            dict(**shared, port=arbiter_port, cpu_limit=arbiter_cpu_limit, own_key=m.private_key_bytes(ak).hex(),
                 counterpart_key=public_v.hex()),
        )
        ctx = mp.get_context("spawn")
        for (cid, key), local in zip(keys.items(), clients):
            process = ctx.Process(
                target=roles.client_worker,
                args=(client_port, token, job, rid, mode, cid, local, m.private_key_bytes(key), roster,
                      public_v, client_cpu_limit),
            )
            process.start()
            processes.append(process)
        launch_sec = time.perf_counter() - begun
        result_v, result_a = verifier.read("result")["data"], arbiter.read("result")["data"]
        verifier.finish()
        arbiter.finish()
        for process in processes:
            process.join(timeout=5)
            ipc.require(process.exitcode == 0, "A local benchmark client did not exit cleanly")
        traffic = relay.finish()
        links = dict(**result_v.pop("outbound"), **result_a.pop("outbound"))
        ipc.require(result_v["result_bytes"] == links["arbiter_result"], "Result byte mismatch across role hosts")
        return dict(
            verifier=result_v, arbiter=result_a, setup_sec=launch_sec, round_id=rid,
            application_bytes_by_link=links, total_application_bytes=sum(links.values()),
            ssh_stream_payload_bytes=traffic, verifier_affinity=listening["affinity"],
        )
    finally:
        if relay is not None:
            relay.close()
        for connection in (verifier, arbiter):
            if connection is not None:
                connection.close()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


def run_suite(*, verifier_ssh, arbiter_ssh, verifier_root, arbiter_root, output: Path,
              verifier_python="python3", arbiter_python="python3", stage="pilot",
              client_cpu_limit=10, verifier_cpu_limit=2, arbiter_cpu_limit=2):
    """Run with two already authenticated Paramiko-compatible SSHClient objects."""
    from threadpoolctl import threadpool_limits

    from experiments import paper_overnight_frozen_signed as archive
    from experiments import secure_cosa_paper_inputs as inputs
    from experiments import secure_cosa_paper_protocol as frozen
    from experiments.secure_cosa_local_runtime import atomic_json, file_sha256, local_result_path

    ipc.require(verifier_ssh.get_transport() is not arbiter_ssh.get_transport(), "Expected distinct SSH sessions")
    ipc.require(Path(output).resolve().is_relative_to(ROOT / "results"), "Save WAN evidence under project results")
    ipc.require(stage in {"pilot", "run"}, "Choose pilot or run")
    output = local_result_path(output)
    builder = frozen.builder_spec()
    roles.configure_cpu(client_cpu_limit)
    cases = []
    for method in ("wkm", "wgmm"):
        for seed in inputs.SEEDS:
            case = archive.make_case(None, "reuters", "0.05", seed, 41, method, "clean-f0", {})
            order = ["signed_clear_q6", "signed_paillier"]
            case["arm_order"] = order if (seed + (method == "wgmm")) % 2 else order[::-1]
            cases.append(case)
    pilot = [c for c in cases if c["seed"] == inputs.SEEDS[0]]
    plan = dict(
        dataset="Reuters", client_count=50, initialization=41, alpha=0.05, builder=builder,
        pair_validation="Frozen q6 input, Lloyd trace, model tolerance, and FIT/TEST assignments via original IPC executor",
        topology=("50 clients on the controller host; verifier and arbiter on distinct SSH hosts. "
                  "Arbiter-to-verifier traffic traverses the controller relay; no direct server-to-server claim."),
        transport=("Same SSH TCP forwarding in both arms. Exact application and framed TCP payload bytes; "
                   "SSH record, tunnel control, and lower-layer overhead excluded."),
        clocks=("Verifier monotonic start, publication send, and final verification ACK. "
                "Client verify durations are within-process; clocks across machines are not subtracted."),
        arms=["signed_clear_q6", "signed_paillier"],
        cpu_limits=dict(local_clients=client_cpu_limit, remote_verifier=verifier_cpu_limit, remote_arbiter=arbiter_cpu_limit),
        local_platform=platform.platform(), local_python=sys.version,
        driver_sha256=file_sha256(__file__), remote_role_sha256=file_sha256(roles.__file__),
        ipc_source_sha256=file_sha256(roles.IPC_SOURCE), cases=cases, pilot=[c["case_id"] for c in pilot],
    )
    planfile = output / "plan.json"
    if planfile.exists():
        ipc.require(archive.read(planfile) == plan, "Existing WAN plan differs")
    else:
        atomic_json(planfile, plan)
    plan_sha = file_sha256(planfile)
    if stage == "run":
        for case in pilot:
            check = archive.read(output / "pilot" / (case["case_id"] + ".json"))
            ipc.require(check["archive_validation_passed"] and check["plan_sha256"] == plan_sha,
                        "Both method pilots must pass before the full grid")
    selected = pilot if stage == "pilot" else cases
    rows = []
    original = ipc.run_mode
    ipc.run_mode = functools.partial(
        _run_remote_mode, verifier_ssh=verifier_ssh, arbiter_ssh=arbiter_ssh,
        verifier_root=verifier_root, arbiter_root=arbiter_root, verifier_python=verifier_python,
        arbiter_python=arbiter_python, client_cpu_limit=client_cpu_limit,
        verifier_cpu_limit=verifier_cpu_limit, arbiter_cpu_limit=arbiter_cpu_limit,
    )
    try:
        with threadpool_limits(1):
            for case in selected:
                destination = output / stage / (case["case_id"] + ".json")
                atomic_json(output / "progress.json", dict(stage=stage, completed=len(rows), expected=len(selected),
                                                           active=case["case_id"]))
                if destination.exists():
                    record = archive.read(destination)
                    ipc.require(record["archive_validation_passed"] and record["plan_sha256"] == plan_sha,
                                "A retained WAN record differs from the frozen plan")
                else:
                    record = ipc.execute(case, builder, plan_sha)
                    atomic_json(destination, record)
                rows.append(record)
                atomic_json(output / f"{stage}_summary.json", ipc.summarize(rows, len(selected)))
    finally:
        ipc.run_mode = original
    atomic_json(output / "progress.json", dict(stage=stage, completed=len(rows), expected=len(selected), active=None))
    return ipc.summarize(rows, len(selected))
