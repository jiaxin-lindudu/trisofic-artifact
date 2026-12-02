"""Reference launcher for the controller-relayed WAN comparison.

Set TRISOFIC_WORKSPACE to a full research workspace. Configure the separate
TRISOFIC_WAN_VERIFIER_* and TRISOFIC_WAN_ARBITER_* environments with HOST, USER,
and RUN_ROOT (an absolute remote directory). PORT and PYTHON default to 22 and
python3. KNOWN_HOSTS optionally supplies a pinned host-key file in addition to
system known hosts. The launcher prompts for passwords at connection time.
Running the reference benchmark requires its research dependencies and frozen
inputs. Artifact evidence checks use the included receipts.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from getpass import getpass
from hashlib import sha256
from pathlib import Path, PurePosixPath
import argparse
import os
import shlex

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TRISOFIC_WORKSPACE", HERE.parents[1])).resolve()
ROLES = ("verifier", "arbiter")
PACKAGES = (
    "numpy==2.2.6", "scipy==1.15.3", "scikit-learn==1.7.2", "joblib==1.5.3",
    "threadpoolctl==3.6.0", "cryptography==50.0.2", "cffi==2.0.0",
    "pycparser==2.23", "psutil==7.2.2", "gmpy2==2.3.2",
)


def role_settings(role):
    prefix = "TRISOFIC_WAN_" + role.upper() + "_"
    remote = PurePosixPath(os.environ[prefix + "RUN_ROOT"])
    if not remote.is_absolute() or remote == PurePosixPath("/") or ".." in remote.parts:
        raise ValueError("Set a dedicated absolute remote run directory")
    return {
        "host": os.environ[prefix + "HOST"],
        "port": int(os.environ.get(prefix + "PORT", "22")),
        "username": os.environ[prefix + "USER"],
        "python": os.environ.get(prefix + "PYTHON", "python3"),
        "known_hosts": os.environ.get(prefix + "KNOWN_HOSTS"),
        "root": remote.as_posix(),
        "launcher": (remote / "run-python").as_posix(),
    }


def connect(settings, password):
    import paramiko

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    if settings["known_hosts"]:
        client.load_host_keys(settings["known_hosts"])
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(settings["host"], port=settings["port"], username=settings["username"], password=password,
                   look_for_keys=False, allow_agent=False, timeout=12, auth_timeout=15)
    client.get_transport().set_keepalive(20)
    return client


def command(client, shell, timeout=300):
    _, out, err = client.exec_command(shell, timeout=timeout)
    output = out.read().decode("utf-8", "replace")
    errors = err.read().decode("utf-8", "replace")
    code = out.channel.recv_exit_status()
    if code:
        raise RuntimeError(f"Remote command exited {code}: {errors[-2200:]}")
    return output


def prepare_role(role, client, settings, bundle):
    remote = settings["root"]
    python = settings["python"]
    launcher = settings["launcher"]
    base = shlex.quote(remote)
    remote_zip = remote + "/worker.zip"
    command(client, f"mkdir -p {base}/tmp {base}/pydeps {base}/code")
    with client.open_sftp() as sftp:
        sftp.put(str(bundle), remote_zip)
        with sftp.open(launcher, "w") as f:
            f.write(f'#!/bin/sh\nexport PYTHONPATH={base}/pydeps\nexec {shlex.quote(python)} "$@"\n')
        sftp.chmod(launcher, 0o700)
    expected = sha256(bundle.read_bytes()).hexdigest()
    verify_archive = (
        "from hashlib import sha256; from pathlib import Path; from zipfile import ZipFile; "
        f"p=Path({remote_zip!r}); assert sha256(p.read_bytes()).hexdigest()=={expected!r}; "
        f"ZipFile(p).extractall({(remote+'/code')!r})"
    )
    command(client, shlex.join((python, "-B", "-c", verify_archive)))
    check_packages = (
        "from importlib.metadata import version; "
        f"pairs={tuple(p.split('==') for p in PACKAGES)!r}; "
        "assert all(version(name)==v for name,v in pairs); "
        "import numpy, scipy, sklearn, cryptography, psutil, gmpy2; "
        "print({name:version(name) for name,_ in pairs})"
    )
    check = shlex.join((launcher, "-B", "-c", check_packages))
    install = shlex.join((
        python, "-B", "-m", "pip", "install", "--quiet",
        "--disable-pip-version-check", "--no-cache-dir", "--no-deps",
        "--only-binary=:all:", "--target", remote+"/pydeps", *PACKAGES,
    ))
    print(f"{role}: bundle verified, checking pinned runtime.", flush=True)
    output = command(client, f"if ! {check} 2>/dev/null; then export TMPDIR={base}/tmp; {install} && {check}; fi")
    print(f"{role}: runtime {output.strip()}", flush=True)
    remote_time = command(client, shlex.join((launcher, "-B", "-c", "import time; print(time.time())")))
    print(f"{role}: UTC epoch during probe {remote_time.strip()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "pilot", "run", "all"))
    parser.add_argument("--bundle", type=Path, default=Path("wan-worker-code.zip"))
    parser.add_argument("--result-dir", default="reuters_wan_reference")
    args = parser.parse_args()
    settings = {role: role_settings(role) for role in ROLES}
    from wan_runner import run_suite, worker_bundle

    prepare = args.stage in {"prepare", "all"}
    if prepare and not args.bundle.exists():
        worker_bundle(args.bundle)
    with ExitStack() as stack:
        clients = {}
        for role in ROLES:
            client = connect(settings[role], getpass(f"{role} SSH password: "))
            stack.callback(client.close)
            clients[role] = client
            print(f"{role}: authenticated with the pinned host key.", flush=True)
        if prepare:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(prepare_role, role, client, settings[role], args.bundle)
                        for role, client in clients.items()]
                for job in jobs:
                    job.result()
        if args.stage != "prepare":
            stages = ("pilot", "run") if args.stage == "all" else (args.stage,)
            for stage in stages:
                summary = run_suite(
                    verifier_ssh=clients["verifier"], arbiter_ssh=clients["arbiter"],
                    verifier_root=settings["verifier"]["root"] + "/code",
                    arbiter_root=settings["arbiter"]["root"] + "/code",
                    verifier_python=settings["verifier"]["launcher"],
                    arbiter_python=settings["arbiter"]["launcher"],
                    output=ROOT / "results" / args.result_dir, stage=stage,
                )
                print(f'{stage}: {summary["completed_pairs"]}/{summary["planned_pairs"]} pairs, all_pass={summary["all_pass"]}', flush=True)
                if not summary["all_pass"]:
                    raise RuntimeError(f"Archive validation failed in {stage}")


if __name__ == "__main__":
    main()
