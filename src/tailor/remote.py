"""Starting workers somewhere, and stopping them again.

Each start yields a port on this machine's 127.0.0.1 that leads to a worker.
Nothing listens beyond this machine.
"""
import contextlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def local(device: str | None = None):
    """A worker as another process on this machine: for tests, and for trying a job."""
    port = free_port()
    cmd = [sys.executable, "-m", "tailor.worker", "--port", str(port)] + (["--device", device] if device else [])
    p = subprocess.Popen(cmd)
    try:
        yield port
    finally:
        try:
            p.wait(timeout=30)  # exits by itself after "bye"
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()


@contextlib.contextmanager
def modal(gpus: list[str], minutes: float, log=print):
    """Workers on Modal GPUs, each reachable only through SSH with a key made for this run.
    Yields a port per GPU, in order.

    Each container stops by itself after `minutes` (plus a little to load and
    finish), whatever happens here.
    """
    import modal as m

    from . import modal_far

    keys = tempfile.mkdtemp()
    tunnels, calls = [], []
    old = signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so cleanup runs when stopped
    limit_s = int(min(24 * 3600, minutes * 60 + 20 * 60))
    try:
        with m.enable_output(), modal_far.app.run():
            queues = []
            for k, gpu in enumerate(gpus):  # all start at once
                key = f"{keys}/id{k}"
                subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key], check=True)
                q = m.Queue.ephemeral()
                queues.append((q, q.__enter__()))
                fn = modal_far.far.with_options(gpu=gpu, timeout=limit_s)
                calls.append(fn.spawn(open(key + ".pub").read().strip(), queues[-1][1]))
                log(f"Starting a Modal {gpu} (stops by itself within {limit_s // 60} minutes)...")
            try:
                ports = []
                for k, (_, q) in enumerate(queues):
                    where = q.get(timeout=900)
                    known = f"{keys}/known_hosts{k}"
                    with open(known, "w") as f:
                        f.write(f"[{where['host']}]:{where['port']} {where['host_key']}\n")
                    port = free_port()
                    tunnels.append(subprocess.Popen(
                        ["ssh", "-N", "-i", f"{keys}/id{k}", "-p", str(where["port"]),
                         "-o", f"UserKnownHostsFile={known}", "-o", "StrictHostKeyChecking=yes",
                         "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15",
                         "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:{modal_far.PORT}",
                         f"root@{where['host']}"], stdin=subprocess.DEVNULL))
                    ports.append(port)
                time.sleep(3)
                if any(t.poll() is not None for t in tunnels):
                    raise RuntimeError("an SSH tunnel to Modal failed")
                yield ports
                for call in calls:
                    with contextlib.suppress(Exception):
                        call.get(timeout=120)  # lets each container save its downloads and stop cleanly
            finally:
                for call in calls:
                    with contextlib.suppress(Exception):
                        call.cancel()
                for q, _ in queues:
                    with contextlib.suppress(Exception):
                        q.__exit__(None, None, None)
    finally:
        for t in tunnels:
            t.terminate()
        shutil.rmtree(keys, ignore_errors=True)
        signal.signal(signal.SIGTERM, old)
