"""The far half on a Modal GPU.

The far half has no login, so it listens on 127.0.0.1 inside the container. The
only exposed port is SSH, which accepts one key made for the run and only
forwards to the far half. Downloaded weights are kept in a Modal volume, so
each slice is only downloaded once.
"""
import os
import subprocess
import sys
import time

# This client needs the 2025.06 image builder; set it for tailor's own runs only,
# leaving the user's Modal profile alone.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

PORT = 8000
# The container's Python. Only plain data crosses to it, so it needn't match this
# machine's; Modal's image builder supports up to 3.13.
PY = min(f"{sys.version_info.major}.{sys.version_info.minor}", "3.13", key=lambda v: tuple(map(int, v.split("."))))

image = (
    modal.Image.debian_slim(python_version=PY)
    .apt_install("openssh-server")
    .uv_pip_install("torch==2.16.0", "transformers==5.27.1", "peft==0.22.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/cache/hf", "USE_HUB_KERNELS": "NO", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("tailor")
)
cache = modal.Volume.from_name("tailor-weights", create_if_missing=True)
app = modal.App("tailor", image=image)


@app.function(gpu="L4", timeout=3600, volumes={"/cache": cache})
def far(public_key: str, q: modal.Queue) -> None:
    os.makedirs("/root/.ssh", mode=0o700, exist_ok=True)
    with open("/root/.ssh/authorized_keys", "w") as f:
        f.write(public_key + "\n")
    os.chmod("/root/.ssh/authorized_keys", 0o600)
    os.makedirs("/run/sshd", exist_ok=True)
    subprocess.run(["ssh-keygen", "-A"], check=True, capture_output=True)
    sshd = subprocess.Popen(["/usr/sbin/sshd", "-D", "-e",
                             "-o", "PasswordAuthentication=no", "-o", "KbdInteractiveAuthentication=no",
                             "-o", "PermitRootLogin=prohibit-password", "-o", "AllowTcpForwarding=local",
                             "-o", f"PermitOpen=127.0.0.1:{PORT}", "-o", "X11Forwarding=no"])
    server = subprocess.Popen([sys.executable, "-m", "tailor.worker", "--port", str(PORT)])
    with open("/etc/ssh/ssh_host_ed25519_key.pub") as f:
        host_key = f.read().strip()
    try:
        with modal.forward(22, unencrypted=True) as tunnel:
            host, port = tunnel.tcp_socket
            # Sent over Modal's own authenticated API, so the other end can check it reached this container.
            q.put({"host": host, "port": port, "host_key": host_key})
            while server.poll() is None:
                if sshd.poll() is not None:
                    raise RuntimeError("sshd exited")
                time.sleep(1)
    finally:
        cache.commit()  # keep downloaded weights for next time
    if server.returncode:
        raise RuntimeError(f"the worker failed ({server.returncode}); its output is above")
