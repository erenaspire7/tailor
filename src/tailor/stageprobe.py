"""Train a few steps of one slice, with random weights, and report memory and time.

Runs as its own process, so memory is clean each time. A first slice gets token
ids and a random gradient back; a last slice gets random hidden states and
computes the loss; a middle slice gets random hidden states and a random
gradient. That's exactly the work each does in a real split.
"""
import json
import statistics
import sys
import time

from . import device as dev
from .job import Job

import torch  # noqa: E402  (after device, which sets its environment)


def run(job: Job, role: str, layers: int, steps: int = 3) -> dict:
    from . import stage

    device = dev.pick()
    config = stage.config_of(job.model)
    total = config.num_hidden_layers
    lo = {"first": 0, "last": total - layers}.get(role, (total - layers) // 2)
    hi = lo + layers
    dtype = getattr(torch, job.dtype)
    try:
        part = stage.build(job.model, lo, hi, device, dtype, first=role == "first", last=role == "last",
                           random=True, lora_rank=job.lora_rank, lora_targets=job.lora_targets,
                           checkpointing=job.checkpointing).train()
        params = stage.trainable(part)
        opt = torch.optim.AdamW(params) if params else None
        shape = (job.batch, job.seq_len)
        mask = torch.ones(shape, dtype=torch.long, device=device)
        times = []

        def step():
            dev.sync(device)
            t = time.perf_counter()
            if role == "first":
                out = part(torch.randint(0, config.vocab_size, shape, device=device), mask)
                if out.requires_grad:
                    out.backward(torch.randn_like(out))
            elif role == "middle":
                h = torch.randn(*shape, config.hidden_size, device=device, dtype=dtype, requires_grad=True)
                out = part(h, mask)
                out.backward(torch.randn_like(out))
            else:
                h = torch.randn(*shape, config.hidden_size, device=device, dtype=dtype, requires_grad=True)
                ids = torch.randint(0, config.vocab_size, shape, device=device)
                stage.loss_fn(part(h, mask), ids)[0].backward()
            if opt:
                opt.step()
                opt.zero_grad(set_to_none=True)
            dev.sync(device)
            times.append(time.perf_counter() - t)

        step()  # creates the optimizer's state, so the next step is a typical one
        with dev.Peak(device) as peak:
            step()
        reserved = dev.reserved_bytes(device)
        times.clear()
        for _ in range(steps):
            step()
    except Exception as e:
        if not dev.is_out_of_memory(e):
            raise
        return {"fits": False, "role": role, "layers": layers, "limit_bytes": dev.limit_bytes(device)}
    return {"fits": True, "role": role, "layers": layers, "total_layers": total, "peak_bytes": peak.read(),
            "reserved_bytes": max(reserved, peak.read()), "limit_bytes": dev.limit_bytes(device),
            "step_s": statistics.median(times)}


def measure(job: Job, role: str, depths=(1, 3)) -> list[dict]:
    """Each depth in a fresh process."""
    import subprocess

    out = []
    for n in depths:
        p = subprocess.run([sys.executable, "-m", "tailor.stageprobe", json.dumps(
            {"job": job.to_dict(), "role": role, "layers": n})], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"measuring {n} layers failed:\n{p.stderr[-2000:]}")
        out.append(json.loads(p.stdout.strip().splitlines()[-1]))
    return out


if __name__ == "__main__":
    a = json.loads(sys.argv[1])
    print(json.dumps(run(Job(**a.pop("job")), **a)))
