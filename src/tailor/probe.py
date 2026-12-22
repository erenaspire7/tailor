"""Train a few real steps of a job and report memory and time.

Runs as its own process: memory is clean each time, and a crash here can't take
the daemon with it. Weights are random, because shapes decide the cost, not values.
"""
import json
import statistics
import sys
import time

from . import device as dev
from .job import Job

import torch  # after device, which sets its environment


def build(job: Job, device: str, layers: int | None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(job.model)
    total = config.num_hidden_layers
    if layers:
        config.num_hidden_layers = layers
        if getattr(config, "layer_types", None):
            config.layer_types = config.layer_types[:layers]
    config.use_cache = False
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(config, dtype=getattr(torch, job.dtype))
    if job.checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(
        model, LoraConfig(r=job.lora_rank, target_modules=list(job.lora_targets), task_type="CAUSAL_LM")
    )
    return model.to(device).train(), total, config.vocab_size


def run(job: Job, layers: int | None = None, steps: int = 3) -> dict:
    device = dev.pick()
    try:
        model, total, vocab = build(job, device, layers)
        opt = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        times = []

        def step():
            ids = torch.randint(0, vocab, (job.batch, job.seq_len), device=device)
            dev.sync(device)
            t = time.perf_counter()
            model(input_ids=ids, labels=ids).loss.backward()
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
        return {"fits": False, "layers": layers, "limit_bytes": dev.limit_bytes(device)}
    return {
        "fits": True,
        "layers": layers or total,
        "total_layers": total,
        "peak_bytes": peak.read(),
        "reserved_bytes": max(reserved, peak.read()),
        "limit_bytes": dev.limit_bytes(device),
        "step_s": statistics.median(times),
        "step_s_range": [min(times), max(times)],
    }


if __name__ == "__main__":
    args = json.loads(sys.argv[1])
    print(json.dumps(run(Job(**args.pop("job")), **args)))
