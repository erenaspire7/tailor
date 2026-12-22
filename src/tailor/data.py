"""A job's training text, tokenized. Only the first machine ever reads it."""
import torch

from .job import Job


def load(job: Job):
    """(train, held_out), each (ids, mask, labels). Held-out rows come first in the
    shuffled data and are never trained on."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    if job.data is None:
        raise ValueError("the job names no data: set data = \"<dataset id or file.jsonl>\"")
    if job.data.endswith((".jsonl", ".json")):
        rows = load_dataset("json", data_files=job.data, split="train")
    else:
        rows = load_dataset(job.data, split=job.split)
    rows = rows.shuffle(seed=job.seed)
    n_eval = min(job.eval_examples, len(rows) - 1)
    n_train = len(rows) - n_eval if job.train_examples is None else min(job.train_examples, len(rows) - n_eval)
    rows = rows.select(range(n_eval + n_train))
    tok = AutoTokenizer.from_pretrained(job.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        text = [job.template.format(**r) + (tok.eos_token or "") for r in rows]
    except KeyError as e:
        raise ValueError(f"the template uses {e}, but the data's columns are {rows.column_names}") from None
    enc = tok(text, max_length=job.seq_len, truncation=True, padding="max_length", return_tensors="pt")
    labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
    every = (enc.input_ids, enc.attention_mask, labels)
    return tuple(t[n_eval:] for t in every), tuple(t[:n_eval] for t in every)


def batches(part, size: int):
    return [tuple(t[i:i + size] for t in part) for i in range(0, len(part[0]), size)]


def schedule(train, job: Job) -> list:
    """Every batch of every epoch, in a fixed order, cut at max_steps."""
    steps = []
    for epoch in range(job.epochs):
        g = torch.Generator().manual_seed(job.seed + epoch)
        order = torch.randperm(len(train[0]), generator=g) if epoch else torch.arange(len(train[0]))
        steps += batches(tuple(t[order] for t in train), job.batch)
    return steps[:job.max_steps] if job.max_steps else steps
