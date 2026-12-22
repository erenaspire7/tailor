# tailor

Measures each machine, then cuts a fine-tuning job to fit. The aim is to find out
that a job won't fit, or will be too slow, before paying for it, on any mix of Macs,
NVIDIA machines and cloud providers.

**Status: experimental research prototype.** Tailor can profile machines and split LoRA training across them. It has been exercised on a Mac and Modal GPUs, but has not been validated across arbitrary hardware or providers. Expect rough edges and check costs before running cloud jobs. See [ROADMAP.md](ROADMAP.md) for results and outstanding work.

```
uv sync
uv run tailor profile                                 # what this machine is, and what works on it
uv run tailor check jobs/qwen3-1.7b.toml              # will it fit, and how fast?
uv run tailor check jobs/qwen3-1.7b.toml --verify     # also run the whole model and compare
uv run pytest
```

## Other machines

```
uv run tailor host jobs/qwen3-1.7b.toml    # on this machine; prints a code
uv run tailor join <code>                  # on the other one
```

The joining machine finds the host by itself on the same network (mDNS, as Spotify
Connect does). If that's blocked, add `--host other-mac.local`.

- The code is the encryption key, so both sides prove they know it. Announcements
  aren't trusted: a fake host gets nowhere without the code.
- Each code lets in one machine, and the host stops listening after that.
- A host can only run the operations in `daemon.py`, not other commands.
- Both machines need the same version of tailor.

## How it predicts

It trains two short versions of the model (2 and 6 layers) for a few steps. Layers
all cost the same, so two depths give the fixed cost and the cost per layer. Weights
are random, since shapes decide the cost, so only the model's config is downloaded.

Memory has two figures. **In use** is what the job holds at its peak. **Needed** is
more, because PyTorch reserves extra and can't give all of it back. If the machine's
limit falls between them, the answer is "too close to call".

## Layout

| File | What |
|---|---|
| `job.py` | What to train |
| `device.py` | The differences between Apple, NVIDIA and CPU |
| `probe.py` | Trains a few steps and measures them, in its own process |
| `predict.py` | Short models to whole model |
| `daemon.py` | Runs on each machine: one JSON request per line, one answer back |
| `machine.py` | Talking to a machine, and timing the link to it |
| `join.py` | Finding, joining and encrypting |
| `plan.py` | How many layers each machine gets |
| `stage.py` | One machine's slice of a model |
| `near.py` | This machine's slice; runs the chain |
| `worker.py` | Another machine's slice |
| `remote.py` | Starting workers on Modal or here |

## Known limits

- Tested with an M4 Mac and Modal GPUs. Joining has only been tested between processes on the same Mac; separate LAN machines remain unverified.
- Times are only as steady as the machine. Other work on it can shift them a lot.
- Only LoRA, with every example at the longest length. No 4-bit yet.
- It assumes identical layers, so mixture-of-experts or hybrid models may be off.

## Training across machines

    tailor train jobs/train-qwen3-14b.toml --far modal:L4 --minutes 25
    tailor train jobs/train-qwen3-14b.toml --far join --far join --far modal:L4

Each `--far` is the next machine in the chain, after this one: `modal:<gpu>`,
`local[:<device>]` (another process here, for trying a job), or `join` (prints a
one-time code; run `tailor join <code>` on a machine on this network). tailor
measures every machine with random weights, decides how many layers each gets
(and leaves out a machine whose extra hop would cost more than it adds), has
each download only its own layers, trains, and saves one standard LoRA adapter
(load with `PeftModel.from_pretrained`). Exact-mode tests on small models produce matching adapters across splits; FP8 transfers can introduce differences. Supported model families: Llama, Mistral, Qwen2, Qwen3.

Every machine connects only to this one, which passes data along the chain. Hops
between machines on the same network are cheap; each cloud machine costs this
machine's upload, so two cloud machines in a row are slower than one bigger one.

Security: no worker listens on the network. Modal exposes only SSH, with a key
made for the run, forwarding only to the worker on 127.0.0.1; the host key is
pinned via Modal's API. Each container stops by itself after `--minutes` plus 20.
This machine listens only while machines are joining, and each code lets in one
machine. A worker only runs tailor's own operations. Modal keeps downloaded
weights in a volume named `tailor-weights`.

Machines can drop out. Every `--checkpoint-every` steps (default 10) this
machine keeps every slice's LoRA weights and optimizer state. When a machine goes
(its connection drops, or nothing comes back for 10 times a typical step), the
rest get a new split, take up the checkpoint, and repeat the steps since; a
machine the plan left out waits as a spare and can take over. Exact-mode recovery tests on small models match uninterrupted runs; FP8 and changes in the split can introduce differences. If the rest can't hold the model, the
adapter as of the last checkpoint is saved to `<out>-partial/`.

Speed settings in the job: `micro_batches` (default 4; doesn't change results)
and `wire = "fp8"` (halves the bytes between machines; on Qwen3-0.6B the final
loss matched exact to 4 decimal places). `--wire` and `--micro-batches` override
them for one run, and `--layers 8,12,8` sets the split by hand.
