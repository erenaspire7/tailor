# Roadmap

Goal: train models across whatever machines are available (Macs, NVIDIA GPUs,
Modal, rented GPUs, and eventually phones and old laptops), splitting the work
so that a model too big for any one machine still trains.

Each phase ends with a test that proves it worked.

## Done

- **Fit check.** `tailor check` predicts LoRA memory exactly for Qwen3
  0.6B, 1.7B and 4B on an M4 Pro, and time to within about 11%.
- **Averaging across hardware** (`~/repos/personal/flower-test`). Flower
  combined LoRA training on a Mac and a Modal L4 to within 1.1% of one
  machine's result (held-out loss 1.548 vs 1.531). Averaging needs every
  machine to hold the whole model, so it doesn't help when a model doesn't
  fit. Each round also spent about 140 s outside training; the cause isn't
  confirmed.
- **Splitting a model** (`~/repos/personal/split-test`). Qwen3-0.6B with
  layers 0–7 on the Mac and 8–27 on a Modal L4 matched the baseline
  (1.53114 vs 1.53108). Chained halves match the whole model's loss and
  gradients exactly. The network took 2.6 of each 3.2 s step (240 ms round
  trip, ~12 Mbit/s up), about 8.4 MB per step.

## Phase 1: one command, two machines (done 2026-12-21)

Result: `tailor train jobs/train-qwen3-14b.toml --far modal:L4` trained
Qwen3-14B (about 29.5 GB of weights) with embeddings + layers 0–10 on the Mac
and layers 11–39 + output on an L4. The planner predicted at most 23.4 GB on
the L4 and it peaked at 23.0 GB. 40 steps took 8 minutes (Mac 3.8 s, L4 1.4 s,
network 6.7 s per step) and held-out loss went 1.344 → 1.035 on 16 examples.
The saved adapter covers all 40 layers. Loading a saved adapter into the whole
model is tested on tiny models; the 14B one can't be checked on either machine
alone, which is the point.

Decisions taken: a job file (no `@tailor.defer` yet), Mac + Modal, code in tailor.


- `tailor train job.toml` measures each machine and the link, picks the
  cut, starts the remote half, trains, and stops everything.
- The halves' adapters are saved as one ordinary LoRA file.
- Security rules built in: nodes only connect out, remote machines stop at a
  time limit, a new key every run.
- Works with common decoder model families, not only Qwen3.
- **Proof:** Qwen3-14B, which fits on neither the Mac (~19 GB) nor an L4
  (~22 GB) alone. That's the original out-of-memory failure.

## Phase 2: make it fast (done 2026-12-21)

- `wire = "fp8"`: activations and gradients sent at 1 byte a value with a
  per-token scale (half of bfloat16).
- Micro-batches with separate send and receive threads on both machines, so
  computing, uploading and downloading overlap. Gradients are weighted by each
  micro-batch's share of the batch's tokens, so training is unchanged (tested).

Result, Qwen3-0.6B, Mac layers 0–7 + L4 layers 8–27, batch 8 × 256 tokens:

| | per step | held-out loss after 300 steps |
|---|---|---|
| C: one batch, exact (Phase 1) | 3.52 s | (30 steps only) |
| A: 4 micro-batches, exact | 2.60 s | 1.5443 |
| B: 4 micro-batches, fp8 | 1.81 s | 1.5444 |

B is about half of C's step time, and fp8 cost nothing measurable in quality.
Caveat: the home link's upload varied between 3 and 14 Mbit/s across the runs.

Left over: four micro-batches tripled the L4's compute (0.31 → 0.95 s a step),
which is now half of each step. Choosing the number of micro-batches from the
measured link and compute speeds is the next easy win. fp8 is untested on 14B.

## Later: 4-bit slices (QLoRA)

- Each slice picks its own storage: 4-bit on NVIDIA (bitsandbytes), 16-bit on
  Macs, where bitsandbytes doesn't run. Only activations cross, so they can differ.
- Makes 32B–70B models practical on a few consumer machines.

## Phase 3: more than two machines (built; LAN proof pending)

Built:
- Chains of any length: `--far` once per machine, in order: `modal:<gpu>`,
  `local[:<device>]`, or `join` (one-time code; `tailor join <code>` on the other
  machine). Several Modal GPUs start at once from one app run.
- This machine is the relay: every worker keeps one connection to it, and it
  passes messages along still encoded. No worker listens. A joined machine opens
  two TLS connections (one per direction), since one TLS connection can't safely
  send and receive from two threads at once; the second is keyed by a secret
  sent over the first.
- Middle stages: forward, keep the output, backward when the gradient comes, step
  after the batch's last micro-batch, then tell the host `done`.
- Planner over N machines: fastest split that fits, pipeline-aware
  ((sum of stages + (m-1) x slowest) / m), with this machine's upload as a
  stage; it leaves out a middle machine whose hops cost more than it gives.
- LoRA starts from values set by the seed and the layer's place in the model, so
  the adapter is the same however the model is split. Tested: 2, 3 and 4 machines
  (one of them joined over TLS) train identical adapters.

Results (Qwen3-0.6B, fp8, 4 micro-batches, 20 steps, 2026-12-21):

| Chain | Layers | Step | Compute per step | Held-out loss |
|---|---|---|---|---|
| M4 -> T4 -> L4 (all Modal hops through this Mac) | 8 / 8 / 12 | 27.5 s | M4 0.40 s, T4 1.23 s, L4 0.66 s | 1.9785 -> 1.6876 |

- The upload was 2-3 Mbit/s that day, and a cloud machine in the middle costs
  three uploads a step (activations to both, gradients back to the middle one),
  6.3 MB. The planner first counted two; fixed. With the fix it would have left
  the T4 out, which is right on that link.
- First try used 300 held-out examples: evaluation alone would have taken ~15
  minutes, past the containers' time limit. Stopped and rerun with 32.

Left:
- **Proof with the M3 Pro and M1 Pro** joined over the home network, where hops
  are cheap. Needs tailor on them: one wheel file (`uv build`), then
  `uvx --from tailor-0.1.0-py3-none-any.whl tailor join <code>`.
- Direct links between cloud machines: see "Next: keep the home link out of the
  way" below.
- Evaluation sends every batch through the chain: keep eval sets small, or
  evaluate less often.

## Next: keep the home link out of the way (Modal)

Phase 3 showed the home upload is the bottleneck whenever the cloud is in the
chain: every hop goes through this machine, and a slow day (2-3 Mbit/s) made
each step 27 s. The cloud should be one block that the home link crosses at
most once, carrying as little as possible. In order:

1. **"This machine holds nothing."** It keeps the data and runs the job (plan,
   start and stop machines, log, evaluate, save the adapter) but holds no
   layers and no embeddings; the first cloud machine takes the embeddings. What
   crosses the home link is token ids, mask and labels (~25 KB a step on
   0.6B, ~12 KB on 14B) instead of activations (2-5 MB a step in fp8). The
   planner treats it as one more choice, giving this machine nothing when its
   link is too slow for its memory and compute to be worth the hop. Cost: the
   cloud has to hold the whole model, so it may need a bigger GPU or several.
   Needs a worker that can be first (embeddings), and the planner to price the
   token-only hop.
2. **Several GPUs in one container as one worker** (`gpu="L4:4"`, up to 8 of
   one type). The worker runs several stages, one per GPU, and hops between them
   stay inside the machine. Nothing new on the network. Covers models too big
   for one GPU.
3. **Private networking between Modal workers** (`i6pn=True`), for mixed GPU
   types or more than 8 GPUs. Neighbouring cloud workers connect directly
   (50+ Gbps, region-scoped, visible only to containers in the workspace),
   sharing addresses through the run's Queue as the SSH details are now. This
   machine stays the coordinator; only one hop, if any, crosses home.
4. Not planned: Modal clusters (`@clustered`, RDMA, gang scheduling). More than
   tailor needs; check whether it's still experimental and which plans have it
   if that changes.

The same idea applies at home: Macs on one network should talk to their
neighbours directly too, authorised by the join code, instead of through this
machine. Then the chain is two blocks (home, cloud) joined by one hop.

Reminder: for one job that doesn't fit one small GPU, a single big GPU (an
A100 80GB holds a 14B LoRA) needs no splitting. Splitting across home and
cloud pays when the link is fast or it saves renting the bigger GPU; splitting
across home machines pays when they're on one network.

## Phase 4: devices that come and go (going: done 2026-12-21; coming: not yet)

Built:
- Checkpoints held by this machine every `--checkpoint-every` steps (default
  10): every slice's LoRA weights and AdamW state, named by layer, so any split
  can take them up. 0.6B: 4-7 s each over a slow link.
- A machine is lost when its connection drops, or nothing comes back for 10
  times a typical step (at least 2 minutes); then whoever doesn't answer a
  hello is dropped.
- Recovery: new generation number (anything still on its way from the
  abandoned step is dropped), new split over who's left (re-measuring a machine
  whose role changes), every slice reloaded, checkpoint taken up, steps since
  repeated. A machine the plan leaves out waits as a spare.
- If the rest can't hold the model, the adapter as of the last checkpoint is
  saved to `<out>-partial/`.
- Tests (all on the CPU): losing the middle machine, the last machine, a spare
  taking over, a machine that freezes without disconnecting, a loss in the
  middle of a step: each ends with the same adapter as a run that lost nothing.

Proof (Qwen3-0.6B, fp8, M4 -> T4 -> L4, checkpoints every 5 steps): stopped
the L4's container (`modal container stop`) during step 12 of 20.
- Noticed at once (the SSH tunnel closed); replanned in 26 s: the planner put
  all 28 layers on the M4 and only the output on the T4, which on a 3 Mbit/s
  link is right. Repeated steps 11-12 and finished.
- Held-out loss 1.9785 -> 1.6883, against 1.6876 for the uninterrupted Phase 3
  run of the same job (fp8 rounds at the cuts, and the cuts moved; in exact
  mode the tests show identical adapters).
- The first try found a real bug: messages from the abandoned step that were
  still on their way were taken as answers to the re-measuring. Fixed (new
  generation as soon as a loss is noticed); the mid-step test reproduces it.

Left:
- **Coming:** a machine joining during a run (the host would listen for the
  whole run, one code per machine), and starting a replacement cloud machine
  when the rest can't hold the model.
- **This machine is still the single point of failure.** Checkpoints are kept
  in memory only; writing them to disk would allow `--resume`.
- Spare copies of slices (SWARM) and groups averaging now and then (DiLoCo):
  only worth it with many machines.
- Checkpoints come back over the home link; for big models, keep each
  worker's own slice there and fetch only a lost one's.

## Phase 5: the pool

- Phones and old laptops, which means an app rather than a Python script.
- Checking that returned results are honest.
- A way for other people to lend their devices.

## Open decisions

1. **What the user writes:** job file now; `@tailor.defer` on their own script later?
2. **More providers:** any GPU reachable over SSH, after Modal.
3. **Downloads:** each machine fetches its own slice once (the Mac's 12 GB took
   23 minutes at ~3.5 MB/s, logged in). For a pool of home devices this
   first download is a real cost.
