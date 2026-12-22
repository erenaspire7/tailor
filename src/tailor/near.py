"""This machine's part: the data, the embeddings and the first layers. It drives the run.

Every other machine (a worker) has one connection, to this machine, and this
machine passes messages along the chain. So no worker listens on the network,
at the cost of every hop going through here. Machines on the same home network
are cheap hops; a cloud machine costs this machine's upload.

Each step splits the batch into micro-batches. Each goes through the first
layers here and is sent on as soon as it's ready, so the next machine works on
one while the next is on the wire and the one after is computed here. Gradients
come back the same way; every machine then updates once, exactly as if the
whole batch had gone through one machine.

Machines can drop out. Every few steps this machine keeps a checkpoint: every
slice's LoRA weights and optimizer state, named by layer. When a machine goes
(its connection drops, or nothing comes back for too long), the rest are given
a new split, take up the checkpoint, and repeat the steps since. A machine the
plan leaves out stays connected as a spare.
"""
import gc
import os
import queue
import socket
import statistics
import threading
import time

from . import data, device as dev, plan, stage, stageprobe, wire
from .duplex import Duplex
from .job import Job

import torch  # noqa: E402

GB = 1e9


class FarError(Exception):
    def __init__(self, msg: str, who: int | None = None):
        super().__init__(msg)
        self.who = who  # the machine that failed, when known


def connect(port: int, wait_s: float = 900) -> Duplex:
    """A worker behind 127.0.0.1:port, which may still be starting."""
    end = time.time() + wait_s
    while True:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=10)
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            wire.send(sock, {"op": "hello"})
            wire.recv(sock)
            return Duplex(sock, raw=True)
        except (ConnectionError, OSError):
            if time.time() > end:
                raise FarError("the other machine never answered")
            time.sleep(2)


class Chain:
    """The other machines, numbered from 1 in chain order. Messages for this machine
    land in one inbox; messages for another are passed on as they came, still encoded.
    Messages from an older generation (an abandoned step) are dropped."""

    def __init__(self, links: list[Duplex]):
        self.links = [None, *links]
        self.inbox: queue.Queue = queue.Queue()
        self.names = ["this machine"] + [f"machine {i}" for i in range(1, len(self.links))]
        self.gone: set[int] = set()  # left, or lost
        self.gen = 0
        for i in range(1, len(self.links)):
            threading.Thread(target=self._route, args=(i,), daemon=True).start()

    @property
    def workers(self) -> list[int]:
        return [i for i in range(1, len(self.links)) if i not in self.gone]

    def _route(self, i: int):
        link = self.links[i]
        while True:
            try:
                meta, ts = link.recv()
            except ConnectionError as e:
                if i not in self.gone:
                    self.inbox.put(({"from": i, "error": f"connection lost ({e})", "lost": True}, {}))
                return
            to = meta.pop("to", 0)
            meta["from"] = i
            if to == 0:
                self.inbox.put((meta, ts))
            elif to not in self.gone:
                meta.pop("_wire_bytes", None)
                try:
                    self.links[to].send(meta, ts)
                except ConnectionError:
                    pass  # that machine's own route reports it

    def send(self, i: int, op: str, tensors=None, **meta) -> None:
        try:
            self.links[i].send({"op": op, **meta}, tensors)
        except ConnectionError as e:
            raise FarError(f"{self.names[i]}: connection lost ({e})", who=i)

    def recv(self, timeout: float | None = None):
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                meta, ts = self.inbox.get(timeout=None if end is None else max(0.0, end - time.monotonic()))
            except queue.Empty:
                raise FarError(f"nothing came back for {timeout:.0f}s")
            who = meta.get("from")
            if who in self.gone or meta.get("gen", self.gen) != self.gen:
                continue  # from a machine already given up on, or a step already abandoned
            if "error" in meta:
                oom = "ran out of memory: " if meta.get("out_of_memory") else ""
                raise FarError(f"{self.names[who]}: {oom}{meta['error']}", who=who)
            return meta, wire.decode(ts)

    def gather(self, op: str, who, timeout: float | None = None, **meta) -> dict[int, tuple[dict, dict]]:
        """Ask several workers the same thing at once; their answers by worker."""
        who = list(who)
        for i in who:
            self.send(i, op, **meta)
        return self.collect(who, timeout)

    def collect(self, who, timeout: float | None = None, want: str | None = None) -> dict[int, tuple[dict, dict]]:
        """One answer from each of `who`; with `want`, only answers that carry that key."""
        got = {}
        while len(got) < len(who):
            meta, ts = self.recv(timeout)
            if meta.get("op") in ("bwd", "done", "evaluated") or (want and want not in meta):
                continue  # not an answer to a request
            got[meta["from"]] = (meta, ts)
        return got

    def silent(self, who, wait_s: float) -> list[int]:
        """Those that don't answer within wait_s."""
        for i in who:
            try:
                self.send(i, "hello")
            except FarError:
                pass
        answered, end = set(), time.monotonic() + wait_s
        while len(answered) < len(who) and time.monotonic() < end:
            try:
                meta, _ = self.recv(max(0.0, end - time.monotonic()))
            except FarError as e:
                if e.who is None:
                    break
                continue
            if "limit_bytes" in meta:
                answered.add(meta["from"])
        return [i for i in who if i not in answered]

    def drop(self, i: int) -> None:
        """Give up on a machine: no more messages to or from it."""
        self.gone.add(i)
        self.links[i].shut()

    def bytes_moved(self) -> int:
        return sum(link.sent + link.received for link in self.links[1:])

    def close(self):
        for i in self.workers:
            self.gone.add(i)
            try:
                self.links[i].send({"op": "bye"})
            except Exception:
                pass
        for link in self.links[1:]:
            link.close(wait=10)
        time.sleep(0.5)  # lets the byes' answers arrive, so the workers close first
        for link in self.links[1:]:
            link.shut()


def speed(chain: Chain, i: int, size: int = 4 << 20) -> dict:
    """Round trip, and how fast `size` bytes go up to worker i."""
    t = time.perf_counter()
    chain.gather("hello", [i])
    rtt = time.perf_counter() - t
    t = time.perf_counter()
    chain.send(i, "hello", {"blob": torch.zeros(size, dtype=torch.uint8)})
    chain.collect([i])
    up = time.perf_counter() - t - rtt
    return {"rtt_ms": rtt * 1e3, "up_mbit": size * 8 / max(up, 1e-6) / 1e6}


def layer_of(name: str) -> int:
    return int(name.split(".layers.", 1)[1].split(".", 1)[0])


def slice_of(saved: dict, lo: int, hi: int) -> dict:
    return {k: v for k, v in saved.items() if lo <= layer_of(k) < hi}


class Run:
    """Everything that changes when the chain does: the split, this machine's slice,
    and who's in it."""

    def __init__(self, job: Job, chain: Chain, device: str, dtype, total: int, m: int, log):
        self.job, self.chain, self.device, self.dtype, self.total, self.m, self.log = \
            job, chain, device, dtype, total, m, log
        self.part = self.opt = None
        self.sides: dict[tuple[int, str], plan.Side] = {}
        self.hop_s: dict[int, float] = {0: 0.0}
        self.used: list[int] = []
        self.p: plan.Plan | None = None

    def probe(self, who: list[int]) -> None:
        """Measure each slice at two depths, all machines at once, unless already known."""
        last = who[-1] if who else None
        want = [(i, "last" if i == last else "middle") for i in who]
        want = [(i, r) for i, r in want if (i, r) not in self.sides]
        if not want and (0, "first") in self.sides:
            return
        self.log("Measuring " + ("every machine" if len(want) == len(who) else
                                 ", ".join(self.chain.names[i] for i, _ in want) or "this machine") +
                 " with random weights...")
        for i, role in want:
            self.chain.send(i, "probe", job=self.job.to_dict(), role=role, depths=[1, 3])
        if (0, "first") not in self.sides:
            self.sides[0, "first"] = self._side(0, stageprobe.measure(self.job, "first", (1, 3)))
        got = self.chain.collect([i for i, _ in want], want="samples")
        for i, role in want:
            self.sides[i, role] = self._side(i, got[i][0]["samples"])

    def _side(self, i: int, samples: list[dict]) -> plan.Side:
        if not all(x["fits"] for x in samples):
            raise plan.DoesntFit(f"{self.chain.names[i]} can't even hold 3 layers and its fixed part")
        return plan.Side.from_samples(*samples)

    def arrange(self, layers: list[int] | None, saved: dict) -> None:
        """Split the model over the machines still here, load every slice, and take up `saved`."""
        who = self.chain.workers
        if not who:
            raise plan.DoesntFit("no other machine is left")
        self.probe(who)
        ms = [0, *who]
        sides = [self.sides[0, "first"]] + [self.sides[i, "last" if i == who[-1] else "middle"] for i in who]
        hops = [self.hop_s[i] for i in ms]
        if layers is None:
            p = plan.choose(sides, self.total, self.m, hops)
        else:
            p = plan.fixed(sides, layers, self.m, hops)
            if any(p.used(k) and p.need_bytes[k] > sides[k].limit_bytes for k in range(len(ms))):
                self.log("Warning: the split asked for may not fit")
        names = self.chain.names
        span = lambda a, b: f"layers {a}-{b - 1}" if b > a else "no layers"
        self.log("Plan:")
        for k, (lo, hi) in enumerate(p.bounds):
            if not p.used(k):
                self.log(f"  {names[ms[k]]}: spare (its hop would cost more than it saves)")
                continue
            head = "embeddings + " if k == 0 else ""
            tail = " + output" if k == len(ms) - 1 else ""
            self.log(f"  {names[ms[k]]}: {head}{span(lo, hi)}{tail} (up to {p.need_bytes[k] / GB:.1f} of "
                     f"{sides[k].limit_bytes / GB:.1f} GB)")
        used = [ms[k] for k in range(1, len(ms)) if p.used(k)]
        per_value = 1 if self.job.wire == "fp8" else self.dtype.itemsize
        config = stage.config_of(self.job.model)
        mb_hop = self.job.batch * self.job.seq_len * config.hidden_size * per_value / 1e6
        self.log(f"  about {p.step_s:.2f}s a step; {(2 * len(used) - 1) * mb_hop:.1f} MB a step up from this "
                 f"machine ({self.job.wire}), in {self.m} micro-batches")

        self.chain.gen += 1
        bounds = {ms[k]: p.bounds[k] for k in range(len(ms))}
        order = [0, *used]
        self.log("Loading weights (downloading any that aren't here yet)...")
        for k, i in enumerate(order[1:], 1):
            lo, hi = bounds[i]
            self.chain.send(i, "load", slice_of(saved, lo, hi), job=self.job.to_dict(), lo=lo, hi=hi,
                            prev=order[k - 1], next=order[k + 1] if k + 1 < len(order) else None, gen=self.chain.gen)
        t = time.perf_counter()
        self.part = self.opt = None
        gc.collect()
        dev.empty_cache(self.device)
        job = self.job
        self.part = stage.build(job.model, 0, bounds[0][1], self.device, self.dtype, first=True, last=False,
                                lora_rank=job.lora_rank, lora_targets=job.lora_targets, seed=job.seed,
                                checkpointing=job.checkpointing)
        params = stage.trainable(self.part)
        self.opt = torch.optim.AdamW(params, lr=job.lr) if params else None
        stage.restore(self.part, self.opt, slice_of(saved, *bounds[0]))
        here = time.perf_counter() - t
        loaded = {i: meta["load_s"] for i, (meta, _) in self.chain.collect(used, want="load_s").items()}
        self.log(f"Loaded: here {here:.0f}s, " + ", ".join(f"{names[i]} {loaded[i]:.0f}s" for i in used))
        self.p, self.used, self.bounds = p, used, bounds

    @property
    def first(self) -> int:
        return self.used[0]

    def checkpoint(self) -> dict:
        saved = stage.state(self.part, self.opt)
        for _, ts in self.chain.gather("state", self.used).values():
            saved.update(ts)
        return saved

    def evaluate(self, held_out) -> float | None:
        """All batches sent back to back, answers collected after."""
        if not len(held_out[0]):
            return None
        job, chain = self.job, self.chain
        self.part.eval()
        todo = data.batches(held_out, job.batch)
        with torch.no_grad():
            for ids, mask, labels in todo:
                h = self.part(ids.to(self.device), mask.to(self.device))
                chain.send(self.first, "eval", {**wire.encode("h", h, job.wire), "mask": mask.to(torch.uint8),
                                                "labels": labels}, codec=job.wire, gen=chain.gen)
        total = tokens = 0.0
        for _ in todo:
            meta, _ = chain.recv(self.stall_s(None))
            total += meta["loss_sum"]
            tokens += meta["tokens"]
        return total / tokens

    def stall_s(self, rows) -> float:
        """How long to wait for an answer before deciding a machine has gone."""
        if self.job_stall is not None:
            return self.job_stall
        if not rows:
            return 900.0  # the first step can include compiling and warming up
        return max(120.0, 10 * statistics.median(r["wall_s"] for r in rows[-20:]))

    job_stall: float | None = None

    def step(self, batch, rows) -> dict:
        """One optimizer step over `batch`, in m micro-batches."""
        job, chain, device = self.job, self.chain, self.device
        ids, mask, labels = batch
        tokens = int((labels[:, 1:] != -100).sum())
        parts = [p for p in zip(*(t.tensor_split(self.m) for t in batch)) if len(p[0])]
        near_s, hs = 0.0, []
        moved = chain.bytes_moved()
        t_start = time.perf_counter()
        self.part.train()
        for k, (i, msk, lab) in enumerate(parts):
            t = time.perf_counter()
            h = self.part(i.to(device), msk.to(device))
            ts = {**wire.encode("h", h, job.wire), "mask": msk.to(torch.uint8), "labels": lab}
            near_s += time.perf_counter() - t  # encoding moved h off the GPU, so this waited for it
            chain.send(self.first, "fwd", ts, mb=k, tokens=tokens, final=k == len(parts) - 1, codec=job.wire,
                       gen=chain.gen)
            hs.append(h)
        grads, done, wait = 0, {}, self.stall_s(rows)
        while grads < len(hs) or len(done) < len(self.used):
            meta, ts = chain.recv(wait)
            if meta["op"] == "bwd":
                grads += 1
                h = hs[meta["mb"]]
                t = time.perf_counter()
                if h.requires_grad:
                    h.backward(ts["grad"].to(device, h.dtype))
                near_s += time.perf_counter() - t
            elif meta["op"] == "done":
                done[meta["from"]] = meta
        t = time.perf_counter()
        if self.opt:
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        dev.sync(device)
        near_s += time.perf_counter() - t
        return {"loss": sum(d["loss_sum"] for d in done.values()) / max(tokens, 1),
                "wall_s": time.perf_counter() - t_start, "here_s": near_s,
                "there_s": {i: d["compute_s"] for i, d in done.items()}, "bytes": chain.bytes_moved() - moved}

    def lost(self, e: FarError) -> list[int]:
        """Which machines to give up on, after `e`."""
        if e.who is not None:
            return [e.who]
        self.log(f"{e}; checking who's still there...")
        quiet = self.chain.silent(self.chain.workers, min(60.0, self.job_stall or 60.0))
        return quiet  # empty: everyone answered, yet the step stalled; reload them all and repeat


def train(job: Job, links: list, minutes: float | None = None, log=print, device: str | None = None,
          layers: list[int] | None = None, checkpoint_every: int = 10, stall_s: float | None = None,
          on_step=None) -> dict:
    """`links`: the other machines in chain order, each a Duplex or a port on 127.0.0.1.
    `layers`: how many each machine gets (this one first), instead of the planner's choice.
    `checkpoint_every`: steps between checkpoints; losing a machine repeats at most that many.
    `stall_s`: how long to wait for an answer before deciding a machine has gone (default:
    10 times a typical step, at least 2 minutes). `on_step(k)`: called after each step."""
    device = device or dev.pick()
    dtype = getattr(torch, job.dtype) if device != "cpu" else torch.float32
    config = stage.config_of(job.model)
    total = config.num_hidden_layers
    if job.wire not in wire.CODECS:
        raise ValueError(f"wire = {job.wire!r}; choose from {wire.CODECS}")
    if not links:
        raise ValueError("give at least one other machine")
    if layers is not None and (len(layers) != len(links) + 1 or sum(layers) != total):
        raise ValueError(f"layers: give {len(links) + 1} counts adding up to {total}")
    m = max(1, min(job.batch, job.micro_batches or 4))
    out = job.out or os.path.join("adapters", job.model.rstrip("/").split("/")[-1])

    chain = Chain([connect(x) if isinstance(x, int) else x for x in links])
    run = Run(job, chain, device, dtype, total, m, log)
    run.job_stall = stall_s
    saved, saved_at, recoveries, rows = {}, 0, [], []
    start = final = None
    stopped = None
    try:
        W = chain.workers
        info = {i: meta for i, (meta, _) in chain.gather("hello", W).items()}
        for i in W:
            chain.names[i] = info[i]["name"]
        for i in W:  # one at a time, since they share this machine's upload
            info[i]["link"] = net = speed(chain, i)
            per_value = 1 if job.wire == "fp8" else dtype.itemsize
            run.hop_s[i] = job.batch * job.seq_len * config.hidden_size * per_value * 8 / 1e6 / max(net["up_mbit"], 1e-3)
            log(f"Machine {i}: {info[i]['name']}, {info[i]['limit_bytes'] / GB:.1f} GB; "
                f"{net['rtt_ms']:.0f} ms round trip, {net['up_mbit']:.0f} Mbit/s up")
        first_plan = layers
        train_set, held_out = data.load(job)
        todo = data.schedule(train_set, job)
        began = time.perf_counter()

        k, planned = 0, len(todo)
        while True:
            try:
                if run.p is None:
                    try:
                        run.arrange(first_plan, saved)
                    except plan.DoesntFit as fit:
                        if not recoveries:
                            raise
                        raise plan.DoesntFit(f"after losing {', '.join(recoveries[-1]['lost'])}: {fit}")
                    first_plan = None  # a split given by hand is for the machines it was given for
                    if recoveries and "took_s" not in recoveries[-1]:
                        recoveries[-1]["took_s"] = time.perf_counter() - lost_at
                if start is None:
                    start = run.evaluate(held_out)
                    if start is not None:
                        log(f"Held-out loss before training: {start:.4f} ({len(held_out[0])} examples)")
                while k < len(todo):
                    rows.append(run.step(todo[k], rows))
                    k += 1
                    if k % 10 == 0 or k == len(todo):
                        last = rows[-10:]
                        avg = lambda f: sum(f(r) for r in last) / len(last)
                        there = ", ".join(f"{chain.names[i]} {avg(lambda r: r['there_s'].get(i, 0.0)):.2f}s"
                                          for i in run.used)
                        log(f"step {k}/{len(todo)}: loss {avg(lambda r: r['loss']):.3f}; "
                            f"{avg(lambda r: r['wall_s']):.2f}s a step (computing: here "
                            f"{avg(lambda r: r['here_s']):.2f}s, {there}; "
                            f"{avg(lambda r: r['bytes']) / 1e6:.1f} MB through here)")
                    if minutes and time.perf_counter() - began > minutes * 60 and k < len(todo):
                        stopped = f"time limit after {k} of {len(todo)} steps"
                        log(f"Stopping: {stopped}")
                        todo = todo[:k]
                    if k % checkpoint_every == 0 or k == len(todo):
                        t = time.perf_counter()
                        saved, saved_at = run.checkpoint(), k
                        if k < len(todo):
                            log(f"Checkpoint at step {k} ({time.perf_counter() - t:.1f}s)")
                    if on_step:
                        on_step(k)
                final = run.evaluate(held_out)
                if final is not None:
                    log(f"Held-out loss after training: {final:.4f}")
                break
            except FarError as e:
                lost_at = time.perf_counter()
                if len(recoveries) >= max(5, 2 * len(links)):
                    raise FarError(f"gave up after {len(recoveries)} recoveries; last: {e}")
                chain.gen += 1  # whatever is still on its way from the abandoned step is dropped
                gone = run.lost(e)
                for i in gone:
                    chain.drop(i)
                what = ", ".join(chain.names[i] for i in gone) or "nobody (a step stalled)"
                log(f"Lost {what} ({e}). Rearranging the {len(chain.workers)} left; repeating from step {saved_at}.")
                recoveries.append({"at_step": k, "lost": [chain.names[i] for i in gone], "from_step": saved_at,
                                   "reason": str(e)})
                k, rows, run.p = saved_at, rows[:saved_at], None
        train_s = time.perf_counter() - began
        peaks = {i: meta["peak_bytes"] for i, (meta, _) in chain.gather("stats", run.used).items()}
    except BaseException:
        if saved:  # keep what was learned up to the last checkpoint
            partial = out + "-partial"
            stage.save_adapter(partial, {k: v for k, v in saved.items() if "|" not in k}, job.model,
                               job.lora_rank, job.lora_targets)
            log(f"Saved the adapter as of step {saved_at} to {partial}/")
        raise
    finally:
        try:
            chain.close()
        except Exception:
            pass

    stage.save_adapter(out, {k: v for k, v in saved.items() if "|" not in k}, job.model, job.lora_rank,
                       job.lora_targets)
    log(f"Adapter saved to {out}/ (load it with PeftModel.from_pretrained)")
    n = max(len(rows), 1)
    mean = lambda f: sum(f(r) for r in rows) / n
    p, ms = run.p, [0] + [i for i in range(1, len(chain.links))]
    machines = []
    for i in ms:
        mc = {"name": chain.names[i], "layers": list(run.bounds.get(i, (0, 0))), "used": i == 0 or i in run.used,
              "lost": any(chain.names[i] in r["lost"] for r in recoveries)}
        if i == 0:
            mc["compute_s"] = mean(lambda r: r["here_s"])
        else:
            mc.update(link=info[i]["link"], peak_bytes=peaks.get(i),
                      compute_s=mean(lambda r: r["there_s"].get(i, 0.0)))
        machines.append(mc)
    return {"model": job.model, "layers": [mc["layers"][1] - mc["layers"][0] for mc in machines if mc["used"]],
            "total_layers": total, "machines": machines, "wire": job.wire, "micro_batches": m,
            "plan_step_s": p.step_s, "steps": len(rows), "planned_steps": planned, "stopped": stopped,
            "recoveries": recoveries, "start_eval_loss": start, "final_eval_loss": final, "train_s": train_s,
            "per_step": {"wall_s": mean(lambda r: r["wall_s"]), "mb": mean(lambda r: r["bytes"]) / 1e6},
            "losses": [r["loss"] for r in rows], "adapter": out}
