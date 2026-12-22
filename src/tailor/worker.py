"""Another machine's part of the chain: some middle layers, or the last layers and the loss.

A worker talks only to the machine that runs the job, which passes its messages
on to the next machine in the chain. It never listens on the network: it's
either reached through an SSH tunnel to 127.0.0.1 (cloud), or it connected out
to the host itself (`tailor join`).

Each message says which machine it's for (`to`; 0 is the host). In training:

    fwd   hidden states for a micro-batch; a middle worker passes its output on,
          the last one computes the loss and sends the gradient straight back
    bwd   the gradient of this worker's output; its input's gradient goes back
    done  sent to the host after the batch's last micro-batch, once this
          worker's optimizer has stepped

When a machine is lost, the host loads every worker again with a new split, a
saved state, and a new generation number. Messages of an older generation are
left from the abandoned step and are dropped.
"""
import argparse
import platform
import socket
import time

from . import device as dev
from . import stage, wire
from .duplex import Duplex
from .job import Job

import torch  # noqa: E402

OPS = ("hello", "probe", "load", "fwd", "bwd", "eval", "adapter", "state", "stats")  # all a host can ask for


class Worker:
    def __init__(self, device: str | None = None):
        self.device = device or dev.pick()
        self.part = self.opt = self.job = None
        self.pending: dict[int, tuple] = {}
        self.compute_s = self.loss_sum = 0.0
        self.gen = 0

    def hello(self, meta, ts):
        d = self.device
        name = torch.cuda.get_device_name() if d == "cuda" else f"{platform.node().split('.')[0]} ({d})"
        return [({"to": 0, "device": d, "name": name, "limit_bytes": dev.limit_bytes(d)}, {})]

    def probe(self, meta, ts):
        from . import stageprobe

        samples = stageprobe.measure(Job(**meta["job"]), meta["role"], tuple(meta["depths"]))
        return [({"to": 0, "samples": samples}, {})]

    def load(self, meta, ts):
        """Load a slice (again, after a loss: any old one is let go first), and take
        up the saved training state in `ts`, if any."""
        import gc

        self.part = self.opt = None
        self.pending.clear()
        self.compute_s = self.loss_sum = 0.0
        gc.collect()
        dev.empty_cache(self.device)
        job = self.job = Job(**meta["job"])
        self.prev, self.next, self.last = meta["prev"], meta.get("next"), meta["next"] is None
        self.gen = meta.get("gen", 0)
        t = time.perf_counter()
        self.part = stage.build(job.model, meta["lo"], meta["hi"], self.device, self.dtype, first=False,
                                last=self.last, lora_rank=job.lora_rank, lora_targets=job.lora_targets,
                                seed=job.seed, checkpointing=job.checkpointing)
        params = stage.trainable(self.part)
        self.opt = torch.optim.AdamW(params, lr=job.lr) if params else None
        if ts:
            stage.restore(self.part, self.opt, ts)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        return [({"to": 0, "load_s": time.perf_counter() - t}, {})]

    @property
    def dtype(self):
        return getattr(torch, self.job.dtype) if self.device != "cpu" else torch.float32

    def _input(self, ts, grad: bool):
        h = ts["h"].to(self.device, self.dtype)
        return h.requires_grad_(True) if grad else h, ts["mask"].to(self.device)

    def fwd(self, meta, ts):
        """One micro-batch. The last worker weights its loss by the micro-batch's share
        of the whole batch's tokens, so the gradients add up to exactly those of the
        whole batch."""
        if meta.get("gen") != self.gen:
            return []  # left from a step that was abandoned
        dev.sync(self.device)
        t = time.perf_counter()
        self.part.train()
        h, mask = self._input(ts, grad=True)
        codec = meta["codec"]
        if self.last:
            mean, n = stage.loss_fn(self.part(h, mask), ts["labels"].to(self.device))
            total = mean * n if n else mean.nan_to_num() * 0  # a micro-batch of padding only adds nothing
            (total / meta["tokens"]).backward()
            self.loss_sum += total.item()
            out = [({"to": self.prev, "op": "bwd", "mb": meta["mb"], "gen": self.gen},
                    wire.encode("grad", h.grad.to(ts["h"].dtype), codec))]
            self.compute_s += time.perf_counter() - t
            return out + self._finish(meta["final"])
        y = self.part(h, mask)
        self.pending[meta["mb"]] = (h, y, meta["final"], ts["h"].dtype, codec)
        out = [({**meta, "op": "fwd", "to": self.next}, {**wire.encode("h", y, codec), "mask": ts["mask"], "labels": ts["labels"]})]
        self.compute_s += time.perf_counter() - t  # encoding moved y off the GPU, so this waited for it
        return out

    def bwd(self, meta, ts):
        if meta.get("gen") != self.gen:
            return []
        t = time.perf_counter()
        h, y, final, dtype, codec = self.pending.pop(meta["mb"])
        y.backward(ts["grad"].to(self.device, y.dtype))
        out = [({"to": self.prev, "op": "bwd", "mb": meta["mb"], "gen": self.gen},
                wire.encode("grad", h.grad.to(dtype), codec))]
        self.compute_s += time.perf_counter() - t
        return out + self._finish(final)

    def _finish(self, final: bool):
        """After the batch's last micro-batch, step and report."""
        if not final:
            return []
        t = time.perf_counter()
        if self.opt:
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        dev.sync(self.device)
        self.compute_s += time.perf_counter() - t
        done = {"to": 0, "op": "done", "compute_s": self.compute_s, "loss_sum": self.loss_sum, "gen": self.gen}
        self.compute_s = self.loss_sum = 0.0
        return [(done, {})]

    def eval(self, meta, ts):
        if meta.get("gen") != self.gen:
            return []
        self.part.eval()
        with torch.no_grad():
            h, mask = self._input(ts, grad=False)
            y = self.part(h, mask)
            if self.last:
                loss, n = stage.loss_fn(y, ts["labels"].to(self.device))
                return [({"to": 0, "op": "evaluated", "loss_sum": loss.item() * n, "tokens": n, "gen": self.gen},
                         {})]
            return [({**meta, "op": "eval", "to": self.next},
                     {**wire.encode("h", y, meta["codec"]), "mask": ts["mask"], "labels": ts["labels"]})]

    def adapter(self, meta, ts):
        return [({"to": 0}, stage.adapter(self.part))]

    def state(self, meta, ts):
        return [({"to": 0}, stage.state(self.part, self.opt))]

    def stats(self, meta, ts):
        return [({"to": 0, "peak_bytes": torch.cuda.max_memory_allocated() if self.device == "cuda" else None}, {})]

    def run(self, link: Duplex) -> None:
        """Do what the host asks, until it says bye or goes."""
        try:
            while True:
                meta, ts = link.recv()
                op = meta.pop("op")
                meta.pop("_wire_bytes", None)
                if op == "bye":
                    link.send({"to": 0})
                    return
                try:
                    if op not in OPS:
                        raise ValueError(f"no such operation: {op}")
                    for m, t in getattr(self, op)(meta, ts):
                        link.send(m, t)
                except Exception as e:  # tell the host why, rather than just hanging up
                    link.send({"to": 0, "error": f"{type(e).__name__}: {e}", "out_of_memory": dev.is_out_of_memory(e)})
                    raise
        except ConnectionError:
            pass  # the host has gone
        finally:
            link.close()


def serve(port: int, device: str | None = None) -> None:
    """Wait on 127.0.0.1 for one host, then work for it and exit."""
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    print(f"tailor worker: waiting on 127.0.0.1:{port}", flush=True)
    worker = Worker(device)
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            meta, _ = wire.recv(conn)  # an SSH tunnel accepts before this side is up, so the host checks first
        except (ConnectionError, OSError):
            conn.close()
            continue
        if meta.get("op") == "hello":
            break
        conn.close()
    srv.close()  # one host per run
    wire.send(conn, *worker.hello({}, {})[0])
    with conn:
        worker.run(Duplex(conn))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    serve(a.port, a.device)
