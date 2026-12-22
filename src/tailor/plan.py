"""How many layers each machine in a chain gets. Pure arithmetic.

Each machine's slice costs a fixed part (embeddings on the first, the output
layer and loss on the last) plus a part per layer, for memory and for time.
Measured at two depths on each machine, that gives lines to plan with.

The machines work as a pipeline: with m micro-batches, each does its share of
a micro-batch and passes it on. So does the network: everything passes through
this machine's upload once per machine it goes to. A step takes about

    (sum of every stage's time + (m - 1) * the slowest stage's time) / m

which for one micro-batch is just the sum. Activations go out to every other
machine, and gradients back to every one but the last, all through here. A machine in the middle of the chain
can be left out with no layers, when its extra hop costs more than it saves.
"""
from dataclasses import dataclass

from .predict import Line


@dataclass(frozen=True)
class Side:
    memory: Line
    time: Line
    limit_bytes: float
    slack_bytes: float  # reserved beyond in use: the real need is somewhere up to peak + slack

    @classmethod
    def from_samples(cls, a: dict, b: dict) -> "Side":
        line = lambda k: Line.through((a["layers"], a[k]), (b["layers"], b[k]))
        slack = max(s["reserved_bytes"] - s["peak_bytes"] for s in (a, b))
        return cls(line("peak_bytes"), line("step_s"), a["limit_bytes"], slack)

    def need(self, layers: int) -> float:
        return self.memory.at(layers) + self.slack_bytes

    def fits(self, layers: int) -> bool:
        return self.need(layers) <= self.limit_bytes

    def most_layers(self, total: int) -> int:
        room = self.limit_bytes - self.memory.fixed - self.slack_bytes
        return max(-1, min(total, int(room // max(self.memory.per_layer, 1))))


@dataclass(frozen=True)
class Plan:
    layers: list[int]  # how many each machine gets, in chain order; this machine first
    need_bytes: list[float]  # 0 for a machine left out
    step_s: float  # predicted, including the network

    @property
    def bounds(self) -> list[tuple[int, int]]:
        out, lo = [], 0
        for n in self.layers:
            out.append((lo, lo + n))
            lo += n
        return out

    def used(self, i: int) -> bool:
        """The first and last machines are always used: they hold the embeddings and the output."""
        return i in (0, len(self.layers) - 1) or self.layers[i] > 0


class DoesntFit(Exception):
    pass


def upload_s(used: list[int], hop_s: list[float]) -> float:
    """This machine's upload, shared by every hop: activations to each machine after it,
    and gradients back to each machine but the last that isn't this one."""
    workers = [i for i in used if i > 0]
    return sum(hop_s[i] for i in workers) + sum(hop_s[i] for i in workers[:-1])


def step_time(sides: list[Side], layers: list[int], m: int = 1, hop_s: list[float] | None = None) -> float:
    hop_s = hop_s or [0.0] * len(sides)
    last = len(sides) - 1
    used = [i for i in range(len(sides)) if i in (0, last) or layers[i] > 0]
    stages = [sides[i].time.at(layers[i]) for i in used]
    stages.append(upload_s(used, hop_s))
    return (sum(stages) + (m - 1) * max(stages)) / m


def choose(sides: list[Side], total: int, m: int = 1, hop_s: list[float] | None = None) -> Plan:
    """The fastest split at which every slice fits safely."""
    n = len(sides)
    cap = [s.most_layers(total) for s in sides]
    best: Plan | None = None

    def search(i: int, left: int, so_far: list[int]):
        nonlocal best
        if i == n - 1:
            if left > cap[i]:
                return
            layers = so_far + [left]
            if not all(sides[k].fits(layers[k]) for k in range(n) if k in (0, n - 1) or layers[k]):
                return
            t = step_time(sides, layers, m, hop_s)
            if best is None or t < best.step_s:
                need = [sides[k].need(layers[k]) if k in (0, n - 1) or layers[k] else 0.0 for k in range(n)]
                best = Plan(layers, need, t)
            return
        for k in range(min(left, max(cap[i], 0)) + 1):
            search(i + 1, left - k, so_far + [k])

    search(0, total, [])
    if best is None:
        held = [max(c, 0) for c in cap]
        raise DoesntFit(f"the {n} machines together hold about {sum(held)} of {total} layers "
                        f"({', '.join(map(str, held))})" +
                        (" and one can't even hold its fixed part" if min(cap[0], cap[-1]) < 0 else ""))
    return best


def fixed(sides: list[Side], layers: list[int], m: int = 1, hop_s: list[float] | None = None) -> Plan:
    """A split given by hand, with what it would need."""
    n = len(sides)
    need = [sides[k].need(layers[k]) if k in (0, n - 1) or layers[k] else 0.0 for k in range(n)]
    return Plan(list(layers), need, step_time(sides, layers, m, hop_s))
