"""From two short models to the whole one. Pure arithmetic.

Every layer of a transformer costs the same, so cost is a fixed part (embeddings,
output, loss) plus a part per layer. Two depths are enough to separate them.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    fixed: float
    per_layer: float

    @classmethod
    def through(cls, a: tuple[int, float], b: tuple[int, float]) -> "Line":
        (xa, ya), (xb, yb) = a, b
        slope = (yb - ya) / (xb - xa)
        return cls(ya - slope * xa, slope)

    def at(self, layers: int) -> float:
        return self.fixed + self.per_layer * layers


@dataclass(frozen=True)
class Estimate:
    memory: Line
    time: Line
    total_layers: int
    limit_bytes: int
    # Reserved beyond what's in use. Some is cache PyTorch can give back and some
    # isn't, so the real need lies between peak_bytes and peak_bytes + slack.
    slack_bytes: float

    @property
    def peak_bytes(self) -> float:
        return self.memory.at(self.total_layers)

    @property
    def step_s(self) -> float:
        return self.time.at(self.total_layers)

    @property
    def safe_bytes(self) -> float:
        return self.peak_bytes + self.slack_bytes

    @property
    def verdict(self) -> str:
        if self.safe_bytes <= self.limit_bytes:
            return "fits"
        return "too close to call" if self.peak_bytes <= self.limit_bytes else "doesn't fit"

    @property
    def layers_that_fit(self) -> int:
        """What this machine could safely hold as one part of a split model."""
        room = self.limit_bytes - self.memory.fixed - self.slack_bytes
        return max(0, min(self.total_layers, int(room // self.memory.per_layer)))


def estimate(short: dict, longer: dict) -> Estimate:
    def line(key):
        return Line.through((short["layers"], short[key]), (longer["layers"], longer[key]))

    slack = max(s["reserved_bytes"] - s["peak_bytes"] for s in (short, longer))
    return Estimate(line("peak_bytes"), line("step_s"), short["total_layers"], short["limit_bytes"], slack)
