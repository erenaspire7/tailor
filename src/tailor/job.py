"""What to train. Plain data, so it can be sent to any machine."""
import tomllib
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Job:
    model: str  # Hugging Face id or local folder
    seq_len: int  # the longest example, since that's the one that runs out of memory
    batch: int = 1
    dtype: str = "bfloat16"
    lora_rank: int = 16
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    checkpointing: bool = True
    # Training. Only `tailor train` needs these; `tailor check` measures with random data.
    data: str | None = None  # Hugging Face dataset id, or a local .jsonl file
    split: str = "train"
    template: str = "{text}"  # how a row becomes training text, e.g. "Q: {question}\nA: {answer}"
    train_examples: int | None = None  # None: all of them
    eval_examples: int = 100  # held out from the start of the shuffled data, never trained on
    lr: float = 2e-4
    epochs: int = 1
    max_steps: int | None = None
    seed: int = 0
    # Speed. Results are the same whatever micro_batches is; wire = "fp8" halves
    # the bytes sent between machines at a small cost in precision.
    micro_batches: int | None = None  # None: min(batch, 4)
    wire: str = "exact"  # or "fp8"
    out: str | None = None  # where the adapter goes; default adapters/<model name>

    @classmethod
    def load(cls, path: str) -> "Job":
        with open(path, "rb") as f:
            return cls(**tomllib.load(f))

    def to_dict(self) -> dict:
        return asdict(self)
