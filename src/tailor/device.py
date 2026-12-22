"""The few places where Apple, NVIDIA and plain CPUs differ."""
import os
import platform
import resource
import sys

# By default PyTorch lets a Mac go far past the recommended limit and swap, which
# looks like a hang. Fail at the limit instead. Must be set before importing torch.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.9")

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402


def pick() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def empty_cache(device: str) -> None:
    """Give memory that's no longer used back, before loading something else."""
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def limit_bytes(device: str) -> int:
    """The most this process could use if nothing else wanted memory."""
    if device == "cuda":
        return torch.cuda.mem_get_info()[1]
    if device == "mps":
        return torch.mps.recommended_max_memory()
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


class Peak(TorchDispatchMode):
    """Most memory in use at once while active.

    MPS keeps no peak counter, and what it has reserved is mostly cache, which
    hides the cost of a layer. So read what's in use after every operation.
    That slows things down: don't time a step measured this way.
    """

    def __init__(self, device: str):
        super().__init__()
        self.device = device
        self.bytes = 0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if self.device == "mps":
            self.bytes = max(self.bytes, torch.mps.current_allocated_memory())
        return result

    def read(self) -> int:
        if self.device == "cuda":
            return torch.cuda.max_memory_allocated()
        if self.device == "mps":
            return self.bytes
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024


def reserved_bytes(device: str) -> int:
    """In use plus PyTorch's cache."""
    if device == "cuda":
        return torch.cuda.max_memory_reserved()
    return torch.mps.driver_allocated_memory() if device == "mps" else 0


def is_out_of_memory(e: BaseException) -> bool:
    return isinstance(e, (torch.OutOfMemoryError, MemoryError)) or "out of memory" in str(e).lower()


def _works(f) -> bool:
    try:
        f()
        return True
    except Exception:
        return False


def features(device: str) -> dict[str, bool]:
    """Found by trying each one, not by looking up the hardware."""

    def matmul(dtype):
        x = torch.ones(8, 8, device=device, dtype=dtype, requires_grad=True)
        (x @ x).sum().backward()

    def four_bit():
        import bitsandbytes as bnb

        layer = bnb.nn.Linear4bit(8, 8, bias=False, compute_dtype=torch.float16).to(device)
        x = torch.ones(1, 8, device=device, dtype=torch.float16, requires_grad=True)
        layer(x).sum().backward()

    return {
        "float16": _works(lambda: matmul(torch.float16)),
        "bfloat16": _works(lambda: matmul(torch.bfloat16)),
        "4bit": _works(four_bit),
    }


def profile() -> dict:
    device = pick()
    return {
        "host": platform.node(),
        "system": f"{platform.system()} {platform.machine()}",
        "device": device,
        "name": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
        "limit_bytes": limit_bytes(device),
        "torch": torch.__version__,
        "features": features(device),
    }
