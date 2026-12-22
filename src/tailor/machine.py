"""A machine, wherever it is. Subclasses connect; talking to it is always the same."""
import json
import statistics
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from typing import TextIO


class MachineError(RuntimeError):
    pass


class Machine(ABC):
    _to: TextIO
    _from: TextIO

    @abstractmethod
    def stop(self) -> None: ...

    def call(self, op: str, **args):
        try:
            self._to.write(json.dumps({"op": op, "args": args}) + "\n")
            self._to.flush()
            line = self._from.readline()
        except OSError:
            line = ""
        if not line:
            raise MachineError("the machine has gone")
        answer = json.loads(line)
        if not answer["ok"]:
            raise MachineError(answer["error"])
        return answer["result"]

    def link(self, size: int = 16_000_000) -> dict:
        """Round trip, and speed each way in bytes per second."""

        def timed(**args):
            t = time.perf_counter()
            self.call("echo", **args)
            return time.perf_counter() - t

        trip = statistics.median(timed() for _ in range(10))
        data = "x" * size
        return {
            "round_trip_s": trip,
            "send_bps": size / max(timed(data=data) - trip, 1e-9),
            "receive_bps": size / max(timed(reply=size) - trip, 1e-9),
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()


class Local(Machine):
    def __init__(self):
        self._p = subprocess.Popen(
            [sys.executable, "-m", "tailor.daemon"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self._to, self._from = self._p.stdin, self._p.stdout

    def stop(self) -> None:
        try:
            self._to.close()
        except OSError:
            pass  # it had already died
        self._p.wait(timeout=30)
        self._from.close()
