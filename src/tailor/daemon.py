"""Runs on every machine. One JSON request per line in, one answer per line out.

`serve` doesn't care what carries the lines: a local process or a joined machine.
It can only do what's in OPS, so a host can't run other commands here.
"""
import json
import os
import subprocess
import sys


def probe(**args) -> dict:
    p = subprocess.run(
        [sys.executable, "-m", "tailor.probe", json.dumps(args)], capture_output=True, text=True
    )
    if p.returncode < 0:  # killed by the system, which on Linux usually means memory
        return {"fits": False, "layers": args.get("layers"), "killed_by_signal": -p.returncode}
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-2000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def profile() -> dict:
    from . import device

    return device.profile()


def echo(data: str = "", reply: int = 0) -> str:
    """For timing the link in each direction."""
    return "x" * reply


OPS = {"profile": profile, "probe": probe, "echo": echo}


def serve(requests, answers) -> None:
    for line in requests:
        try:
            r = json.loads(line)
            answer = {"ok": True, "result": OPS[r["op"]](**r.get("args", {}))}
        except Exception as e:
            answer = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        answers.write(json.dumps(answer) + "\n")
        answers.flush()


def main() -> None:
    # Libraries print to stdout. Keep the real one for answers only.
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    serve(sys.stdin, out)


if __name__ == "__main__":
    main()
