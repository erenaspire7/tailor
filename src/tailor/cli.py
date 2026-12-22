import argparse

from . import join
from .job import Job
from .machine import Local, Machine, MachineError
from .predict import estimate

GB = 1e9


def check(m: Machine, job: Job, depths: tuple[int, int], verify: bool) -> int:
    args = job.to_dict()
    samples = []
    # Twice, alternating, so that a machine busy with something else shows up as a range.
    for n in depths * 2:
        s = m.call("probe", job=args, layers=n)
        if not s["fits"]:
            print(f"Doesn't fit: even {n} of the model's layers ran out of memory.")
            return 1
        print(f"  {n} layers: {s['peak_bytes'] / GB:.2f} GB, {s['step_s']:.3f}s per step")
        samples.append(s)
    e, again = estimate(*samples[:2]), estimate(*samples[2:])
    fast, slow = sorted((e.step_s, again.step_s))
    print(f"Predicted, all {e.total_layers} layers: {e.peak_bytes / GB:.2f} GB in use, up to "
          f"{e.safe_bytes / GB:.2f} GB needed, of {e.limit_bytes / GB:.2f} GB. {fast:.2f} to {slow:.2f}s per step")
    print(f"Verdict: {e.verdict}." + ("" if e.verdict == "fits" else
          f" This machine could safely hold {e.layers_that_fit} of {e.total_layers} layers."))
    if verify:
        r = m.call("probe", job=args)
        if not r["fits"]:
            print("Measured: ran out of memory.")
        else:
            off = lambda p, q: f"{(p / q - 1) * 100:+.1f}%"
            print(f"Measured: {r['peak_bytes'] / GB:.2f} GB in use (prediction {off(e.peak_bytes, r['peak_bytes'])}), "
                  f"{r['step_s']:.3f}s per step (prediction {off(fast, r['step_s'])} to {off(slow, r['step_s'])})")
    return 0 if e.verdict == "fits" else 1


def show(m: Machine) -> None:
    for k, v in m.call("profile").items():
        print(f"{k:12} {v}")


def host(a) -> None:
    with join.Host(a.port) as h:
        print(f"On the other machine, run:\n\n  tailor join {h.code}\n", flush=True)
        m = h.accept()
    with m:
        print("Joined:")
        show(m)
        link = m.link()
        print(f"{'link':12} {link['round_trip_s'] * 1000:.1f} ms round trip, "
              f"{link['send_bps'] / 1e6:.0f} MB/s there, {link['receive_bps'] / 1e6:.0f} MB/s back")
        if a.job:
            job = Job.load(a.job)
            print("\nThis machine:")
            with Local() as here:
                check(here, job, tuple(a.depths), a.verify)
            print("\nJoined machine:")
            check(m, job, tuple(a.depths), a.verify)


def join_host(a) -> int:
    if a.host:
        name, _, port = a.host.partition(":")
        places = [(name, int(port or join.PORT))]
    else:
        print("Looking for a host on this network...", flush=True)
        places = join.find()
        if not places:
            print("Found none. Is `tailor host` running? You can also name it: --host other-mac.local")
            return 1
    for place in places:
        try:
            sock = join.connect(a.code, *place)
        except OSError:
            continue
        print("Joined. The host can now measure or train here. Ctrl-C to leave.", flush=True)
        join.work(sock, *place)
        print("The host has finished.")
        return 0
    print("Couldn't join. Check the code (each works once) and that the host is still waiting.")
    return 1


def train(a) -> int:
    import contextlib
    import dataclasses
    import json
    import os

    from . import near, plan, remote, stage

    job = Job.load(a.job)
    overrides = {k: v for k, v in (("wire", a.wire), ("micro_batches", a.micro_batches)) if v is not None}
    job = dataclasses.replace(job, **overrides)
    fars = a.far or ["modal:L4"]
    kinds = [f.partition(":") for f in fars]
    bad = [f for f, (k, _, _) in zip(fars, kinds) if k not in ("modal", "local", "join")]
    if bad:
        print(f"Unknown --far {bad[0]!r}: use modal:<gpu>, local[:<device>] or join")
        return 2
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    log = lambda m: print(m, flush=True)
    try:
        with contextlib.ExitStack() as stack:
            links = [None] * len(fars)
            # Machines joining from this network first: someone is waiting at each.
            joins = [k for k, (kind, _, _) in enumerate(kinds) if kind == "join"]
            if joins:
                host = stack.enter_context(join.Host(a.port))
                for n, k in enumerate(joins, 1):
                    print(f"Machine {k + 1} of {len(fars)}: on it, run\n\n  tailor join {host.code}\n", flush=True)
                    links[k] = host.accept_worker()
                    print(f"  joined ({n} of {len(joins)})", flush=True)
                host.close()  # stop listening as soon as everyone is in
            for k, (kind, _, opt) in enumerate(kinds):
                if kind == "local":
                    links[k] = stack.enter_context(remote.local(opt or None))
            clouds = [k for k, (kind, _, _) in enumerate(kinds) if kind == "modal"]
            if clouds:
                ports = stack.enter_context(remote.modal([kinds[k][2] or "L4" for k in clouds], a.minutes))
                for k, port in zip(clouds, ports):
                    links[k] = port
            result = near.train(job, links, a.minutes, log=log, layers=layers, checkpoint_every=a.checkpoint_every)
    except plan.DoesntFit as e:
        print(f"Doesn't fit: {e}. Nothing was trained.")
        return 1
    except (near.FarError, stage.UnsupportedModel, ValueError, OSError) as e:
        print(f"Stopped: {e}")
        return 1
    os.makedirs(result["adapter"], exist_ok=True)
    with open(os.path.join(result["adapter"], "tailor-run.json"), "w") as f:
        json.dump(result, f, indent=1)
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="tailor")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profile", help="what this machine is and what works on it")
    c = sub.add_parser("check", help="will this job fit here, and how fast would it be?")
    c.add_argument("job")
    h = sub.add_parser("host", help="let another machine join, and measure it")
    h.add_argument("job", nargs="?", help="also check this job on both machines")
    h.add_argument("--port", type=int, default=join.PORT)
    for s in (c, h):
        s.add_argument("--depths", type=int, nargs=2, default=(2, 6), metavar=("A", "B"))
        s.add_argument("--verify", action="store_true", help="also run the full model and compare")
    j = sub.add_parser("join", help="lend this machine to a host")
    j.add_argument("code")
    j.add_argument("--host", help="name or address, if it can't be found automatically")
    t = sub.add_parser("train", help="train a job split across this machine and others")
    t.add_argument("job")
    t.add_argument("--far", action="append", metavar="MACHINE",
                   help="the next machine in the chain; give it once per machine, in order. "
                        "modal:<gpu> (default: one modal:L4), local[:<device>], or join (prints a code to run "
                        "`tailor join` with on a machine on this network)")
    t.add_argument("--minutes", type=float, default=40, help="stop training after this long (default 40)")
    t.add_argument("--layers", help="how many layers each machine gets, this one first, e.g. 8,12,16; "
                                    "instead of the planner's choice")
    t.add_argument("--wire", choices=["exact", "fp8"], help="override the job's wire setting")
    t.add_argument("--micro-batches", type=int, help="override the job's micro_batches")
    t.add_argument("--port", type=int, default=join.PORT, help="where machines join, for --far join")
    t.add_argument("--checkpoint-every", type=int, default=10, metavar="STEPS",
                   help="steps between checkpoints (default 10); losing a machine repeats at most this many")
    a = p.parse_args()
    try:
        if a.cmd == "join":
            raise SystemExit(join_host(a))
        if a.cmd == "train":
            raise SystemExit(train(a))
        if a.cmd == "host":
            return host(a)
        with Local() as m:
            if a.cmd == "profile":
                show(m)
            else:
                raise SystemExit(check(m, Job.load(a.job), tuple(a.depths), a.verify))
    except MachineError as e:
        raise SystemExit(f"Stopped: {e}")
    except KeyboardInterrupt:
        raise SystemExit(130)
