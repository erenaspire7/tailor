"""Phase 4: machines that go. A run that loses a machine part-way carries on with
the rest, and ends with the same adapter as a run that lost nothing."""
import contextlib
import dataclasses
import signal
import subprocess
import sys

import pytest
import torch

from tailor import near, plan, remote

from test_chain import adapter, job_for, same
from test_speed import corpus
from test_stage import tiny


@contextlib.contextmanager
def workers(n):
    """Worker processes on this machine, so a test can kill them."""
    procs, ports = [], []
    for _ in range(n):
        port = remote.free_port()
        procs.append(subprocess.Popen([sys.executable, "-m", "tailor.worker", "--port", str(port),
                                       "--device", "cpu"], stdout=subprocess.DEVNULL))
        ports.append(port)
    try:
        yield ports, procs
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


def setup(tmp_path, family="qwen3"):
    path = tiny(tmp_path, family)  # 5 layers
    return path, corpus(tmp_path, path)


def job(tmp_path, path, rows, name):
    return dataclasses.replace(job_for(tmp_path, path, rows, name), max_steps=8, epochs=2)


def reference(tmp_path, path, rows):
    with workers(1) as (ports, _):
        return near.train(job(tmp_path, path, rows, "ref"), ports, device="cpu", log=lambda m: None,
                          layers=[1, 4], checkpoint_every=3)


def kill_at(procs, which, step, sig=signal.SIGKILL):
    def on_step(k):
        if k == step:
            procs[which].send_signal(sig)
    return on_step


@pytest.mark.parametrize("which", [0, 1], ids=["middle", "last"])
def test_losing_a_machine_ends_with_the_same_adapter(tmp_path, which):
    path, rows = setup(tmp_path)
    ref = reference(tmp_path, path, rows)
    log = []
    with workers(2) as (ports, procs):
        r = near.train(job(tmp_path, path, rows, "lossy"), ports, device="cpu", log=log.append,
                       layers=[1, 2, 2], checkpoint_every=3, on_step=kill_at(procs, which, 4))
    assert r["steps"] == 8 and len(r["recoveries"]) == 1
    assert r["recoveries"][0]["from_step"] == 3  # the checkpoint before the loss
    assert sum(r["layers"]) == 5 and len(r["layers"]) == 2  # this machine and the one left
    assert any(line.startswith("Lost") for line in log)
    same(adapter(r), adapter(ref))
    assert r["final_eval_loss"] == pytest.approx(ref["final_eval_loss"], abs=1e-5)
    assert r["losses"] == pytest.approx(ref["losses"], abs=1e-5)


def test_a_spare_takes_over(tmp_path):
    path, rows = setup(tmp_path, "llama")
    ref = reference(tmp_path, path, rows)
    with workers(2) as (ports, procs):
        # The middle machine gets no layers: it waits as a spare.
        r = near.train(job(tmp_path, path, rows, "spare"), ports, device="cpu", log=lambda m: None,
                       layers=[1, 0, 4], checkpoint_every=3, on_step=kill_at(procs, 1, 5))
    assert [m["used"] for m in r["machines"]] == [True, True, False]
    assert r["machines"][2]["lost"] and r["recoveries"][0]["from_step"] == 3
    same(adapter(r), adapter(ref))


def test_a_machine_that_stops_answering_is_given_up_on(tmp_path):
    path, rows = setup(tmp_path)
    ref = reference(tmp_path, path, rows)
    with workers(2) as (ports, procs):
        # Frozen, not gone: the connection stays open but nothing comes back.
        r = near.train(job(tmp_path, path, rows, "frozen"), ports, device="cpu", log=lambda m: None,
                       layers=[1, 2, 2], checkpoint_every=3, stall_s=5,
                       on_step=kill_at(procs, 0, 4, signal.SIGSTOP))
    assert "nothing came back" in r["recoveries"][0]["reason"]
    same(adapter(r), adapter(ref))


def test_when_the_rest_cant_hold_it_the_learning_so_far_is_kept(tmp_path, monkeypatch):
    path, rows = setup(tmp_path)
    real = plan.choose

    def tight(sides, total, m=1, hop_s=None):  # after the loss, pretend nothing fits
        if len(sides) < 3:
            raise plan.DoesntFit("too big for what's left")
        return real(sides, total, m, hop_s)

    monkeypatch.setattr(plan, "choose", tight)
    with workers(2) as (ports, procs), pytest.raises(plan.DoesntFit, match="after losing"):
        near.train(job(tmp_path, path, rows, "stuck"), ports, device="cpu", log=lambda m: None,
                   checkpoint_every=3, on_step=kill_at(procs, 0, 4))
    from safetensors.torch import load_file

    kept = load_file(tmp_path / "stuck-partial" / "adapter_model.safetensors")
    assert kept and all(torch.isfinite(v).all() for v in kept.values())


def test_losing_a_machine_mid_step_ignores_what_was_on_its_way(tmp_path):
    """The real run that found this: the last machine went in the middle of a step,
    while the one before it was still sending that step's answers."""
    path, rows = setup(tmp_path)
    ref = reference(tmp_path, path, rows)
    with workers(2) as (ports, procs):
        links = [near.connect(p) for p in ports]
        last, got = links[1], []
        real_recv = last.recv

        def recv():
            if len(got) == 4 * 4 + 2:  # step 5: two gradients through, then the machine goes
                last.shut()
                raise ConnectionError("unplugged")
            meta, ts = real_recv()
            if meta.get("op") == "bwd":
                got.append(1)
            return meta, ts

        last.recv = recv
        r = near.train(job(tmp_path, path, rows, "midstep"), links, device="cpu", log=lambda m: None,
                       layers=[1, 2, 2], checkpoint_every=3)
    assert len(r["recoveries"]) == 1 and r["recoveries"][0]["at_step"] == 4
    same(adapter(r), adapter(ref))
