"""Phase 3: a chain of more than two machines trains exactly what two do, and a
machine that joins over the network can be one of them."""
import threading

import pytest
import torch

from tailor import join, near, remote
from tailor.job import Job

from test_speed import corpus
from test_stage import tiny


def job_for(tmp_path, path, rows, name, **kw):
    return Job(model=path, seq_len=12, batch=8, dtype="float32", lora_rank=4, data=rows, template="{q} {a}",
               eval_examples=8, lr=5e-3, max_steps=3, out=str(tmp_path / name), checkpointing=False,
               micro_batches=4, **kw)


def adapter(r):
    from safetensors.torch import load_file

    return load_file(f"{r['adapter']}/adapter_model.safetensors")


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k


def test_three_and_four_machines_train_what_two_do(tmp_path):
    path = tiny(tmp_path, "qwen3")  # 5 layers
    rows = corpus(tmp_path, path)
    quiet = lambda m: None
    with remote.local("cpu") as p1:
        two = near.train(job_for(tmp_path, path, rows, "two"), [p1], device="cpu", log=quiet, layers=[1, 4])
    with remote.local("cpu") as p1, remote.local("cpu") as p2:
        three = near.train(job_for(tmp_path, path, rows, "three"), [p1, p2], device="cpu", log=quiet,
                           layers=[1, 2, 2])
    with remote.local("cpu") as p1, remote.local("cpu") as p2, remote.local("cpu") as p3:
        four = near.train(job_for(tmp_path, path, rows, "four", wire="exact"), [p1, p2, p3], device="cpu",
                          log=quiet, layers=[2, 1, 1, 1])
    assert [m["layers"] for m in three["machines"]] == [[0, 1], [1, 3], [3, 5]]
    same(adapter(two), adapter(three))
    same(adapter(two), adapter(four))
    for r in (three, four):
        assert r["final_eval_loss"] == pytest.approx(two["final_eval_loss"], abs=1e-5)
        assert r["losses"] == pytest.approx(two["losses"], abs=1e-5)
    assert two["final_eval_loss"] < two["start_eval_loss"]


def test_the_planner_splits_across_three_and_training_runs(tmp_path):
    path = tiny(tmp_path, "llama")
    rows = corpus(tmp_path, path)
    with remote.local("cpu") as p1, remote.local("cpu") as p2:
        r = near.train(job_for(tmp_path, path, rows, "planned", wire="fp8"), [p1, p2], device="cpu",
                       log=lambda m: None)
    assert sum(r["layers"]) == 5 and r["steps"] == 3
    assert r["final_eval_loss"] < r["start_eval_loss"]
    # Relayed in fp8 through every hop, still close to exact on the same split.
    with remote.local("cpu") as p1, remote.local("cpu") as p2:
        exact = near.train(job_for(tmp_path, path, rows, "exact"), [p1, p2], device="cpu",
                           log=lambda m: None, layers=r["layers"])
    assert r["final_eval_loss"] == pytest.approx(exact["final_eval_loss"], rel=0.02)


def test_a_joined_machine_is_part_of_the_chain(tmp_path):
    path = tiny(tmp_path, "mistral")
    rows = corpus(tmp_path, path)
    with join.Host(port=0, announce=False) as host:
        code, port = host.code, host.port
        lender = threading.Thread(target=lambda: join.work(join.connect(code, "127.0.0.1", port), "127.0.0.1",
                                                           port, device="cpu", log=lambda m: None), daemon=True)
        lender.start()
        joined = host.accept_worker()
    with remote.local("cpu") as p2:
        r = near.train(job_for(tmp_path, path, rows, "joined"), [joined, p2], device="cpu", log=lambda m: None,
                       layers=[1, 2, 2])
    with remote.local("cpu") as p1, remote.local("cpu") as p2:
        ref = near.train(job_for(tmp_path, path, rows, "ref"), [p1, p2], device="cpu", log=lambda m: None,
                         layers=[1, 2, 2])
    lender.join(10)
    assert not lender.is_alive()  # the joined machine went home when the run ended
    same(adapter(r), adapter(ref))


def test_a_second_connection_needs_the_secret(tmp_path):
    """Only the machine that joined can open the second connection."""
    import ssl

    with join.Host(port=0, announce=False) as host:
        got = {}
        t = threading.Thread(target=lambda: got.setdefault("r", _try(host.accept_worker, wait_s=2)), daemon=True)
        t.start()
        sock = join.connect(host.code, "127.0.0.1", host.port)
        assert sock.recv(1) == b"W"
        with pytest.raises(ssl.SSLError):
            join._connect(join._second_key(b"\0" * 32), "127.0.0.1", host.port)
        t.join(5)
        assert isinstance(got["r"], OSError)  # gave up waiting; nothing joined
        sock.close()


def _try(f, **kw):
    try:
        return f(**kw)
    except OSError as e:
        return e
