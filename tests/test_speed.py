"""Phase 2: micro-batches change nothing but speed; fp8 changes little; the link
can carry big messages both ways at once."""
import json
import socket
import threading

import torch

from tailor import near, remote, wire
from tailor.duplex import Duplex
from tailor.job import Job

from test_stage import tiny


def corpus(tmp_path, path):
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = [f"w{i}" for i in range(120)]
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words + ["<pad>", "<eos>", "<unk>"])},
                                    unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>",
                            unk_token="<unk>").save_pretrained(path)
    rows = tmp_path / "rows.jsonl"
    g = torch.Generator().manual_seed(0)
    with open(rows, "w") as f:
        for _ in range(40):
            s = int(torch.randint(0, 100, (1,), generator=g))
            n = int(torch.randint(2, 9, (1,), generator=g))  # different lengths, so token counts differ
            f.write(json.dumps({"q": f"w{s}", "a": " ".join(f"w{s + k}" for k in range(1, n))}) + "\n")
    return str(rows)


def r_total(path):
    from tailor import stage

    return stage.config_of(path).num_hidden_layers


def run(tmp_path, path, rows, name, **kw):
    from safetensors.torch import load_file

    out = str(tmp_path / name)
    job = Job(model=path, seq_len=12, batch=8, dtype="float32", lora_rank=4, data=rows, template="{q} {a}",
              eval_examples=8, lr=5e-3, max_steps=3, out=out, checkpointing=False, **kw)
    with remote.local("cpu") as port:
        r = near.train(job, [port], device="cpu", log=lambda m: None, layers=[2, r_total(path) - 2])
    return r, load_file(f"{out}/adapter_model.safetensors")


def test_micro_batches_give_the_same_training(tmp_path):
    path = tiny(tmp_path, "llama")
    rows = corpus(tmp_path, path)
    r1, a1 = run(tmp_path, path, rows, "one", micro_batches=1)
    r4, a4 = run(tmp_path, path, rows, "four", micro_batches=4)
    assert r4["micro_batches"] == 4
    for k in a1:
        assert torch.allclose(a1[k], a4[k], atol=1e-6), k
    assert abs(r1["final_eval_loss"] - r4["final_eval_loss"]) < 1e-5


def test_fp8_halves_the_bytes_and_stays_close(tmp_path):
    path = tiny(tmp_path, "qwen3")
    rows = corpus(tmp_path, path)
    exact, a = run(tmp_path, path, rows, "exact")
    fp8, b = run(tmp_path, path, rows, "fp8", wire="fp8")
    # float32 on the CPU: exact sends 4 bytes a value, fp8 one plus a small scale per token.
    assert fp8["per_step"]["mb"] < 0.4 * exact["per_step"]["mb"]
    assert abs(fp8["final_eval_loss"] - exact["final_eval_loss"]) < 0.02 * exact["final_eval_loss"]


def test_big_messages_both_ways_at_once():
    a, b = socket.socketpair()
    da, db = Duplex(a), Duplex(b)
    big = torch.arange(6_000_000, dtype=torch.int32)  # 24 MB each way, far beyond socket buffers
    got = {}
    t = threading.Thread(target=lambda: got.setdefault("b", db.recv()))
    t.start()
    da.send({"from": "a"}, {"x": big})
    db.send({"from": "b"}, {"x": big})
    got["a"] = da.recv()
    t.join(20)
    assert got["a"][0]["from"] == "b" and torch.equal(got["b"][1]["x"], big)
    da.close(), db.close()


def test_fp8_encoding_round_trip():
    x = torch.randn(3, 7, 32, dtype=torch.bfloat16)
    x[1, 2, 5] = 5000  # an outlier like real activations have
    enc = wire.encode("h", x, "fp8")
    a, b = socket.socketpair()
    wire.send(a, {}, enc)
    _, ts = wire.recv(b)
    y = ts["h"]
    assert y.dtype == torch.bfloat16 and y.shape == x.shape
    rel = ((y.float() - x.float()).abs() / x.float().abs().amax(-1, keepdim=True)).max()
    assert rel < 0.07  # each value within fp8's step of its row's largest
