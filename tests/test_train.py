"""The whole of `tailor train`, with the far half as a second process on the CPU."""
import json

import torch

from tailor import near, remote
from tailor.job import Job

from test_stage import tiny


def test_trains_split_and_saves_an_adapter_the_whole_model_can_use(tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    path = tiny(tmp_path, "qwen3", tied=True)
    # A word-level tokenizer over the tiny model's 128 ids.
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
            start = int(torch.randint(0, 100, (1,), generator=g))
            f.write(json.dumps({"q": f"w{start}", "a": " ".join(f"w{start + k}" for k in range(1, 8))}) + "\n")

    out = str(tmp_path / "adapter")
    job = Job(model=path, seq_len=12, batch=4, dtype="float32", lora_rank=4, data=str(rows),
              template="{q} {a}", eval_examples=8, lr=5e-3, epochs=3, out=out, checkpointing=True)
    with remote.local("cpu") as port:
        r = near.train(job, [port], device="cpu", log=lambda m: None)
    assert r["steps"] == 3 * 8 and sum(r["layers"]) == r["total_layers"]
    assert r["final_eval_loss"] < r["start_eval_loss"]

    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    whole = PeftModel.from_pretrained(base, out)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        changed = whole(input_ids=ids).logits
        with whole.disable_adapter():
            plain = whole(input_ids=ids).logits
    assert not torch.allclose(changed, plain)  # the adapter learned something and loads
