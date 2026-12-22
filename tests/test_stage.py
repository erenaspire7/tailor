"""Slices chained together must match the whole model, for every supported family."""
import pytest
import torch

from tailor import stage

FAMILIES = {
    "llama": "LlamaConfig",
    "mistral": "MistralConfig",
    "qwen2": "Qwen2Config",
    "qwen3": "Qwen3Config",
}


def tiny(tmp_path, family: str, tied: bool = False) -> str:
    """A small random model saved to disk the way Hugging Face stores real ones."""
    import transformers
    from transformers import AutoModelForCausalLM

    cfg = getattr(transformers, FAMILIES[family])(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=5, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=tied, head_dim=16)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    path = str(tmp_path / family)
    model.save_pretrained(path, max_shard_size="40KB")  # several files, as large models have
    return path


def batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 128, (2, 12), generator=g)
    mask = torch.ones_like(ids)
    mask[1, 8:] = 0  # padding, so the attention mask matters
    labels = ids.masked_fill(mask == 0, -100)
    return ids, mask, labels


def whole_with_lora(path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa")
    return get_peft_model(m, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))


def chained(parts, ids, mask, labels):
    """What happens across machines: each hands the next its output, detached."""
    outs, x = [], ids
    for p in parts:
        y = p(x, mask)
        outs.append((x, y))
        x = y.detach().requires_grad_(True) if not p.last else y
    loss, _ = stage.loss_fn(x, labels)
    loss.backward()
    for (x_in, y), nxt in zip(reversed(outs[:-1]), reversed([o[0] for o in outs[1:]])):
        if y.requires_grad:  # a slice of embeddings only has nothing to train
            y.backward(nxt.grad)
    return loss


@pytest.mark.parametrize("family", sorted(FAMILIES))
@pytest.mark.parametrize("cuts", [(2,), (0,), (5,), (1, 3)])
def test_slices_match_whole(tmp_path, family, cuts):
    path = tiny(tmp_path, family, tied=family == "qwen3")
    whole = whole_with_lora(path)
    edges = [0, *cuts, 5]
    n = len(edges) - 1
    parts = [stage.build(path, a, b, "cpu", torch.float32, lora_rank=4, seed=i, first=i == 0, last=i == n - 1)
             for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    # The same nonzero adapter values everywhere, so every adapter weight gets a gradient.
    torch.manual_seed(3)
    with torch.no_grad():
        for n, p in whole.named_parameters():
            if "lora_" in n:
                p.normal_(0, 0.1)
        theirs = {k: v for k, v in whole.named_parameters() if "lora_" in k}
        for part in parts:
            for k, v in stage.adapter(part).items():
                name = k.replace(".lora_A.", ".lora_A.default.").replace(".lora_B.", ".lora_B.default.")
                dict(part.named_parameters())[_local(name, part)].copy_(theirs[name])
    ids, mask, labels = batch()
    ref = whole(input_ids=ids, attention_mask=mask, labels=labels).loss
    ref.backward()
    loss = chained(parts, ids, mask, labels)
    assert loss.item() == pytest.approx(ref.item(), abs=1e-5)
    grads = {}
    for part in parts:
        for n, p in part.named_parameters():
            if p.requires_grad:
                grads[n, part.lo] = p.grad
    for n, p in whole.named_parameters():
        if "lora_" in n:
            i = int(n.split("layers.")[1].split(".")[0])
            part = next(q for q in parts if q.lo <= i < q.hi)
            mine = grads[f"body.layers.{i - part.lo}.{n.split(f'layers.{i}.')[1]}", part.lo]
            assert torch.allclose(mine, p.grad, atol=1e-6, rtol=1e-4), n


def _local(peft_name: str, part) -> str:
    """base_model.model.model.layers.3.self_attn... -> body.layers.(3 - lo).self_attn..."""
    rest = peft_name.split("model.layers.", 1)[1]
    i, tail = rest.split(".", 1)
    return f"body.layers.{int(i) - part.lo}.{tail}"


def test_slice_reads_only_its_files(tmp_path):
    path = tiny(tmp_path, "llama")
    first, last = stage.weight_files(path, 0, 1), stage.weight_files(path, 4, 5)
    every = stage.weight_files(path, 0, 5)
    assert set(first) < set(every) and set(last) < set(every)


def test_saved_adapter_loads_into_whole_model(tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    path = tiny(tmp_path, "qwen3", tied=True)
    parts = [stage.build(path, 0, 2, "cpu", torch.float32, lora_rank=4, seed=1),
             stage.build(path, 2, 5, "cpu", torch.float32, lora_rank=4, seed=2)]
    with torch.no_grad():
        for part in parts:
            for p in stage.trainable(part):
                p.normal_(0, 0.1)
    tensors = {**stage.adapter(parts[0]), **stage.adapter(parts[1])}
    out = str(tmp_path / "adapter")
    stage.save_adapter(out, tensors, path, 4, ["q_proj", "v_proj"])
    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa")
    whole = PeftModel.from_pretrained(base, out)
    ids, mask, labels = batch()
    with torch.no_grad():
        ref = whole(input_ids=ids, attention_mask=mask, labels=labels).loss
        h = parts[0](ids, mask)
        loss, _ = stage.loss_fn(parts[1](h, mask), labels)
    assert loss.item() == pytest.approx(ref.item(), abs=1e-5)


def test_unsupported_family(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    path = str(tmp_path / "gpt2")
    GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=64)).save_pretrained(path)
    with pytest.raises(stage.UnsupportedModel):
        stage.build(path, 0, 1, "cpu", torch.float32)
