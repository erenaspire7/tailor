"""One slice of a model: a run of its layers, loaded on their own.

The first slice also holds the token embeddings; the last also holds the final
norm and the output layer. Only a slice's own weights are read from disk, so a
machine never needs memory for the whole model.

Works for decoder models laid out like Llama: embeddings, a list of layers, a
final norm and an output layer, with nothing applied to the hidden states
between them. Families checked against the whole model are listed in FAMILIES.
"""
import copy
import hashlib
import json
import os

from . import device as _device  # noqa: F401  (sets the MPS limits before torch loads)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

# Others may work, but some change the hidden states between layers or scale the
# embeddings inside the model (Gemma does both), which a split would get wrong.
FAMILIES = {"llama", "mistral", "qwen2", "qwen3"}


class UnsupportedModel(Exception):
    pass


def model_dir(name: str, files: list[str] | None = None) -> str:
    """A local folder holding the config, and the named weight files if given."""
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download

    return snapshot_download(name, allow_patterns=["*.json"] + (files or []))


def config_of(name: str):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_dir(name))
    if config.model_type not in FAMILIES:
        raise UnsupportedModel(f"{config.model_type} models aren't supported yet (supported: {sorted(FAMILIES)})")
    return config


class Stage(nn.Module):
    """Layers [lo, hi) of the model. Takes token ids (first slice) or hidden
    states; returns hidden states, or logits (last slice)."""

    def __init__(self, config, lo: int, hi: int, first: bool | None = None, last: bool | None = None):
        super().__init__()
        from transformers import AutoModelForCausalLM

        total = config.num_hidden_layers
        if not 0 <= lo <= hi <= total:
            raise ValueError(f"layers {lo}-{hi} of {total}")
        self.lo, self.hi, self.total = lo, hi, total
        # Said outright when a slice has no layers: [0, 0) is first, and the next [0, n) isn't.
        self.first = lo == 0 if first is None else first
        self.last = hi == total if last is None else last
        if (self.first and lo) or (self.last and hi != total):
            raise ValueError("only a slice starting at layer 0 can be first, or ending at the last layer last")
        sub = copy.deepcopy(config)
        sub.num_hidden_layers = hi - lo
        if getattr(sub, "layer_types", None):
            sub.layer_types = list(config.layer_types[lo:hi])
        sub.use_cache = False
        sub._attn_implementation = "sdpa"
        with torch.device("meta"):
            full = AutoModelForCausalLM.from_config(sub)
        self.body = full.model  # embeddings, layers, norm, rotary embedding
        if not self.first:
            self.body.embed_tokens = None
        if not self.last:
            self.body.norm = nn.Identity()
        self.lm_head = full.lm_head if self.last else None
        self.config = sub

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.first:
            h = self.body(input_ids=x, attention_mask=mask).last_hidden_state
        else:
            h = self.body(inputs_embeds=x, attention_mask=mask).last_hidden_state
        return self.lm_head(h) if self.last else h

    def source_key(self, key: str, tied: bool) -> str:
        """Where a weight of this slice is stored in the model's files."""
        if key.startswith("body.layers."):
            i, rest = key[len("body.layers."):].split(".", 1)
            return f"model.layers.{int(i) + self.lo}.{rest}"
        if key.startswith("body."):
            return "model." + key[len("body."):]
        if key == "lm_head.weight" and tied:
            return "model.embed_tokens.weight"
        return key


def _finish(stage: Stage, dev: str) -> None:
    """Buffers that aren't stored weights (rotary frequencies) are computed from the config."""
    stored = set(stage.state_dict())
    for name, _ in stage.named_buffers():
        if name not in stored and not name.startswith("body.rotary_emb."):
            raise UnsupportedModel(f"don't know how to rebuild {name}")
    stage.body.rotary_emb = type(stage.body.rotary_emb)(stage.config).to(dev)


def weight_files(name: str, lo: int, hi: int, first: bool | None = None, last: bool | None = None) -> list[str]:
    """Which of the model's weight files a slice needs."""
    root = model_dir(name)
    index = os.path.join(root, "model.safetensors.index.json")
    if not os.path.exists(index):
        return ["model.safetensors"]
    config = config_of(name)
    probe = Stage(config, lo, hi, first, last)
    where = json.load(open(index))["weight_map"]
    tied = config.tie_word_embeddings
    return sorted({where[probe.source_key(k, tied)] for k in probe.state_dict()})


def build(name: str, lo: int, hi: int, dev: str, dtype=torch.bfloat16, *, first: bool | None = None,
          last: bool | None = None, random: bool = False,
          lora_rank: int = 16, lora_targets=("q_proj", "v_proj"), seed: int = 0,
          checkpointing: bool = False) -> Stage:
    """Layers [lo, hi) with fresh LoRA adapters. random=True skips reading weights
    (for measuring memory and speed, where only shapes matter)."""
    from peft import LoraConfig, inject_adapter_in_model

    config = config_of(name)
    stage = Stage(config, lo, hi, first, last).to(dtype)
    stage.to_empty(device=dev)
    if random:
        with torch.no_grad():
            for p in stage.parameters():
                p.normal_(0, 0.02)
    else:
        from safetensors import safe_open

        files = weight_files(name, lo, hi, first, last)
        root = model_dir(name, files)
        index = os.path.join(root, "model.safetensors.index.json")
        where = json.load(open(index))["weight_map"] if os.path.exists(index) else None
        tied = config.tie_word_embeddings
        by_file = {}
        for key in stage.state_dict():
            src = stage.source_key(key, tied)
            by_file.setdefault(where[src] if where else "model.safetensors", []).append((key, src))
        params = dict(stage.named_parameters())
        with torch.no_grad():
            for file, pairs in by_file.items():
                with safe_open(os.path.join(root, file), framework="pt", device="cpu") as f:
                    for key, src in pairs:
                        params[key].copy_(f.get_tensor(src))
    _finish(stage, dev)

    stage.requires_grad_(False)
    if hi > lo:  # a slice with no layers has nothing to adapt
        inject_adapter_in_model(LoraConfig(r=lora_rank, target_modules=list(lora_targets)), stage)
        _seed_lora(stage, seed)
    for n, p in stage.named_parameters():
        p.requires_grad_("lora_" in n)
    if checkpointing:
        stage.body.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    return stage


def _seed_lora(stage: Stage, seed: int) -> None:
    """Each layer's adapters start from values set by the seed and the layer's place in
    the whole model, so the same job trains the same adapter however it's split.
    PEFT's own start (B zero; A uniform within 1/sqrt(inputs)), drawn per layer."""
    with torch.no_grad():
        for n, p in stage.named_parameters():
            if "lora_A" not in n:
                continue
            i, rest = n[len("body.layers."):].split(".", 1)
            key = f"{seed}/{int(i) + stage.lo}/{rest}"
            g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
            bound = p.shape[1] ** -0.5
            p.copy_((torch.rand(p.shape, generator=g, dtype=torch.float32) * 2 - 1) * bound)


def trainable(stage: Stage) -> list[torch.Tensor]:
    return [p for p in stage.parameters() if p.requires_grad]


def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Mean loss over the predicted tokens, as transformers computes it; and how many there were."""
    target = labels[:, 1:].reshape(-1)
    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), target, ignore_index=-100)
    return loss, int((target != -100).sum())


def adapter(stage: Stage) -> dict[str, torch.Tensor]:
    """This slice's LoRA weights, named as in a PEFT adapter file for the whole model."""
    out = {}
    for n, p in stage.named_parameters():
        if "lora_" not in n:
            continue
        i, rest = n[len("body.layers."):].split(".", 1)
        out[f"base_model.model.model.layers.{int(i) + stage.lo}.{rest.replace('.default', '')}"] = p.detach().cpu()
    return out


def _abs_names(stage: Stage):
    """(name in the whole model, parameter) for each LoRA weight, as in `adapter`."""
    for n, p in stage.named_parameters():
        if "lora_" in n:
            i, rest = n[len("body.layers."):].split(".", 1)
            yield f"base_model.model.model.layers.{int(i) + stage.lo}.{rest.replace('.default', '')}", p


def state(stage: Stage, opt) -> dict[str, torch.Tensor]:
    """This slice's training state: LoRA weights and AdamW's moments and step count,
    named by their place in the whole model, so another split can pick them up."""
    out = {}
    for name, p in _abs_names(stage):
        out[name] = p.detach().cpu().clone()
        st = opt.state.get(p, {}) if opt else {}
        for k in ("exp_avg", "exp_avg_sq", "step"):
            if k in st:
                out[f"{name}|{k}"] = st[k].detach().cpu().clone().reshape(st[k].shape)
    return out


def restore(stage: Stage, opt, saved: dict[str, torch.Tensor]) -> None:
    """Take up a state saved by `state`, from any split. Layers it doesn't cover keep
    their fresh start (which is what they'd have had at step 0)."""
    with torch.no_grad():
        for name, p in _abs_names(stage):
            if name not in saved:
                continue
            p.copy_(saved[name].to(p.device, p.dtype))
            if opt and f"{name}|step" in saved:
                opt.state[p] = {"step": saved[f"{name}|step"].clone(),
                                "exp_avg": saved[f"{name}|exp_avg"].to(p.device, p.dtype),
                                "exp_avg_sq": saved[f"{name}|exp_avg_sq"].to(p.device, p.dtype)}


def save_adapter(path: str, tensors: dict, model: str, lora_rank: int, lora_targets) -> None:
    """A standard PEFT adapter folder, loadable with PeftModel.from_pretrained."""
    from peft import LoraConfig
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    LoraConfig(r=lora_rank, target_modules=list(lora_targets), task_type="CAUSAL_LM",
               base_model_name_or_path=model).save_pretrained(path)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(path, "adapter_model.safetensors"))
