"""Local-only BF16/NF4 QLoRA with a restricted answer vocabulary."""
from pathlib import Path
import math
import random

import torch
from torch.nn import functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from .fetch_qwen import ROOT

PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"]


def load_base(directory=ROOT):
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        directory, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True)
    base.config.use_cache = False
    base.requires_grad_(False)
    if not base.is_loaded_in_4bit or any(p.device.type != "cuda" for p in base.parameters()):
        raise RuntimeError("Expected 4-bit model entirely on GPU")
    return base


def attach(base, adapter: Path | None = None, train=True):
    if adapter is None:
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=PROJECTIONS,
                         bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
    else:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=train, local_files_only=True)
    if train:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        if not any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("No trainable parameters")
        if any("lora_" not in k for k, p in model.named_parameters() if p.requires_grad):
            raise RuntimeError("Unexpected unfrozen weight")
    else:
        model.eval()
    return model


def save(model, directory):
    model.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False)


def batches(rows, budget, max_rows):
    """Emit contiguous microbatches within a length-sorted optimizer batch."""
    chunk, longest = [], 0
    for row in rows:
        n = len(row.ids)
        if chunk and (len(chunk) >= max_rows or max(longest, n) * (len(chunk) + 1) > budget):
            yield chunk
            chunk, longest = [], 0
        chunk.append(row)
        longest = max(longest, n)
    if chunk:
        yield chunk


def epoch(rows, seed, size=16):
    rng = random.Random(seed)
    ordered = list(rows)
    rng.shuffle(ordered)
    ordered.sort(key=lambda r: len(r.ids))
    groups = [ordered[i:i+size] for i in range(0, len(ordered), size)]
    rng.shuffle(groups)
    return groups


def choice_logits(model, prompts, labels, pad):
    """Right padding is in the causal future. Score only the last real position."""
    seqs = [row.ids for row in prompts]
    width = max(map(len, seqs))
    ids = torch.tensor([s + [pad] * (width-len(s)) for s in seqs], device="cuda")
    last = torch.tensor([len(s)-1 for s in seqs], device="cuda")
    valid = torch.tensor([1 + len(p.options) for p in prompts], device="cuda")
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
        last_hidden = hidden[torch.arange(len(seqs), device="cuda"), last]
        heads = base.lm_head.weight.index_select(0, labels)
        output = F.linear(last_hidden, heads).float()
    mask = torch.arange(labels.numel(), device="cuda")[None, :] >= valid[:, None]
    return output.masked_fill(mask, -torch.inf)


def optimizer_for(model, total):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01, fused=True)
    warm = math.ceil(total * .05)

    def scale(step):
        if step < warm:
            return (step+1)/warm
        return (total-step)/max(1, total-warm)

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale)


def update(model, group, targets, labels, pad, opt, scheduler, budget, micro):
    opt.zero_grad(set_to_none=True)
    loss = torch.zeros((), device="cuda")
    for chunk in batches(group, budget, micro):
        output = choice_logits(model, chunk, labels, pad)
        y = torch.tensor([targets[p.index] for p in chunk], device="cuda")
        partial = F.cross_entropy(output, y, reduction="sum") / len(group)
        partial.backward()
        loss += partial.detach()
    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1., error_if_nonfinite=True)
    if norm.item() == 0. or not torch.isfinite(loss):
        raise FloatingPointError("Invalid gradients or loss")
    opt.step()
    scheduler.step()
    return loss.item(), norm.item()


@torch.inference_mode()
def score(model, rows, labels, pad, budget):
    model.eval()
    ordered = sorted(rows, key=lambda p: len(p.ids))
    all_margins = {}
    for chunk in batches(ordered, budget, 32):
        logits = choice_logits(model, chunk, labels, pad)
        margins = (logits[:, 1:] - logits[:, :1]).cpu().tolist()
        for row, values in zip(chunk, margins, strict=True):
            scores = {v: values[i] for i, v in enumerate(row.options)}
            if any(not math.isfinite(m) for m in scores.values()):
                raise FloatingPointError("Non-finite score")
            all_margins[row.index] = dict(sorted(scores.items()))
    return all_margins
