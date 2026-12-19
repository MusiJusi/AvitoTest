"""Hardware and correctness test with a random Qwen replica. No quality metrics."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import gc
import tempfile
from pathlib import Path
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, set_seed

from .fetch_qwen import ROOT
from .qmodel import attach, choice_logits, load_base, optimizer_for, save, update
from .qdata import OUT, Formatter, tokenizer
from .qprompt import Prompt


def build_random(path, tiny):
    cfg = AutoConfig.from_pretrained(ROOT, local_files_only=True)
    if tiny:
        cfg.num_hidden_layers = 2
        cfg.layer_types = ["full_attention"] * 2
        cfg.hidden_size, cfg.intermediate_size = 512, 1024
        cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
    with torch.device("cpu"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    print("Random replica", sum(p.numel() for p in model.parameters()))
    model.save_pretrained(path, max_shard_size="4GB")


def probe(path, tiny):
    fmt = Formatter(tokenizer(), 1024)
    labels = torch.tensor(fmt.labels, device="cuda")
    pad = fmt.tokenizer.pad_token_id
    model = attach(load_base(path))
    opt, scheduler = optimizer_for(model, 12)
    lengths = [96, 123, 241, 411, 1008, 1024, 267, 290]
    rows = [Prompt(i, [50+i] * n, ("x", "y") if i % 2 else ("x",), False, 0)
            for i, n in enumerate(lengths)]
    targets = {p.index: p.index % 2 for p in rows}

    @torch.no_grad()
    def check(m):
        m.eval()
        return choice_logits(m, rows[:2], labels, pad)

    before = check(model)
    with torch.no_grad():
        raw = model(input_ids=torch.tensor([rows[0].ids], device="cuda"),
                    logits_to_keep=1).logits[0, 0, labels[:2]]
        torch.testing.assert_close(before[0, :2], raw.float(), atol=.125, rtol=.03)
        if not torch.isneginf(before[0, 2:]).all():
            raise ValueError("Invalid answer mask")
    model.train()
    for budget in ([1024] if tiny else [1024, 2048, 4096]):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(2):
            loss, norm = update(model, rows, targets, labels, pad, opt, scheduler, budget, 16)
        seconds = time.perf_counter() - start
        print("budget", budget, "loss", loss, "norm", norm, "seconds", round(seconds, 3),
              "MiB alloc/reserved", torch.cuda.max_memory_allocated()//2**20,
              torch.cuda.max_memory_reserved()//2**20)
    after = check(model)
    if torch.equal(after, before):
        raise ValueError("No learning signal")
    save(model, path / "adapter")
    del model, opt, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    restored = attach(load_base(path), path / "adapter", train=False)
    torch.testing.assert_close(check(restored), after, atol=0, rtol=0)
    print("Exact logit replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    set_seed(42)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        path = Path(directory)
        build_random(path, args.tiny)
        probe(path, args.tiny)
