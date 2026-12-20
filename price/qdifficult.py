"""One short continuation of Q1 on difficult train-only OOF decisions."""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from collections import Counter
from dataclasses import replace
from pathlib import Path
import random
import time

import torch
from transformers import set_seed

from .data import NONE, VERTICALS
from .oracle import gap, read_oof
from .qdata import describe, tokenizer
from .qmodel import attach, epoch, load_base, optimizer_for, save
from .qprompt import Formatter
from .qsubmission import adapter_info, read_json, sha
from .qtrain import hardware, memory, verify_weights, write_json
from .qfinal import memory_bounded_update
from .specialist import shortlist
from .strong import version


ROOT = Path("artifacts/stage8/difficult")
SEED = 127
LENGTH = 768
PER_CATEGORY = 600


def hard_examples(chats, ab, fmt):
    """Rank without access to labels. Each stratum contributes the same count."""
    rng = random.Random(SEED)
    examples, targets = [], {}
    for vertical in VERTICALS:
        idx = [i for i, c in enumerate(chats) if c.vertical == vertical]
        rng.shuffle(idx)
        idx.sort(key=lambda i: gap(ab[chats[i].chat_id]["AB-mix"]))
        for i in idx[:PER_CATEGORY]:
            c = chats[i]
            options = shortlist(ab[c.chat_id])
            rng.shuffle(options)
            row = fmt.build(i, replace(c, target=None), options)
            target = row.label(c.target)
            if target is not None and not row.invisible:
                targets[i] = target
                examples.append(row)
    return examples, targets


def fit():
    ROOT.mkdir(exist_ok=True, parents=True)
    verify_weights()
    set_seed(SEED)
    torch.set_num_threads(4)
    folder, info = adapter_info("choice")
    chats, folds, ab = read_oof(Path("."))
    fmt = Formatter(tokenizer(), LENGTH)
    examples, targets = hard_examples(chats, ab, fmt)
    groups = epoch(examples, SEED)
    print("Selected", describe(examples), "steps", len(groups),
          "positives", Counter(chats[i].vertical for i in targets if chats[i].target != NONE), flush=True)
    cfg = dict(seed=SEED, length=LENGTH, per_category=PER_CATEGORY, parent=info["weights"],
               dataset=version(Path(".")), environment=hardware(), budget=3072, lr=3e-5,
               examples=len(examples), code=sha(Path(__file__)))
    trained = ROOT / "trained.json"
    if trained.exists():
        if read_json(trained)["config"] != cfg:
            raise RuntimeError("Training configuration mismatch")
        return
    model = attach(load_base(), folder / "adapter")
    optimizer, scheduler = optimizer_for(model, len(groups))
    for param_group in optimizer.param_groups:
        param_group["lr"] *= .3
    scheduler.base_lrs = [lr * .3 for lr in scheduler.base_lrs]
    labels = torch.tensor(fmt.labels, device="cuda")
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step, group in enumerate(groups, 1):
        loss, norm = memory_bounded_update(model, group, targets, labels, fmt.tokenizer.pad_token_id,
                                           optimizer, scheduler, cfg["budget"], 16)
        if step == 1 or step % 5 == 0 or step == len(groups):
            elapsed = time.perf_counter() - start
            print(time.strftime("%H:%M:%S"), step, "/", len(groups), "loss", round(loss, 4),
                  "grad", round(norm, 3), "elapsed", round(elapsed),
                  "remaining_s", round(elapsed / step * (len(groups) - step)), memory(), flush=True)
        if step % 50 == 0 and step < len(groups):
            save(model, ROOT / f"step-{step}")
    save(model, ROOT / "adapter")
    write_json(trained, dict(config=cfg, steps=len(groups), seconds=time.perf_counter() - start,
                             peak=memory(), weights=sha(ROOT / "adapter/adapter_model.safetensors")))


if __name__ == "__main__":
    fit()
