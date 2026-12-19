"""Dialogue intent and verification of proposed strings, one encoder pass per window."""
from time import perf_counter

from .reader import backbone
from .data import NONE
from .dialogs import MASKED, Example, Segment
from .objectives import batch_groups, batch_inputs

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def shortlist(scores):
    """Deduplicate verbatim proposals. Do not feed the gold answer or scorer order."""
    names = ("AB-mix", "A-list", "B-list", "A-qa", "B-qa")
    texts = {text for h in names for text in sorted(scores[h], key=scores[h].get, reverse=True)[:2]}
    return sorted(texts)


def add_options(tok, example, texts):
    """Present identical options to every window. Each option retains its own endpoints."""
    if not texts:
        return Example(example.index, [])
    prefix = tok.ids("Варианты цены:")
    spans = []
    for value in texts:
        ids = tok.ids(" " + value)
        if not ids:
            raise ValueError("Empty option")
        start = 1 + len(prefix)
        prefix.extend(ids)
        spans.append((start, len(prefix), value))
        prefix.append(tok.eos)
    segments = [Segment(part.ids[:1] + prefix + part.ids[1:],
                        [MASKED]*len(prefix) + part.offsets, spans)
                for part in example.segments]
    return Example(example.index, segments)


class Specialist(nn.Module):
    def __init__(self, intent):
        super().__init__()
        self.intent = intent
        self.encoder = backbone("modern")
        width = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(width if intent else 2*width, 256),
                                  nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))

    def encode(self, ids, mask):
        return self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state

    def forward(self, inputs, group):
        ids, mask, _, pointers = inputs
        if self.training and ids.numel() > 6144:
            h = torch.cat([checkpoint(self.encode, x, m, use_reentrant=False)
                           for x, m in zip(ids.split(2), mask.split(2))])
        else:
            h = self.encode(ids, mask)
        if self.intent:
            x = h[:, 0]
        else:
            r, a, b = pointers.unbind(-1)
            x = torch.cat([h[r, a], h[r, b]], dim=-1)
        raw = self.head(x).flatten().float()
        return merge_windows(raw, group, self.intent)


def merge_windows(raw, group, intent):
    """Max over windows for each (chat, candidate). Never pool across chats."""
    counts = [1 if intent else len(e.segments[0].candidates) for e in group]
    widths = [len(e.segments) for e in group]
    indices = np.full((len(group), max(counts), max(widths)), -1, dtype=np.int64)
    k = 0
    for i, (n, w) in enumerate(zip(counts, widths)):
        indices[i, :n, :w] = np.arange(k, k+n*w).reshape(w, n).T
        k += n*w
    if k != len(raw):
        raise ValueError("Option order does not match model outputs")
    positions = torch.as_tensor(indices, device=raw.device)
    return raw[positions.clamp_min(0)].masked_fill(positions < 0, -1e4).max(dim=2).values


def objective(logits, chats, group, intent, hard=None):
    """Equal chat weights before mining. Missing gold strings are not NONE labels."""
    targets = [chats[e.index].target for e in group]
    if any(t is None for t in targets):
        raise ValueError("Training labels required")
    if intent:
        y = logits.new_tensor([t != NONE for t in targets])
        return F.binary_cross_entropy_with_logits(logits[:, 0], y)
    labels = np.zeros(tuple(logits.shape), dtype=np.float32)
    gold = []
    for i, (e, t) in enumerate(zip(group, targets)):
        texts = [s[2] for s in e.segments[0].candidates]
        if t in texts:
            pos = texts.index(t)
            labels[i, pos] = 1
            gold.append(pos + 1)
        else:
            gold.append(0 if t == NONE else -100)
    y = torch.as_tensor(labels, device=logits.device)
    active = logits > -1e4
    binary = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    binary = (binary*active).sum(1) / active.sum(1).clamp_min(1)
    scores = torch.cat([logits.new_zeros((len(group), 1)), logits], dim=1)
    rank = F.cross_entropy(scores, torch.tensor(gold, device=logits.device), reduction="none")
    weights = logits.new_tensor([2. if hard and e.index in hard else 1. for e in group])
    return ((rank + binary) * weights).sum() / weights.sum()


@torch.inference_mode()
def infer(model, examples, pad, chats):
    model.eval()
    out = {chats[e.index].chat_id: (-20. if model.intent else {}) for e in examples}
    for group in batch_groups(examples, 6144, 40):
        inputs = batch_inputs(group, pad, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values = model(inputs, group).cpu().tolist()
        for e, row in zip(group, values, strict=True):
            key = chats[e.index].chat_id
            if model.intent:
                out[key] = row[0]
            else:
                out[key] = {t: row[i] for i, (_, _, t) in enumerate(e.segments[0].candidates)}
    return out


def train_specialist(chats, train, holdout, pad, cfg, hard=None):
    start = perf_counter()
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg["seed"])
    intent = cfg["name"] == "intent"
    model = Specialist(intent).cuda()
    epochs = [batch_groups(train, 6144, 40, rng) for _ in range(cfg["epochs"])]
    total = sum(map(len, epochs))
    warmup = round(.08 * total)
    optim = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 2.2e-5},
                               {"params": model.head.parameters(), "lr": 1.1e-4}],
                              weight_decay=.01, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda k: min((k+1)/max(1, warmup), (total-k)/max(1, total-warmup)))
    history = []
    for epoch, groups in enumerate(epochs, 1):
        model.train()
        losses = []
        for j, group in enumerate(groups):
            inputs = batch_inputs(group, pad, "cuda")
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs, group)
                loss = objective(logits, chats, group, intent, hard)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            schedule.step()
            losses.append(loss.detach())
            if j % 200 == 0:
                print(cfg["name"], cfg["job"], epoch, j, len(groups), round(loss.item(), 4),
                      round(perf_counter()-start, 1), flush=True)
        record = dict(seconds=round(perf_counter()-start, 1),
                      peak_mib=torch.cuda.max_memory_allocated()//2**20,
                      loss=round(torch.stack(losses).mean().item(), 6))
        print(cfg["name"], cfg["job"], epoch, record, flush=True)
        history.append(record)
    return history, infer(model, holdout, pad, chats)
