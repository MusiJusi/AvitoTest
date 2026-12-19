"""Pilot extractive QA: score start and end tokens directly in buyer messages."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn

from .data import NONE, read_chats, training_subset
from .eda import table
from .models import FOLDS, SEED, fold_ids
from .neural import EPOCHS, batches, load_encoder, optimization
from .stage2 import HEADER, error_table, result
from .windows import CATEGORY, DEFAULT, LENGTH, render

MAX_ANSWER = 16


@dataclass
class Context:
    owner: int
    tokens: list
    # (message number, start character, exclusive stop), -1 for excluded tokens.
    positions: list
    target: tuple[int, int] = (0, 0)


def contexts(chats, directory):
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    prefix = {v: tokenizer.encode(name).ids for v, name in CATEGORY.items()}
    end = tokenizer.token_to_id("</s>")
    excluded = (-1, 0, 0)
    windows = []
    for i, chat in enumerate(chats):
        if not chat.buyer:
            continue
        text, base = render(chat)
        encoded = tokenizer.encode(text, add_special_tokens=False)
        idx, pos = 0, []
        for a, b in encoded.offsets:
            while idx+1 < len(base) and a >= base[idx+1]:
                idx += 1
            seller, raw = chat.messages[idx]
            if not seller and base[idx] <= a < b <= base[idx]+len(raw):
                pos.append((idx, a-base[idx], b-base[idx]))
            else:
                pos.append(excluded)
        title = prefix[chat.vertical]
        width = LENGTH - len(title) - 1
        ids = encoded.ids
        for start in range(0, len(ids), width-48):
            local = pos[start:start+width]
            if any(k >= 0 for k, _, _ in local):
                windows.append(Context(i, title + ids[start:start+width] + [end],
                                        [excluded] * len(title) + local + [excluded]))
            if start + width >= len(ids):
                break
    return windows, tokenizer.token_to_id("<pad>")


def align(chat, positions):
    """Last exact token-aligned occurrence. Never accept a substring inside a longer number."""
    y = chat.target
    if y == NONE:
        return 0, 0
    for a in reversed(range(len(positions))):
        msg, start, _ = positions[a]
        if msg < 0:
            continue
        text = chat.messages[msg][1]
        if not text.startswith(y, start):
            continue
        stop = start + len(y)
        if (start and text[start-1].isdigit() and y[0].isdigit()) or (
                stop < len(text) and text[stop].isdigit() and y[-1].isdigit()):
            continue
        for b in range(a, min(a+MAX_ANSWER, len(positions))):
            if positions[b][0] == msg and positions[b][2] == stop:
                return a, b
    return 0, 0


def training_windows(chats, windows, train):
    aligned = set()
    for w in windows:
        if train[w.owner]:
            w.target = align(chats[w.owner], w.positions)
            if w.target[0]:
                aligned.add(w.owner)
    return [w for w in windows if train[w.owner] and
            (chats[w.owner].target == NONE or w.owner in aligned)]


class Reader(nn.Module):
    def __init__(self, directory):
        super().__init__()
        self.encoder = load_encoder(directory)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(self.encoder.config.hidden_size, 2))

    def forward(self, tokens, allowed, pad):
        h = self.encoder(input_ids=tokens, attention_mask=tokens.ne(pad)).last_hidden_state
        return self.head(h).float().masked_fill(~allowed[:, :, None], -1e4)


def collate(group, pad):
    width = ((max(len(w.tokens) for w in group)+7)//8)*8
    tokens = np.full((len(group), width), pad, dtype=np.int64)
    mask = np.zeros_like(tokens, dtype=bool)
    for i, w in enumerate(group):
        tokens[i, :len(w.tokens)] = w.tokens
        mask[i, :len(w.tokens)] = [m >= 0 for m, _, _ in w.positions]
    mask[:, 0] = True
    return torch.as_tensor(tokens, device="cuda"), torch.as_tensor(mask, device="cuda"), pad


def decode(chat, positions, logits):
    """Search legal endpoints only. Compare the joint score with the null token."""
    allowed = np.array([p[0] for p in positions])
    starts = np.where(allowed >= 0)[0]
    ends = starts[:, None] + np.arange(MAX_ANSWER)
    ends = np.minimum(ends, len(positions)-1)
    scores = logits[starts, 0, None] + logits[ends, 1]
    scores[allowed[starts, None] != allowed[ends]] = -np.inf
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    m, start, _ = positions[starts[i]]
    stop = positions[ends[i, j]][2]
    return (scores[i, j] - logits[0].sum()) / 2, chat.messages[m][1][start:stop]


@torch.inference_mode()
def predict(model, chats, windows, pad):
    model.eval()
    best = np.full(len(chats), -np.inf)
    values = np.full(len(chats), NONE, dtype=object)
    for group in batches(windows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(*collate(group, pad)).cpu().numpy()
        for w, row in zip(group, logits):
            score, value = decode(chats[w.owner], w.positions, row)
            if score > best[w.owner]:
                best[w.owner], values[w.owner] = score, value
    return np.where(best >= np.log(.35/.65), values, NONE)


def boundary_loss(logits, targets):
    # Average the two token cross-entropies without CUDA's nondeterministic NLL2D kernel.
    log_probs = logits.log_softmax(dim=1)
    return -log_probs.gather(1, targets[:, None, :]).mean()


def fit(chats, windows, pad, folds, fold, directory):
    start = perf_counter()
    torch.manual_seed(SEED+fold)
    rng = np.random.default_rng(SEED+fold)
    torch.cuda.reset_peak_memory_stats()
    model = Reader(directory).cuda()
    training = training_windows(chats, windows, folds != fold)
    testing = [w for w in windows if folds[w.owner] == fold]
    valid = [c for c, f in zip(chats, folds) if f == fold]
    optimizer, scheduler = optimization(model, EPOCHS * len(batches(training)))
    rows = []
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for group in batches(training, rng):
            y = torch.tensor([w.target for w in group], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*collate(group, pad))
                loss = boundary_loss(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        pred = predict(model, chats, testing, pad)[folds == fold]
        rows.append(result(valid, pred, f"QA {fold+1} · {epoch+1}"))
        print(f"loss={torch.stack(losses).mean().item():.4f}, "
              f"peak={torch.cuda.max_memory_allocated()/2**20:.0f} MiB, "
              f"time={perf_counter()-start:.1f}s", flush=True)
    return table("Фолд и эпоха", HEADER, rows), error_table("Ошибки относительно списка B2+", valid, pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--fold", type=int, choices=range(1, FOLDS+1), default=1)
    args = parser.parse_args()
    val = read_chats(args.data / "val.csv", labeled=True)
    chats = training_subset(read_chats(args.data / "train.csv", labeled=True), val)
    windows, pad = contexts(chats, args.model)
    print(len(windows), "windows", flush=True)
    metrics, detail = fit(chats, windows, pad, fold_ids(chats), args.fold-1, args.model)
    path = Path(f"reports/qa-fold-{args.fold}.md")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("# Прямое извлечение границ цены\n\n" + metrics + "\n\n" + detail +
                    "\n\nГруппа «Нет кандидата» относится к списку этапа 2. Сама QA-модель "
                    "выбирает токены без этого ограничения.\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
