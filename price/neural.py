"""Short offline MiniLM fine-tuning runs. Artifacts contain local scores only."""
import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

from .data import NONE, read_chats, training_subset
from .models import FOLDS, SEED, fold_ids, top
from .stage2 import result
from .windows import DEFAULT, LENGTH, encode, labels

BATCH = 64
EPOCHS = 3
OUTPUT = Path("artifacts/minilm")


def load_encoder(directory):
    torch.use_deterministic_algorithms(True)
    encoder = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    encoder.embeddings.word_embeddings.requires_grad_(False)
    if encoder.pooler is not None:
        encoder.pooler.requires_grad_(False)
    return encoder


class SpanScorer(nn.Module):
    def __init__(self, directory):
        super().__init__()
        self.encoder = load_encoder(directory)
        size = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(2 * size, 128),
                                  nn.GELU(), nn.Dropout(.1), nn.Linear(128, 1))

    def forward(self, tokens, mask, pointers):
        h = self.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
        row, start, end = pointers.unbind(dim=1)
        return self.head(torch.cat((h[row, start], h[row, end]), dim=1)).flatten().float()


def batches(windows, rng=None):
    """Shuffle within length buckets, then shuffle the batches."""
    ordered = sorted(windows, key=lambda w: len(w.tokens))
    groups = []
    step = BATCH * 8
    for i in range(0, len(ordered), step):
        block = ordered[i:i+step]
        if rng is not None:
            rng.shuffle(block)
        groups.extend(block[k:k+BATCH] for k in range(0, len(block), BATCH))
    if rng is not None:
        rng.shuffle(groups)
    return groups


def collate(group, pad):
    width = ((max(len(w.tokens) for w in group) + 7) // 8) * 8
    tokens = np.full((len(group), width), pad, dtype=np.int64)
    positions = []
    for i, w in enumerate(group):
        tokens[i, :len(w.tokens)] = w.tokens
        positions.extend((j, i, start, end) for j, start, end in w.spans)
    packed = np.array(positions)
    return (torch.as_tensor(tokens, device="cuda"), torch.as_tensor(tokens != pad, device="cuda"),
            torch.as_tensor(packed[:, 1:], device="cuda")), packed[:, 0]


@torch.inference_mode()
def predict(model, data, windows):
    model.eval()
    scores = np.full(len(data.owner), -1., dtype=np.float32)
    for group in batches(windows):
        args, ids = collate(group, data.pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores[ids] = model(*args).sigmoid().cpu().numpy()
    return scores


def optimization(model, total):
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": params, "lr": 4e-5},
                                   {"params": model.head.parameters(), "lr": 4e-4}],
                                  weight_decay=.01, fused=True)
    warmup = max(1, round(.1 * total))

    def schedule(step):
        return min((step+1)/warmup, (total-step)/(total-warmup))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def fit(data, folds, fold, directory, smoke=False):
    start = perf_counter()
    torch.manual_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    torch.cuda.reset_peak_memory_stats()
    model = SpanScorer(directory).cuda()
    y, learnable = labels(data, (folds >= 0) & (folds != fold))
    training = [w for w in data.windows if learnable[w.owner]]
    # -1 is the official validation set. Its labels are never used by fit.
    testing = [w for w in data.windows if folds[w.owner] in (fold, -1)]
    optimizer, scheduler = optimization(model, EPOCHS * len(batches(training)))
    selected = np.flatnonzero(folds == fold)
    valid = [data.chats[i] for i in selected]
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        groups = batches(training, rng)
        if smoke:
            groups = sorted(groups, key=lambda g: max(len(w.tokens) for w in g), reverse=True)[:10]
        for group in groups:
            args, ids = collate(group, data.pad)
            targets = torch.as_tensor(y[ids], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*args)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        loss = torch.stack(losses).mean().item()
        if not np.isfinite(loss):
            raise ValueError("Non-finite training loss")
        print(f"fold={fold+1} epoch={epoch+1} loss={loss:.4f} "
              f"peak={torch.cuda.max_memory_allocated()/2**20:.0f} MiB "
              f"time={perf_counter()-start:.1f}s", flush=True)
        if smoke:
            return
        scores = predict(model, data, testing)
        assert np.array_equal(scores >= 0, np.isin(folds[data.owner], [fold, -1]))
        best, choice = top(data, scores)
        result(valid, np.where(best[selected] >= .35, choice[selected], NONE), "held-out")
        yield scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, FOLDS+1), default=range(1, FOLDS+1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training configuration needs CUDA with BF16")
    if not (args.model / "model.safetensors").is_file():
        raise FileNotFoundError(f"Local model snapshot required: {args.model}")
    val = read_chats(args.data / "val.csv", labeled=True)
    train = training_subset(read_chats(args.data / "train.csv", labeled=True), val)
    folds = np.r_[fold_ids(train), np.full(len(val), -1)]
    data = encode(train + val, args.model)
    print(torch.cuda.get_device_name(), len(data.windows), "windows", LENGTH, "tokens", flush=True)
    for i in args.folds:
        scores = list(fit(data, folds, i-1, args.model, args.smoke))
        if args.smoke:
            break
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / f"fold-{i}.npz", scores=scores, folds=folds)


if __name__ == "__main__":
    main()
