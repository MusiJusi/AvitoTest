"""Fine-tune a Russian encoder on fold-safe QA and listwise price objectives."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .reader import JointModel, decode_batch

import numpy as np
import torch
from safetensors.torch import save_file

from .data import NONE, read_chats, training_subset
from .dialogs import DialogTokenizer
from .metric import evaluate, macro_f1
from .models import FOLDS, SEED, fold_ids
from .objectives import batch_groups, batch_inputs, list_loss, qa_loss, supervision

HEADS = ("qa", "list", "mix")
SETTINGS = {
    # peak encoder LR, maximum tokens per microbatch, maximum chats, accumulation
    "mini": (4e-5, 6144, 40, 1),
    "modern": (2.2e-5, 6144, 40, 1),
    "large": (1.2e-5, 3072, 24, 2),
}
ROOT = Path("artifacts/strong")


def load_data(directory):
    val = read_chats(directory / "val.csv", labeled=True)
    train = training_subset(read_chats(directory / "train.csv", labeled=True), val)
    return train, val, fold_ids(train)


def family(args):
    return f"{args.encoder}-{args.task}-{args.length}-seed{args.seed}"


def version(directory):
    h = hashlib.sha256()
    for name in ("train", "val"):
        h.update((directory / f"{name}.csv").read_bytes())
    return h.hexdigest()


def summary(chats, scores, threshold=0.):
    rows = []
    for head in HEADS:
        mapping = {}
        for c in chats:
            candidates = scores[c.chat_id][head]
            value, margin = max(candidates.items(), key=lambda kv: kv[1], default=(NONE, -np.inf))
            mapping[c.chat_id] = value if margin >= threshold else NONE
        metrics = evaluate(chats, mapping)
        rows.append([*(round(s.f1, 5) for s in metrics.values()), round(macro_f1(metrics), 5)])
    return dict(zip(HEADS, rows))


@torch.inference_mode()
def score(model, chats, examples, pad, budget, batch_size):
    model.eval()
    scores = {chats[e.index].chat_id: {h: {} for h in HEADS} for e in examples}
    for group in batch_groups(examples, budget, batch_size):
        inputs = batch_inputs(group, pad, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qa, rank = model(*inputs)
        for i, outputs in decode_batch(chats, group, qa.cpu().numpy(), rank.cpu().numpy()):
            scores[chats[i].chat_id] = dict(zip(HEADS, outputs))
    return scores


def write_scores(path, metadata, scores):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump({"config": metadata, "scores": scores}, f, ensure_ascii=False, allow_nan=False)
    tmp.replace(path)


def steps(batches, accumulation):
    return (len(batches) + accumulation-1) // accumulation


def fit(args, directory, fold, chats, train, holdout, val, val_examples, pad):
    """Only train contains examples whose gold labels can contribute to the loss."""
    start = perf_counter()
    torch.manual_seed(args.seed + fold)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(args.seed + fold)
    lr, budget, batch_size, accumulation = SETTINGS[args.encoder]
    model = JointModel(args.encoder).cuda()
    if args.task == "qa":
        model.rank.requires_grad_(False)
    if args.task == "list":
        model.qa.requires_grad_(False)
        train = [e for e in train if any(s.candidates for s in e.segments)]
    groups = [batch_groups(train, budget, batch_size, rng) for _ in range(args.epochs)]
    total = sum(steps(g, accumulation) for g in groups)
    warmup = round(.08 * total)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr},
        {"params": model.qa.parameters(), "lr": lr * 3},
        {"params": model.rank.parameters(), "lr": lr * 5},
    ], weight_decay=.01, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: min((k+1)/max(1, warmup), (total-k)/max(1, total-warmup)))
    config = dict(model=args.encoder, task=args.task, fold=fold+1, seed=args.seed, length=args.length,
                  version=version(args.data), epochs=args.epochs)
    prefix = directory / f"fold{fold+1}"
    history = []
    for epoch, groups_for_epoch in enumerate(groups, 1):
        model.train()
        losses = []
        for j in range(0, len(groups_for_epoch), accumulation):
            optimizer.zero_grad(set_to_none=True)
            step = groups_for_epoch[j:j+accumulation]
            for group in step:
                inputs = batch_inputs(group, pad, "cuda")
                labels = supervision(chats, group, inputs[0].shape[1], "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    qa, rank = model(*inputs)
                    loss = 0.
                    if args.task != "list":
                        loss = qa_loss(qa, labels.qa_pairs)
                    if args.task != "qa":
                        loss = loss + (.5 if args.task == "joint" else 1.) * list_loss(rank, labels)
                (loss / len(step)).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            if j % (150 * accumulation) == 0:
                print(f"fold={fold+1} epoch={epoch} step={j//accumulation}/{steps(groups_for_epoch, accumulation)}"
                      f" loss={torch.stack(losses).mean().item():.4f} "
                      f"peak={torch.cuda.max_memory_allocated()//2**20} MiB elapsed={perf_counter()-start:.1f}s",
                      flush=True)
            if args.smoke and j >= 3 * accumulation:
                return
        if holdout is None:
            # Nested CV needs blind scores from the fixed final epoch only.
            history.append(dict(seconds=round(perf_counter()-start, 1),
                                peak_mib=torch.cuda.max_memory_allocated()//2**20))
            continue
        scores = score(model, chats, holdout, pad, budget, batch_size)
        metrics = summary([chats[e.index] for e in holdout], scores)
        if args.task != "joint":
            metrics = {args.task: metrics[args.task]}
        elapsed = round(perf_counter()-start, 1)
        print(f"fold={fold+1} epoch={epoch} t={elapsed}s", metrics, flush=True)
        history.append(dict(metrics=metrics, seconds=elapsed,
                            peak_mib=torch.cuda.max_memory_allocated()//2**20))
        metadata = dict(config, epoch=epoch, history=history)
        write_scores(Path(f"{prefix}-e{epoch}.json"), metadata, scores)
    if holdout is None:
        return history, score(model, val, val_examples, pad, budget, batch_size)
    if args.save:
        save_file(model.state_dict(), f"{prefix}.safetensors")
    if val_examples:
        scores = score(model, val, val_examples, pad, budget, batch_size)
        write_scores(Path(f"{prefix}-val.json"), metadata, scores)
        print(f"fold={fold+1} validation scores saved without evaluation", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=SETTINGS)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--task", choices=("qa", "list", "joint"), default="joint")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, FOLDS+1), default=[1])
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--predict-val", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required")
    directory = ROOT / family(args)
    directory.mkdir(exist_ok=True, parents=True)
    chats, val, folds = load_data(args.data)
    tok = DialogTokenizer(args.encoder, args.length)
    examples = [tok.example(i, c) for i, c in enumerate(chats)]
    val_examples = [tok.example(i, c) for i, c in enumerate(val)] if args.predict_val else []
    print(family(args), len(chats), "train", sum(len(e.segments) for e in examples), "windows", flush=True)
    for f in args.folds:
        train = [e for e in examples if folds[e.index] != f-1]
        holdout = [e for e in examples if folds[e.index] == f-1]
        fit(args, directory, f-1, chats, train, holdout, val, val_examples, tok.pad)
        if args.smoke:
            break


if __name__ == "__main__":
    main()
