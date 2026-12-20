"""Offline inference from the models and global threshold selected by price.compare."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from .reader import JointModel

import torch
from safetensors.torch import load_file

from .compare import pool, predict, winner, write_predictions
from .data import read_chats
from .dialogs import DialogTokenizer
from .models import FOLDS
from .strong import HEADS, ROOT, SETTINGS, score


def run_family(chats, folder, recipe, *, all_heads=False):
    head = recipe["head"]
    epoch = recipe["epoch"]
    outputs = []
    first = None
    for fold in range(1, FOLDS + 1):
        info = folder / f"fold{fold}-e{epoch}.json"
        cfg = json.loads(info.read_text(encoding="utf-8"))["config"]
        if (cfg["fold"] != fold or cfg["version"] != recipe["version"] or
                epoch != cfg["epoch"] or epoch != cfg["epochs"] or
                cfg["task"] not in (head, "joint") or head not in HEADS):
            raise ValueError(f"Incompatible run: {info}")
        settings = {k: v for k, v in cfg.items() if k not in ("fold", "history")}
        if first is None:
            first = settings
            encoder = cfg["model"]
            tokenizer = DialogTokenizer(encoder, cfg["length"])
            examples = [tokenizer.example(i, c) for i, c in enumerate(chats)]
            _, budget, batch_size, _ = SETTINGS[encoder]
            model = JointModel(encoder, random_init=True).cuda()
        if first != settings:
            raise ValueError("Mixed training configurations")
        model.load_state_dict(load_file(folder / f"fold{fold}.safetensors"), strict=True)
        scores = score(model, chats, examples, tokenizer.pad, budget, batch_size)
        outputs.append(scores if all_heads else [scores[c.chat_id][head] for c in chats])
        print(folder.name, fold, "done", flush=True)
    return outputs


def aggregate(families, threshold):
    """Match the two stages of pooling used for evaluation."""
    by_chat = []
    for fold in zip(*families, strict=True):
        if len(fold) == 1:
            by_chat.append(fold[0])
        else:
            by_chat.append([pool(pair) for pair in zip(*fold, strict=True)])
    best = [winner(pool(votes, threshold)) for votes in zip(*by_chat, strict=True)]
    return predict(best, 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe", type=Path, default=ROOT / "combined" / "recipe.json")
    parser.add_argument("--labeled", action="store_true", help="Accept and discard the target column")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        parser.error("Choose a new output file")
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    chats = [replace(c, target=None) for c in read_chats(args.input, labeled=args.labeled)]
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    families = [run_family(chats, ROOT / name, recipe) for name in recipe["families"]]
    values = aggregate(families, recipe["threshold"])
    predictions = {c.chat_id: y for c, y in zip(chats, values, strict=True)}
    write_predictions(chats, predictions, args.output)
    print("Predictions verified:", len(chats))


if __name__ == "__main__":
    main()
