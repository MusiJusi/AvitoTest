"""Fit the full-train Qwen adapters using saved out-of-fold encoder predictions."""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import torch
from transformers import set_seed

from .compare import combine, load_folds, pool, winner
from .data import NONE, VERTICALS, read_chats
from .fetch_qwen import REV
from .qdata import describe, digest, tokenizer, training_rows
from .qmodel import epoch, update
from .qprompt import Formatter, LETTERS, Prompt, TASK, check_options, dialogue
from .qsubmission import RECIPE, audit_sources, read_ab, read_json, sha
from .qtrain import hardware, release, smoke, train, verify_weights, write_json
from .specialist import shortlist
from .strong import HEADS, ROOT, load_data, version, write_scores

OUT = Path("artifacts/stage7")
SEED = 42
EXISTS = "YES"
GUIDANCE = {
    "Goods": "Учитывай предложенную цену товара. Исключи скидку и доплату при обмене.",
    "Transport": "Учитывай цену покупки транспорта. Исключи доплату при обмене и сумму скидки.",
    "Realty": "Учитывай приемлемую покупателю цену покупки или аренды. Исключи суммы только за залог или комиссию.",
    "Services": "Учитывай названную клиентом приемлемую стоимость или бюджет услуги. Один запрос расчёта стоимости без предложения суммы не подходит.",
}


class FinalFormatter(Formatter):
    def __init__(self, tok, length, mode):
        super().__init__(tok, length)
        self.mode = mode

    def build(self, index, chat, options):
        check_options(chat, options)
        prefix = (f"{self.start}{TASK}\nКатегория: {chat.vertical}. "
                  f"{GUIDANCE[chat.vertical]}\n")
        if self.mode == "choice":
            choices = "\n".join(f"{letter}) {value}" for letter, value in zip(LETTERS, (NONE, *options)))
            suffix = ("\nВыбери максимальное подходящее предложение, сохрани точное написание "
                      f"цены.\nВарианты:\n{choices}\nОтветь одной буквой.{self.end}")
            output_options = options
        else:
            suffix = ("\nНазвал ли покупатель хотя бы одну цену, которую сам предложил, "
                      "признал приемлемой или обозначил как бюджет?\n"
                      f"A) Нет\nB) Да\nОтветь одной буквой.{self.end}")
            output_options = (EXISTS,)
        budget = self.length - len(self.encode(prefix)) - len(self.encode(suffix)) - 4
        if budget < 32:
            raise ValueError("Options exceed context budget")
        text, clipped, missing = dialogue(chat, options, budget, self.encode)
        ids = self.encode(prefix + text + suffix)
        if len(ids) > self.length:
            raise ValueError("Prompt exceeds maximum length")
        return Prompt(index, ids, tuple(output_options), clipped, missing)


def encoder_inputs():
    """Train candidates come from exactly the fold that held out each dialogue."""
    chats, val, folds = load_data(Path("."))
    recipe = read_json(RECIPE)
    fp = version(Path("."))
    if recipe["version"] != fp or len(recipe["families"]) != 2:
        raise ValueError("Unexpected encoder recipe")
    all_oof, all_val = [], []
    files = {}
    for family in recipe["families"]:
        folder = ROOT / family
        _, oof, heldout = load_folds(folder, chats, folds, val, recipe["epoch"], True, fp)
        audit_sources(chats, oof, HEADS)
        all_oof.append(oof)
        pooled = {c.chat_id: {h: pool([fold[c.chat_id][h] for fold in heldout]) for h in HEADS}
                  for c in val}
        audit_sources(val, pooled, HEADS)
        all_val.append(pooled)
        for fold in range(1, 6):
            for name in (f"fold{fold}-e{recipe['epoch']}.json", f"fold{fold}-val.json"):
                files[f"{family}/{name}"] = sha(folder / name)
    directory = OUT / "val"
    directory.mkdir(parents=True, exist_ok=True)
    val_ab = combine(*all_val)
    write_scores(directory / "ab.json", dict(input=sha(Path("val.csv")), recipe=recipe,
                                            oof_and_val=files), val_ab)
    return chats, combine(*all_oof), files


def intent_training_indices(chats, ab, seed):
    """Keep all positives, hard negatives and a reproducible sample of easy negatives."""
    rng = random.Random(seed)
    positives, hard, easy = [], [], []
    for i, chat in enumerate(chats):
        if chat.target != NONE:
            positives.append(i)
        elif max(winner(ab[chat.chat_id][h])[1] for h in ("A-mix", "B-mix", "AB-mix")) >= -2.0:
            hard.append(i)
        else:
            easy.append(i)
    # Keep rare hard cases, with randomly sampled straightforward negatives.
    # Sampling happens only on train, before any validation inference.
    sample = rng.sample(easy, min(len(easy), 2000))
    print("Intent sampling", len(positives), len(hard), len(sample), "of", len(easy), flush=True)
    return sorted(positives + hard + sample)


def rows_for_training(chats, ab, fmt, seed):
    rng = random.Random(seed)
    indices = range(len(chats)) if fmt.mode == "choice" else intent_training_indices(chats, ab, seed)
    rows = []
    for i in indices:
        chat = chats[i]
        options = shortlist(ab[chat.chat_id])
        rng.shuffle(options)
        rows.append(fmt.build(i, replace(chat, target=None), options))
    if fmt.mode == "choice":
        return rows, training_rows(chats, rows)
    return rows, [(row, int(chats[row.index].target != NONE)) for row in rows]


def memory_bounded_update(*args):
    result = update(*args)
    if torch.cuda.memory_reserved() >= 9000 * 2**20:
        torch.cuda.empty_cache()
    return result


def fit(args):
    verify_weights()
    torch.set_num_threads(4)
    set_seed(args.seed)
    chats, ab, files = encoder_inputs()
    fmt = FinalFormatter(tokenizer(), args.length, args.mode)
    rows, fit_rows = rows_for_training(chats, ab, fmt, args.seed)
    print("Full train", args.mode, describe(rows), "usable", len(fit_rows), flush=True)
    groups = epoch([row for row, _ in fit_rows], args.seed)
    targets = {row.index: y for row, y in fit_rows}
    labels = torch.tensor(fmt.labels, device="cuda")
    pad = fmt.tokenizer.pad_token_id
    directory = OUT / args.mode
    directory.mkdir(exist_ok=True, parents=True)
    cfg = dict(mode=args.mode, base=REV, dataset=version(Path(".")),
               inputs=files, budget=args.budget, micro=16, seed=args.seed, length=args.length,
               examples=len(fit_rows), environment=hardware(),
               code={f: digest(Path(__file__).with_name(f)) for f in
                     ("qfinal.py", "qmodel.py", "qtrain.py", "qprompt.py")})
    print("Training", args.mode, "steps", len(groups), "tokens", sum(len(r.ids) for r, _ in fit_rows),
          flush=True)
    q0 = directory / "smoke.json"
    if not q0.exists():
        metrics = smoke(directory, groups, targets, labels, pad, args)
        write_json(q0, dict(config=cfg, **metrics))
        release()
    if read_json(q0)["config"] != cfg:
        raise ValueError("Training protocol changed")
    if args.smoke_only:
        return
    if (directory / "trained.json").exists():
        if read_json(directory / "trained.json")["config"] != cfg:
            raise ValueError("Different completed training")
        return
    set_seed(args.seed)
    train(directory, groups, targets, labels, pad, args, cfg, update_step=memory_bounded_update)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("choice", "intent"))
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--budget", type=int, default=3072)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    args.micro = 16
    fit(args)
