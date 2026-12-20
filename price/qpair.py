"""Use the unadapted local instruction model to resolve two-way disagreements."""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import NONE, VERTICALS
from .pilot import paired_results, score_row
from .postprocess import correct_boundary
from .qconfidence import cases
from .qdata import tokenizer
from .qfinal import GUIDANCE
from .qmodel import batches, load_base
from .qprompt import Formatter, Prompt, TASK, check_options, dialogue
from .qsubmission import read_json, sha
from .qtrain import verify_weights
from .strong import write_scores


ROOT = Path("artifacts/stage8/pair")
MIN_GAP = 2.


def alternative(price, votes):
    choices = set(votes)
    if price not in choices or len(choices) != 2:
        return None
    return (choices - {price}).pop()


def prompts(fmt, chat, old, other, start):
    options = [v for v in (old, other) if v != NONE]
    check_options(chat, options)
    prefix = f"{fmt.start}{TASK}\n{GUIDANCE[chat.vertical]}\nДиалог:\n"
    suffix = ("\nКакой ответ верен? Сохрани написание суммы, валюту и разрядность. "
              "Если цены нет, выбери NONE. Ответь только буквой A или B.")
    tails = [f"{suffix}\nA) {a}\nB) {b}{fmt.end}" for a, b in ((old, other), (other, old))]
    budget = fmt.length - len(fmt.encode(prefix)) - max(len(fmt.encode(t)) for t in tails) - 8
    if budget < 32:
        return []
    body, clipped, missing = dialogue(chat, options, budget, fmt.encode)
    if missing:
        return []
    return [Prompt(start+i, fmt.encode(prefix + body + tail), tuple(options), clipped, missing)
            for i, tail in enumerate(tails)]


@torch.inference_mode()
def logits(model, batch, labels, pad):
    width = max(len(p.ids) for p in batch)
    ids = torch.tensor([p.ids + [pad]*(width-len(p.ids)) for p in batch], device="cuda")
    positions = torch.tensor([len(p.ids)-1 for p in batch], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = model.model(input_ids=ids, use_cache=False).last_hidden_state
        last = state[torch.arange(len(batch), device="cuda"), positions]
        scores = F.linear(last, model.lm_head.weight.index_select(0, labels)).float()
    return (scores[:, 1] - scores[:, 0]).tolist()


def infer(split, reviews):
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / f"{split}.json"
    config = dict(length=768, code=sha(Path(__file__)),
                  source=sha(Path("train.csv" if split == "dev" else split + ".csv")))
    if path.exists():
        doc = read_json(path)
        if doc["config"] != config:
            raise ValueError("Incompatible pairwise prediction cache")
        return doc["scores"]
    verify_weights()
    fmt = Formatter(tokenizer(), config["length"])
    items, keys = [], {}
    for chat, old, other in reviews:
        pair = prompts(fmt, replace(chat, target=None), old, other, len(items))
        if pair:
            keys[chat.chat_id] = (len(items), old, other)
            items.extend(pair)
    print(split, "prompts", len(items), flush=True)
    model = load_base().eval()
    labels = torch.tensor(fmt.labels[:2], device="cuda")
    raw = {}
    start = time.perf_counter()
    for group in batches(sorted(items, key=lambda x: len(x.ids)), 2048, 12):
        values = logits(model, group, labels, fmt.tokenizer.pad_token_id)
        raw.update((p.index, v) for p, v in zip(group, values, strict=True))
        if len(raw) % 100 < len(group) or len(raw) == len(items):
            print(len(raw), "/", len(items), round(time.perf_counter()-start), flush=True)
    # Positive in both positions means the alternative wins both times.
    scores = {k: [old, other, raw[i], -raw[i+1]] for k, (i, old, other) in keys.items()}
    write_scores(path, config, scores)
    return scores


def choose(old, other, pair):
    out = dict(baseline=old, presence=old, amount=old)
    if pair:
        if pair[:2] != [old, other]:
            raise ValueError("Changed pair of answers")
        if min(pair[2:]) >= MIN_GAP:
            out["presence" if NONE in (old, other) else "amount"] = other
    return out


def run(split):
    torch.set_num_threads(4)
    rows = []
    for subset, c, old, votes, *_ in cases(split):
        blind = replace(c, target=None)
        choices = [correct_boundary(blind, v, votes) for v in votes]
        rows.append((subset, c, old, alternative(old, choices)))
    scores = infer(split, [(c, old, other) for _, c, old, other in rows if other is not None])
    for name in sorted({r[0] for r in rows}):
        chats, results = [], defaultdict(dict)
        for subset, c, old, other in rows:
            if name != subset:
                continue
            chats.append(c)
            for policy, value in choose(old, other, scores.get(c.chat_id)).items():
                results[policy][c.chat_id] = value
        print(name, *VERTICALS, "macro")
        for policy, answers in results.items():
            print(*score_row(policy, chats, answers))
        print(paired_results(chats, results["baseline"], results, name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "val"), required=True)
    run(parser.parse_args().split)
