"""Fine-tune a verifier using only inner OOF options and optional hard mining."""
import argparse
from dataclasses import replace

from .nested import (all_scores, cache, metadata, prepare, read_scores, setup,
                     write_scores)
from .compare import combine, winner
from .data import NONE
from .dialogs import DialogTokenizer
from .specialist import add_options, shortlist, train_specialist


def mining_set(chats, plan, oof):
    hard = set()
    for i in plan.dev:
        chat = chats[i]
        value, margin = winner(oof[chat.chat_id]["AB-mix"])
        if (value if margin >= 0 else NONE) != chat.target:
            hard.add(i)
    return hard


def run(chats, plan, jobs):
    todo = []
    for name in jobs:
        if cache(plan, name).exists():
            read_scores(chats, plan, name)
        else:
            todo.append(name)
    if not todo:
        return
    oof = combine(all_scores(chats, plan, "modern"), all_scores(chats, plan, "large"))
    tok = DialogTokenizer("modern")
    examples = []
    for i, chat in enumerate(chats):
        base = tok.example(i, replace(chat, target=None))
        texts = shortlist(oof[chat.chat_id])
        examples.append(add_options(tok, base, texts))
    hard = mining_set(chats, plan, oof)
    dev, hold = plan.job("full")
    train, check = [examples[i] for i in dev], [examples[i] for i in hold]
    print("dev", len(train), "hard", len(hard), "holdout", len(check), flush=True)
    for name in todo:
        cfg = metadata(plan, name, "full")
        history, scores = train_specialist(chats, train, check, tok.pad, cfg,
                                           hard=hard if name == "hard" else None)
        write_scores(cache(plan, name), dict(cfg, history=history, hard_count=len(hard)), scores)
        read_scores(chats, plan, name)
        print("saved", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--jobs", nargs="+", choices=("verify", "hard"), default=["verify", "hard"])
    args = parser.parse_args()
    setup()
    run(*prepare(args.outer), args.jobs)
