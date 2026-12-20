"""Exploratory Q2 veto of a price, subject to encoder and intent agreement."""
import argparse
from collections import Counter

import torch

from .compare import write_predictions
from .data import NONE
from .metric import read_answer
from .pilot import paired_results, score_row
from .postprocess import correct_boundary
from .qconfidence import ROOT, cases, score_cases
from .qfinal import OUT
from .qsubmission import DEST, read_json, sha
from .refine import records


def veto(chat, old, votes, intent, scores):
    first, direct, encoder = votes
    if NONE in (old, first, direct) or encoder != NONE:
        return old
    if old != correct_boundary(chat, first, votes) or (intent is not None and intent >= 0.):
        return old
    if not {NONE, first, direct, old} <= scores.keys():
        return old
    return NONE if scores[NONE] > max(s for v, s in scores.items() if v != NONE) else old


def test_cases():
    q1 = read_json(DEST / "choice.json")["scores"]
    for chat, variants, votes, ab, _, intent in records("test"):
        yield "test", chat, variants["combined"], votes, ab, q1[chat.chat_id], intent


def run(split):
    torch.set_num_threads(4)
    rows = list(test_cases() if split == "test" else cases(split))
    scores = score_cases(split, rows)
    for part in sorted({r[0] for r in rows}):
        chats, baseline, pred = [], {}, {}
        for name, chat, old, votes, _, _, intent in rows:
            if name != part:
                continue
            chats.append(chat)
            k = chat.chat_id
            baseline[k] = old
            pred[k] = veto(chat, old, votes, intent, scores.get(k, {}))
        delta = Counter(c.vertical for c in chats if baseline[c.chat_id] != pred[c.chat_id])
        print(part, "changes", dict(delta))
        if split != "test":
            print(*score_row(part, chats, pred))
            print(paired_results(chats, baseline, {"veto": pred}, part))
        else:
            if baseline != read_answer(OUT / "test/final/answer.csv"):
                raise ValueError("Different control file")
            if delta:
                path = ROOT.parent / "veto/answer.csv"
                write_predictions(chats, pred, path)
                print(path.resolve(), sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "val", "test"), required=True)
    run(parser.parse_args().split)
