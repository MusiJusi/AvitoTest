"""Audit token alignment and generator coverage on training data only."""
import argparse
from collections import defaultdict
from pathlib import Path

from .data import NONE, read_chats, training_subset
from .features import extract
from .models import fold_ids
from .qa import align, contexts
from .windows import DEFAULT, encode


def audit(chats, directory):
    data = encode(chats, directory)
    ambiguous = relevant = 0
    for w in data.windows:
        spans = defaultdict(set)
        for j, a, b in w.spans:
            spans[a, b].add(data.values[j])
        for options in spans.values():
            if len(options) > 1:
                ambiguous += 1
                relevant += chats[w.owner].target in options

    windows, _ = contexts(chats, directory)
    qa = {w.owner for w in windows if align(chats[w.owner], w.positions)[0]}
    candidates = {i for i, c in enumerate(chats) if c.target in {s.value for s in extract(c, True)}}
    positives = {i for i, c in enumerate(chats) if c.target != NONE}
    first = {i for i, fold in enumerate(fold_ids(chats)) if fold == 0}
    print(f"Candidate windows: {len(data.windows)}, mentions: {len(data.values)}")
    print(f"Ambiguous token spans: {ambiguous}, including the target: {relevant}")
    print(f"QA windows: {len(windows)}, positives: {len(positives)}")
    print(f"Aligned targets: QA {len(qa)}, candidates {len(candidates)}")
    print(f"Only QA: {len(qa - candidates)}, only candidates: {len(candidates - qa)}")
    print(f"Fold 1 missing from candidate list: {len(first & (positives - candidates))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--model", type=Path, default=DEFAULT)
    args = parser.parse_args()
    train = read_chats(args.data / "train.csv", labeled=True)
    val = read_chats(args.data / "val.csv", labeled=True)
    audit(training_subset(train, val), args.model)
