"""Encode role-tagged chats once and keep original candidate strings for exact scoring."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .baseline import ESCAPE, TAG
from .data import NONE
from .features import extract

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
DEFAULT = (Path.home() / ".cache/huggingface/hub" / ("models--" + MODEL.replace("/", "--"))
           / "snapshots" / REVISION)
CATEGORY = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
LENGTH = 160


@dataclass
class Window:
    owner: int
    tokens: list[int]
    # (candidate index in corpus, first token, last token), both endpoints inclusive
    spans: list[tuple[int, int, int]]


@dataclass
class Corpus:
    chats: list
    windows: list[Window]
    owner: np.ndarray
    values: np.ndarray
    pad: int


def render(chat):
    pieces, offsets = [], []
    n = 0
    for seller, text in chat.messages:
        prefix = "\nПродавец: " if seller else "\nПокупатель: "
        offsets.append(n + len(prefix))
        # Keep every character index valid, including those after escaped emoji.
        text = TAG.sub(lambda m: " " * len(m[0]), text)
        text = ESCAPE.sub("      ", text)
        pieces.extend((prefix, text))
        n += len(prefix) + len(text)
    return "".join(pieces), offsets


def pack(owner, ids, spans, prefix, eos, length):
    """Cover every candidate exactly once, grouping nearby spans to share forward passes."""
    width = length - len(prefix) - 1
    group = []
    for span in spans:
        if span[2] - span[1] >= width:
            raise ValueError("Span longer than token budget")
        if group and span[2] - group[0][1] >= width * .65:
            yield centered(owner, ids, group, prefix, eos, width)
            group = []
        group.append(span)
    if group:
        yield centered(owner, ids, group, prefix, eos, width)


def centered(owner, ids, spans, prefix, eos, width):
    midpoint = (spans[0][1] + max(b for _, _, b in spans) + 1) // 2
    left = max(0, min(midpoint - width // 2, len(ids) - width))
    seq = prefix + ids[left:left+width] + [eos]
    delta = len(prefix) - left
    positions = [(j, a + delta, b + delta) for j, a, b in spans]
    assert all(len(prefix) <= a <= b < len(seq)-1 for _, a, b in positions)
    return Window(owner, seq, positions)


def encode(chats, directory=DEFAULT, length=LENGTH):
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    eos = tok.token_to_id("</s>")
    prefixes = {v: tok.encode(title).ids for v, title in CATEGORY.items()}
    windows, owners, values = [], [], []
    for i, chat in enumerate(chats):
        candidates = extract(chat, expanded=True)
        if not candidates:
            continue
        text, base = render(chat)
        tokens = tok.encode(text, add_special_tokens=False)
        starts, ends = zip(*tokens.offsets)
        spans = []
        for s in candidates:
            a = bisect_right(ends, base[s.message] + s.start)
            b = bisect_left(starts, base[s.message] + s.stop) - 1
            if a > b:
                raise ValueError("Candidate not aligned with tokenizer")
            spans.append((len(values), a, b))
            values.append(s.value)
            owners.append(i)
        windows.extend(pack(i, tokens.ids, spans, prefixes[chat.vertical], eos, length))
    return Corpus(chats, windows, np.array(owners), np.array(values, dtype=object),
                  tok.token_to_id("<pad>"))


def labels(data, train):
    """Read targets only inside the training split. Exclude bags with unavailable gold."""
    can_train = np.zeros(len(train), dtype=bool)
    y = np.zeros(len(data.owner), dtype=np.float32)
    for i in np.flatnonzero(train):
        if not data.chats[i].target:
            raise ValueError("Unlabeled chat in training split")
        can_train[i] = data.chats[i].target == NONE
    for j in np.flatnonzero(train[data.owner]):
        i = data.owner[j]
        if data.values[j] == data.chats[i].target:
            y[j] = 1
            can_train[i] = True
    return y, can_train
