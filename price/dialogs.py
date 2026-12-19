"""Offsets for direct extraction and listwise ranking with Russian byte-level BPEs."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from tokenizers import ByteLevelBPETokenizer, Tokenizer

from .baseline import TAG, ESCAPE
from .data import NONE
from .features import extract
from .fetch_encoders import ROOT
from .windows import CATEGORY, DEFAULT

MASKED = (-1, 0, 0)
MAX_PRICE = 24
MINI = ROOT.parent / "backbone"


def mini_folder():
    return MINI if (MINI / "tokenizer.json").exists() else DEFAULT


@dataclass
class Segment:
    ids: list[int]
    offsets: list[tuple[int, int, int]]  # message, inclusive char start, exclusive char end
    candidates: list[tuple[int, int, str]]  # inclusive token endpoints, verbatim answer


@dataclass
class Example:
    index: int
    segments: list[Segment]


class DialogTokenizer:
    """Encode the same dialogue with either checkpoint's native vocabulary."""

    def __init__(self, name, length=384, overlap=96):
        folder = ROOT / name
        if name == "modern":
            tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            tokenizer.no_truncation()
            tokenizer.no_padding()
            special = ("[CLS]", "[SEP]", "[PAD]")
        elif name == "mini":
            tokenizer = Tokenizer.from_file(str(mini_folder() / "tokenizer.json"))
            tokenizer.no_truncation()
            tokenizer.no_padding()
            special = ("<s>", "</s>", "<pad>")
        elif name == "large":
            tokenizer = ByteLevelBPETokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"))
            special = ("<s>", "</s>", "<pad>")
        else:
            raise ValueError(name)
        self.tokenizer = tokenizer
        self.bos, self.eos, self.pad = (tokenizer.token_to_id(t) for t in special)
        self.titles = {k: [self.bos] + self.ids(v.capitalize()) + [self.eos] for k, v in CATEGORY.items()}
        self.roles = [self.ids("\nПокупатель:"), self.ids("\nПродавец:")]
        self.length = length
        self.overlap = overlap
        if length - max(map(len, self.titles.values())) <= overlap+1 or overlap < MAX_PRICE:
            raise ValueError("Invalid overlap for the requested context length")

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def example(self, i, chat):
        prefix = self.titles[chat.vertical]
        ids, offsets, mentions = [], [], []
        by_message = {}
        for span in extract(chat, expanded=True):
            by_message.setdefault(span.message, []).append(span)
        for turn, (seller, raw) in enumerate(chat.messages):
            role = self.roles[seller]
            ids.extend(role)
            offsets.extend([MASKED] * len(role))
            text = TAG.sub(lambda m: " " * len(m[0]), raw)
            text = ESCAPE.sub("      ", text)
            encoded = self.tokenizer.encode(" " + text, add_special_tokens=False)
            if seller:
                offsets.extend([MASKED] * len(encoded.ids))
            else:
                start_map, end_map = {}, {}
                for start, stop in encoded.offsets:
                    a, b = max(0, start-1), stop-1
                    while a < b and text[a].isspace():
                        a += 1
                    while b > a and text[b-1].isspace():
                        b -= 1
                    if a < b:
                        start_map.setdefault(a, len(offsets))
                        end_map[b] = len(offsets)
                        offsets.append((turn, a, b))
                    else:
                        offsets.append(MASKED)
                # A candidate may split one token. The ranker can still return its exact string.
                for s in by_message.get(turn, []):
                    if not start_map:
                        continue
                    a = start_map.get(s.start)
                    b = end_map.get(s.stop)
                    if a is None:
                        starts = list(start_map)
                        a = start_map[starts[max(0, bisect_right(starts, s.start)-1)]]
                    if b is None:
                        ends = list(end_map)
                        b = end_map[ends[min(len(ends)-1, bisect_left(ends, s.stop))]]
                    if a <= b:
                        mentions.append((a, b, s.value))
            ids.extend(encoded.ids)
        width = self.length - len(prefix) - 1
        segments, bounds = [], []
        for left in range(0, len(ids), width-self.overlap):
            right = min(left+width, len(ids))
            if any(m >= 0 for m, _, _ in offsets[left:right]):
                bounds.append((left, right))
                segments.append(Segment(prefix + ids[left:right] + [self.eos],
                                        [MASKED]*len(prefix) + offsets[left:right] + [MASKED], []))
            if right == len(ids):
                break
        for a, b, value in mentions:
            # Give an occurrence in the overlap to the window with more surrounding context.
            margin, k = max((min(a-left, right-b-1), k) for k, (left, right) in enumerate(bounds))
            if margin >= 0:
                shift = len(prefix) - bounds[k][0]
                segments[k].candidates.append((a+shift, b+shift, value))
        return Example(i, segments)


def answers(chat, segment):
    """All token-aligned occurrences of the labeled price, or the empty answer."""
    y = chat.target
    if y is None:
        raise ValueError("Unlabeled chat")
    if y == NONE:
        return [(0, 0)]
    offsets = segment.offsets
    ends = {(turn, stop): j for j, (turn, _, stop) in enumerate(offsets) if turn >= 0}
    pairs = []
    for left, (m, start, _) in enumerate(offsets):
        if m < 0 or (left and offsets[left-1][:2] == (m, start)):
            continue
        end = start+len(y)
        right = ends.get((m, end))
        if right is None or right < left or right-left >= MAX_PRICE:
            continue
        text = chat.messages[m][1]
        if text[start:end] != y:
            continue
        if (start and y[0].isdigit() and text[start-1].isdigit()) or (
                end < len(text) and y[-1].isdigit() and text[end].isdigit()):
            continue
        pairs.append((left, right))
    return pairs
