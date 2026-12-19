"""Frozen prompts and label-free context selection for the local Qwen pilot."""
from dataclasses import dataclass
from string import ascii_uppercase

from .data import NONE

LETTERS = ascii_uppercase[:11]
TASK = ("Найди максимальную цену, которую сам покупатель предложил, назвал как бюджет "
        "или признал приемлемой. В диапазоне бери верхнюю границу. Отказ продавца "
        "не отменяет предложение. Не считай цену только продавца, скидку, доставку "
        "и доплату при обмене. Если подходящей цены нет, ответ NONE.")
GAP = "[…]"


@dataclass(frozen=True)
class Prompt:
    index: int
    ids: list[int]
    options: tuple[str, ...]
    clipped: bool
    invisible: int

    def label(self, target):
        if not self.options or target not in (NONE, *self.options):
            return None
        return (NONE, *self.options).index(target)


def occurrences(chat, text):
    for i, (seller, message) in enumerate(chat.messages):
        if not seller:
            pos = message.find(text)
            while pos >= 0:
                yield (i, pos, pos + len(text))
                pos = message.find(text, pos + 1)


def check_options(chat, options):
    if len(set(options)) != len(options) or len(options) >= len(LETTERS):
        raise ValueError("Invalid option count or duplicate")
    for value in options:
        if not value or value != value.strip() or value == NONE or not any(value in s for s in chat.buyer):
            raise ValueError("Invalid buyer option")


def dialogue(chat, options, budget, encode):
    """Keep buyer evidence first, then neighbours. Never inspect a target."""
    rows = chat.messages
    roles = ["Продавец: " if seller else "Покупатель: " for seller, _ in rows]
    texts = [t for _, t in rows]
    full = "\n".join(r + t for r, t in zip(roles, texts))
    if len(encode(full)) <= budget:
        return full, False, 0

    # Start with a representative span per distinct string. Keep chronological order.
    anchors = {}
    mentions = set()
    for value in sorted(options, key=lambda x: (-len(x), x)):
        found = list(occurrences(chat, value))
        mentions.update(i for i, _, _ in found)
        if any(i in anchors and anchors[i][0] <= a and b <= anchors[i][1] for i, a, b in found):
            continue
        i, a, b = found[-1]
        left, right = anchors.get(i, (a, b))
        anchors[i] = min(left, a), max(right, b)

    def render(parts):
        out = []
        prev = -1
        for i in sorted(parts):
            if i > prev + 1:
                out.append(GAP)
            out.append(roles[i] + parts[i])
            prev = i
        if prev < len(rows) - 1:
            out.append(GAP)
        return "\n".join(out)

    def snippet(i, radius):
        left, right = anchors[i]
        a, b = max(0, left - radius), min(len(texts[i]), right + radius)
        return (GAP if a else "") + texts[i][a:b] + (GAP if b < len(texts[i]) else "")

    parts = {}
    for radius in (0, 40, 120, 300):
        for i in sorted(anchors, reverse=True):
            trial = {**parts, i: snippet(i, radius)}
            if len(encode(render(trial))) <= budget:
                parts = trial
    neighbours = {j for i in mentions for j in (i - 1, i + 1)}
    order = sorted(range(len(rows)), key=lambda i: (i not in mentions, i not in neighbours, -i))
    for i in order:
        trial = {**parts, i: texts[i]}
        if len(encode(render(trial))) <= budget:
            parts = trial
    invisible = sum(not any(not rows[i][0] and value in t for i, t in parts.items())
                    for value in options)
    return render(parts), True, invisible


class Formatter:
    def __init__(self, tokenizer, length):
        self.tokenizer = tokenizer
        self.length = length
        sample = tokenizer.apply_chat_template([{"role": "user", "content": "PLACEHOLDER"}],
                                               tokenize=False, add_generation_prompt=True)
        self.start, self.end = sample.split("PLACEHOLDER")
        self.labels = [self.encode(v)[0] for v in LETTERS]
        if len(set(self.labels)) != len(LETTERS) or any(
                self.encode(self.end + v) != self.encode(self.end) + [idx]
                for v, idx in zip(LETTERS, self.labels)):
            raise ValueError("Answer labels must be single tokens after the assistant prompt")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def build(self, index, chat, options):
        check_options(chat, options)
        prefix = f"{self.start}{TASK}\nКатегория: {chat.vertical}\n"
        choices = "\n".join(f"{letter}) {value}" for letter, value in zip(LETTERS, (NONE, *options)))
        suffix = f"\nВарианты:\n{choices}\nОтветь одной буквой.{self.end}"
        budget = self.length - len(self.encode(prefix)) - len(self.encode(suffix)) - 4
        if budget < 32:
            raise ValueError("Options exceed context budget")
        text, clipped, missing = dialogue(chat, options, budget, self.encode)
        ids = self.encode(prefix + text + suffix)
        if len(ids) > self.length:
            raise ValueError("Prompt exceeds maximum length")
        return Prompt(index, ids, tuple(options), clipped, missing)
