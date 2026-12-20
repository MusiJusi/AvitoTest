"""Final bounded edits of accepted buyer prices, evaluated against Q3 + Q5 + suffix."""
import argparse
from collections import Counter
from dataclasses import replace
import re

from .compare import combine, pool, write_predictions
from .data import NONE, VERTICALS
from .metric import read_answer
from .models import FOLDS
from .oracle import anchors
from .pilot import paired_results, score_row
from .postprocess import correct_boundary
from .qfinal import OUT
from .qfinal_compare import without_q4
from .qfinal_predict import guess, inputs, intent_margin, load_full
from .qsubmission import RECIPE, read_json, sha, validate_llm
from .qtrain import write_json
from .strong import ROOT


HEADS = ("A-qa", "B-qa", "A-list", "B-list")
MONEY = re.compile(
    r"руб|р\.?$|₽|\$|€|тыс|тыщ|тыр|мил|мл|лям|сот|штук|коп|евро|долл|дирхам|нал|"
    r"^\s*(?:т[иы]|т\.?\s?р|[кk]{1,2}\b|м\b)", re.I)


def trim_extra(chat, price, ab):
    """Shorten only an exact prefix with the same digit positions and encoder support."""
    shorter = guess(ab["AB-mix"])
    if price == NONE or shorter == NONE or not price.startswith(shorter) or price == shorter:
        return price
    tail = price[len(shorter):]
    if not re.search(r"[a-zа-яё]{2}", tail, re.I) or MONEY.search(tail):
        return price
    if not (anchors(chat, price) & anchors(chat, shorter)):
        return price
    if sum(guess(ab[h]) == shorter for h in HEADS) < 2:
        return price
    return shorter


def alternate(chat, price, votes, q4):
    """Allow Q4 to resolve disagreement about the number, preserving presence."""
    candidate = guess(q4)
    if NONE in (price, candidate) or candidate == price or candidate not in votes:
        return price
    old, new = anchors(chat, price), anchors(chat, candidate)
    if not old or not new or old & new:
        return price
    if re.sub(r"\D", "", price) == re.sub(r"\D", "", candidate):
        return price
    return correct_boundary(chat, candidate, votes)


def refine(chat, price, votes, ab, q4):
    shorter = trim_extra(chat, price, ab)
    other = alternate(chat, price, votes, q4)
    return {"control": price, "trim": shorter, "amount": other,
            "combined": shorter if shorter != price else other}


def sources(split):
    chats, ab, ab_hash, directory, source = inputs(split)
    q1 = read_json(source / "choice.json")["scores"]
    q2 = read_json(source / "span.json")["scores"]
    validate_llm("choice", chats, ab, q1)
    validate_llm("span", chats, ab, q2)
    intent, direct, reverse = [load_full(chats, ab, ab_hash, directory, mode)
                               for mode in ("intent", "choice", "reverse")]
    return chats, ab, q1, q2, intent, direct, reverse


def replay(chats, ab, q1, q2, intent, direct, reverse):
    for chat in chats:
        k = chat.chat_id
        votes = [guess(q1[k]), q2[k]["prediction"], guess(ab[k]["AB-mix"])]
        old = without_q4(ab[k], q1[k], q2[k], intent[k])[0]
        blind = replace(chat, target=None)
        price = correct_boundary(blind, old, votes)
        q4 = pool([direct[k], reverse[k]]) if reverse is not None else direct[k]
        variants = refine(blind, price, votes, ab[k], q4)
        yield chat, variants, votes, ab[k], q4, intent_margin(ab[k], intent[k])


def records(split):
    yield from replay(*sources(split))


def sensitivity():
    """Keep Qwen predictions fixed. Each row is a perturbation on the same val set."""
    chats, ab, q1, q2, intent, direct, reverse = sources("val")

    def measure(label, encoders, first, second):
        outputs = {key: {} for key in ("control", "amount", "combined")}
        for chat, variants, *_ in replay(chats, encoders, q1, q2, intent, first, second):
            for name in outputs:
                outputs[name][chat.chat_id] = variants[name]
        base = outputs["control"]
        for name, result in outputs.items():
            fixes = sum(result[c.chat_id] == c.target != base[c.chat_id] for c in chats)
            losses = sum(result[c.chat_id] != c.target == base[c.chat_id] for c in chats)
            print(label, *score_row(name, chats, result), fixes, losses)

    print("Source", "Variant", *VERTICALS, "Macro-F1", "Fixes", "Regressions")
    for fold in range(1, FOLDS + 1):
        pair = combine(*(read_json(ROOT / family / f"fold{fold}-val.json")["scores"]
                         for family in read_json(RECIPE)["families"]))
        measure(f"fold{fold}", pair, direct, reverse)
    measure("direct", ab, direct, None)
    measure("reverse", ab, reverse, None)


def run(split):
    answers = {name: {} for name in ("control", "trim", "amount", "combined")}
    changes = {name: Counter() for name in answers}
    chats = []
    for chat, variants, *_ in records(split):
        chats.append(chat)
        price = variants["control"]
        for name, value in variants.items():
            if (value == NONE) != (price == NONE):
                raise ValueError("Unexpected change in price presence")
            answers[name][chat.chat_id] = value
            if price != value:
                changes[name][chat.vertical] += 1
    for name in answers:
        print(name, dict(changes[name]))
    if split == "val":
        print("Variant", *VERTICALS, "Macro-F1")
        for name, result in answers.items():
            print(*score_row(name, chats, result))
        print(paired_results(chats, answers["control"], answers, "Paired comparison"))
        return
    directory = OUT / split
    previous = directory / "Q3-Q5-suffix/answer.csv"
    if read_answer(previous) != answers["control"]:
        raise ValueError("The previous submission could not be reproduced")
    output = directory / "final/answer.csv"
    write_predictions(chats, answers["combined"], output)
    write_json(output.parent / "stats.json", dict(rows=len(chats), changes=changes,
                                                  baseline=sha(previous), sha256=sha(output)))
    print(output.resolve(), sha(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split", choices=("val", "test"), default="val")
    mode.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    if args.sensitivity:
        sensitivity()
    else:
        run(args.split)
