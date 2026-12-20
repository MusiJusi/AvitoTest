"""Conservative exact-boundary correction for independently proposed price spans."""
import argparse
from collections import Counter
import re

from .compare import write_predictions
from .data import NONE, VERTICALS
from .metric import evaluate, macro_f1, read_answer
from .oracle import anchors
from .qfinal_compare import without_q4
from .qfinal_predict import guess, inputs, load_full
from .qsubmission import read_json, sha, validate_llm
from .qtrain import write_json


PLAIN_NUMBER = re.compile(r"[\d\s.,]+")
MONEY_SUFFIX = re.compile(
    r"\s*(?:руб(?:лей|ля|ль)?\.?|р\.?|₽|\$|€|тыс(?:яч(?:а|и)?)?\.?|[кk]|"
    r"млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?)", re.IGNORECASE)


def extends_price(chat, short, long):
    """Only add a currency/scale suffix to precisely the same digit occurrence."""
    return bool(short != NONE and long != NONE and long.startswith(short)
                and long != short and PLAIN_NUMBER.fullmatch(short)
                and MONEY_SUFFIX.fullmatch(long[len(short):])
                and (anchors(chat, short) & anchors(chat, long)))


def correct_boundary(chat, price, proposals):
    if price == NONE:
        return price
    valid = [p for p in proposals if extends_price(chat, price, p)]
    return max([price, *valid], key=len)


def corrected(split):
    chats, ab, ab_hash, directory, source = inputs(split)
    q1 = read_json(source / "choice.json")["scores"]
    q2 = read_json(source / "span.json")["scores"]
    validate_llm("choice", chats, ab, q1)
    validate_llm("span", chats, ab, q2)
    intent = load_full(chats, ab, ab_hash, directory, "intent")
    previous, predictions = {}, {}
    for chat in chats:
        key = chat.chat_id
        old, _ = without_q4(ab[key], q1[key], q2[key], intent[key])
        options = [guess(q1[key]), q2[key]["prediction"], guess(ab[key]["AB-mix"])]
        previous[key] = old
        predictions[key] = correct_boundary(chat, old, options)
    saved = read_answer(directory / "Q3-Q5-gated" / "answer.csv") if split == "test" else previous
    if previous != saved:
        raise ValueError("Q3 + Q5 reconstruction differs from its submitted version")
    counts = Counter(c.vertical for c in chats if predictions[c.chat_id] != previous[c.chat_id])
    print(split, "changes", sum(counts.values()), {v: counts[v] for v in VERTICALS}, flush=True)
    if split == "val":
        print("Before", macro_f1(evaluate(chats, previous)), "after", macro_f1(evaluate(chats, predictions)),
              flush=True)
        fixes = sum(predictions[c.chat_id] == c.target != previous[c.chat_id] for c in chats)
        losses = sum(previous[c.chat_id] == c.target != predictions[c.chat_id] for c in chats)
        print("Fixes", fixes, "new errors", losses, flush=True)
    else:
        output = directory / "Q3-Q5-suffix" / "answer.csv"
        write_predictions(chats, predictions, output)
        write_json(output.parent / "stats.json", dict(rows=len(chats), changed=sum(counts.values()),
                                                      categories=dict(counts), sha256=sha(output)))
        print("Submission", output.resolve(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    corrected(args.split)
