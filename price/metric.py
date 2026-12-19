"""Stepik exact-price macro-F1 and answer.csv validation."""
import argparse
import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .data import Chat, NONE, VERTICALS, read_chats


@dataclass
class Counts:
    predicted: int = 0
    truth: int = 0
    correct: int = 0

    @property
    def f1(self) -> float:
        total = self.predicted + self.truth
        if not total:
            raise ValueError("Undefined F1: no positive labels or predictions")
        return 2 * self.correct / total


def read_answer(path: Path) -> dict[str, str]:
    predictions = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Expected header chat_id,target_price")
        for row in reader:
            if len(row) != 2 or not all(field.strip() for field in row):
                raise ValueError(f"Invalid fields on line {reader.line_num}")
            key, value = row
            if key in predictions:
                raise ValueError(f"Duplicate prediction on line {reader.line_num}")
            if value != NONE and value.strip().upper() == NONE:
                raise ValueError(f"Use literal NONE on line {reader.line_num}")
            predictions[key] = value
    return predictions


def validate_ids(chats: Iterable[Chat], predictions: Mapping[str, str]) -> None:
    ids = set()
    for chat in chats:
        if chat.chat_id in ids:
            raise ValueError("Duplicate reference ID")
        ids.add(chat.chat_id)
    missing = ids - predictions.keys()
    extra = predictions.keys() - ids
    if missing or extra:
        raise ValueError(f"ID mismatch: {len(missing)} missing, {len(extra)} extra")
    if any(not isinstance(p, str) or not p.strip() for p in predictions.values()):
        raise ValueError("Expected non-empty price strings or NONE")


def evaluate(chats: list[Chat], predictions: Mapping[str, str]) -> dict[str, Counts]:
    validate_ids(chats, predictions)
    scores = {v: Counts() for v in VERTICALS}
    for chat in chats:
        y = chat.target
        if not isinstance(y, str) or not y.strip():
            raise ValueError("Missing reference")
        p = predictions[chat.chat_id]
        counts = scores[chat.vertical]
        counts.truth += y != NONE
        counts.predicted += p != NONE
        counts.correct += p != NONE and p == y
    return scores


def macro_f1(scores: Mapping[str, Counts]) -> float:
    return mean(scores[v].f1 for v in VERTICALS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="val.csv or test.csv")
    parser.add_argument("answer", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Unlabeled reference")
    args = parser.parse_args()
    chats = read_chats(args.reference, labeled=not args.check_only)
    predictions = read_answer(args.answer)
    if args.check_only:
        validate_ids(chats, predictions)
        print(f"Valid format and IDs: {len(chats)} rows")
        return
    scores = evaluate(chats, predictions)
    for v, c in scores.items():
        print(f"{v}: P={c.predicted} T={c.truth} C={c.correct} F1={c.f1:.6f}")
    print(f"macro-F1={macro_f1(scores):.6f}")


if __name__ == "__main__":
    main()
