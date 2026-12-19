"""Paired evaluation of frozen Q1 predictions. Uses no external validation targets."""
import argparse
import json
from pathlib import Path

from .compare import compare_answers, pool, predict, winner
from .data import NONE, VERTICALS
from .eda import table
from .metric import evaluate
from .nested import prepare
from .pilot import (CONTROL, REFERENCE, calibrated, error_rows, paired_results, previous,
                    score_row)
from .qdata import OUT, Formatter, digest, prompts, read_ab, tokenizer
from .specialist import shortlist


def read_predictions(path, info, key, chats, ab):
    doc = json.loads(path.read_text(encoding="utf-8"))
    cfg = doc["config"]
    if cfg["train"] != info or cfg["inputs"] != key:
        raise ValueError("Prediction metadata mismatch")
    rows = doc["scores"]
    if set(rows) != {c.chat_id for c in chats}:
        raise ValueError("Prediction IDs do not match C+E")
    for chat in chats:
        scores = rows[chat.chat_id]
        if sorted(scores) != shortlist(ab[chat.chat_id]):
            raise ValueError("Unexpected option set")
    return rows


def evaluate_choices(cal, held, options):
    """Select one threshold per variant using only C, then predict E at both cutoffs."""
    fixed, tuned, cuts = {}, {}, []
    for name, scores in options.items():
        cut = calibrated(cal, [winner(scores[c.chat_id]) for c in cal])
        cuts.append([name, cut])
        held_scores = [winner(scores[c.chat_id]) for c in held]
        for threshold, dest in ((0., fixed), (cut, tuned)):
            dest[name] = {c.chat_id: p for c, p in zip(held, predict(held_scores, threshold), strict=True)}
    return fixed, tuned, cuts


def report(outer, run):
    chats, plan = prepare(outer)
    path = OUT / f"outer{outer}" / run
    info = json.loads((path / "trained.json").read_text(encoding="utf-8"))
    cfg = info["config"]
    fmt = Formatter(tokenizer(), cfg["length"])
    seed = cfg["seed"]
    if digest(path / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Incorrect adapter")
    if prompts(chats, plan, fmt, True, seed)[1] != cfg["inputs"]:
        raise ValueError("Different training scores or split")
    cal = [chats[i] for i in plan.cal]
    held = [chats[i] for i in plan.test]
    ab = read_ab(chats, plan, False)
    options = {CONTROL: {k: row[CONTROL] for k, row in ab.items()}}
    for name, file, reverse in (("Q1", "choice", False), ("Q1 reverse", "reverse", True)):
        inputs, key = prompts(chats, plan, fmt, False, seed, reverse)
        options[name] = read_predictions(path / f"{file}.json", info, key, cal + held, ab)
    options["Q1 TTA"] = {k: pool([v, options["Q1 reverse"][k]]) for k, v in options["Q1"].items()}
    fixed, tuned, cuts = evaluate_choices(cal, held, options)
    prev = previous(held, outer)
    baseline = {k: text if margin >= 0 else NONE for k, (text, margin) in prev.items()}
    header = ["Вариант", *VERTICALS, "Macro-F1"]
    counts = []
    for name, pred in fixed.items():
        for v, c in evaluate(held, pred).items():
            counts.append([name, v, c.predicted, c.truth, c.correct, f"{c.f1:.5f}"])
    clipped = {chats[x.index].chat_id for x in inputs if x.clipped}
    slices = []
    for v in (*VERTICALS, "Все"):
        subset = [c for c in held if v in (c.vertical, "Все")]
        for label, rows in (("Все", subset), ("Обрезан", [c for c in subset if c.chat_id in clipped])):
            ids = [c.chat_id for c in rows]
            a, b = fixed["Q1"], fixed["Q1 reverse"]
            slices.append([v, label, len(rows), sum(a[k] != b[k] for k in ids),
                           *(sum(p[c.chat_id] != c.target for c in rows)
                             for p in (fixed[CONTROL], a, b, fixed["Q1 TTA"]))])
    parts = [f"# Q1 · внешний фолд {outer}",
             table("Фиксированный порог 0", header, [score_row(n, held, p) for n, p in fixed.items()]
                   + [score_row(REFERENCE, held, baseline)]),
             table("Порог по C", header, [score_row(n, held, p) for n, p in tuned.items()]),
             table("Выбранные пороги", ["Вариант", "Порог"], cuts),
             table("Счётчики при пороге 0", ["Вариант", "Раздел", "P", "T", "C", "F1"], counts),
             paired_results(held, fixed[CONTROL], fixed, "Относительно AB-mix · порог 0"),
             paired_results(held, tuned[CONTROL], tuned, "Относительно AB-mix · пороги по C"),
             paired_results(held, baseline, tuned, "Относительно этапа 4 · новые пороги по C"),
             compare_answers(held, fixed[CONTROL], fixed["Q1"], "AB-mix → Q1 · порог 0"),
             table("Ошибки при пороге 0", ["Вариант", "Раздел", "Лишняя", "Пропуск",
                                             "Другая цена", "Всего"], error_rows(held, fixed)),
             table("Ошибки при порогах по C", ["Вариант", "Раздел", "Лишняя", "Пропуск",
                                                "Другая цена", "Всего"], error_rows(held, tuned)),
             table("Смена порядка и число ошибок при пороге 0",
                   ["Раздел", "Диалоги", "N", "Смена ответа", "AB", "Q1", "Обратный", "TTA"], slices)]
    return "\n\n".join(parts)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--run", default="choice42")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(report(args.outer, args.run), encoding="utf-8", newline="\n")
