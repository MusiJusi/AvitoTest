"""Frozen Q3 evaluation of complementary direct extraction and listwise selection."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .compare import pool, predict, winner
from .data import NONE, VERTICALS
from .eda import table
from .metric import validate_ids
from .nested import prepare
from .pilot import CONTROL, REFERENCE, error_rows, paired_results, previous, score_row
from .qdata import OUT, Formatter, digest, prompts, read_ab, tokenizer
from .qreport import evaluate_choices, read_predictions
from .qspan import SpanFormatter, prepare_rows, valid_answer


def vote(*answers):
    """Tie priority follows the argument order."""
    return Counter(answers).most_common(1)[0][0]


def log_pool(choice, base):
    """Equal geometric pooling, normalized on the shortlist including NONE."""
    if not choice.keys() <= base.keys():
        raise ValueError("AB-mix is missing a shortlist option")
    return {p: .5 * (m + base[p]) for p, m in choice.items()}


def load_choice(chats, plan, ab, tok, run):
    path = OUT / f"outer{plan.outer}" / run
    info = json.loads((path / "trained.json").read_text("utf-8"))
    cfg = info["config"]
    fmt = Formatter(tok, cfg["length"])
    seed = cfg["seed"]
    if digest(path / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Incorrect choice adapter")
    if prompts(chats, plan, fmt, True, seed)[1] != cfg["inputs"]:
        raise ValueError("Different training scores or split")
    held = [chats[i] for i in plan.cal + plan.test]
    predictions = []
    for reverse, name in ((False, "choice"), (True, "reverse")):
        _, key = prompts(chats, plan, fmt, False, seed, reverse)
        predictions.append(read_predictions(path / f"{name}.json", info, key, held, ab))
    return predictions


def load_span(chats, plan, tok, run):
    path = OUT / f"outer{plan.outer}" / run
    info = json.loads((path / "trained.json").read_text("utf-8"))
    cfg = info["config"]
    if digest(path / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Incorrect span adapter")
    fmt = SpanFormatter(tok, cfg["length"])
    if prepare_rows(chats, plan, fmt, True, cfg["seed"])[2] != cfg["inputs"]:
        raise ValueError("Wrong span training inputs")
    _, _, key, _ = prepare_rows(chats, plan, fmt, False, cfg["seed"])
    doc = json.loads((path / "span.json").read_text("utf-8"))
    if doc["config"]["train"] != info or doc["config"]["inputs"] != key:
        raise ValueError("Wrong span inference inputs")
    held = [chats[i] for i in plan.cal + plan.test]
    rows = doc["scores"]
    pred = {k: v["prediction"] for k, v in rows.items()}
    validate_ids(held, pred)
    if any(not valid_answer(c, pred[c.chat_id]) for c in held):
        raise ValueError("Invalid source in direct extraction")
    return pred, rows


def combine_answers(answers, direct):
    answers["Q2"] = direct
    answers["Vote Q1, Q2, AB"] = {k: vote(p, direct[k], answers[CONTROL][k])
                                  for k, p in answers["Q1"].items()}
    return answers


def oracle(chats, predictions, options, direct):
    sources = {"Top1 AB, Q1, Q2": lambda k: {predictions[n][k] for n in (CONTROL, "Q1", "Q2")},
               "Q1 list": lambda k: set(options[k]),
               "Q1 list + Q2": lambda k: set(options[k]) | {direct[k]}}
    return {name: {c.chat_id: c.target if c.target in values(c.chat_id) else NONE for c in chats}
            for name, values in sources.items()}


def report(outer, choice_run, span_run):
    chats, plan = prepare(outer)
    tok = tokenizer()
    ab = read_ab(chats, plan, False)
    first, reverse = load_choice(chats, plan, ab, tok, choice_run)
    direct, raw = load_span(chats, plan, tok, span_run)
    base = {k: row[CONTROL] for k, row in ab.items()}
    tta = {k: pool([v, reverse[k]]) for k, v in first.items()}
    options = {CONTROL: base, "Q1": first, "Q1 TTA": tta,
               "Q1 + AB logpool": {k: log_pool(v, base[k]) for k, v in first.items()},
               "Q1 TTA + AB logpool": {k: log_pool(v, base[k]) for k, v in tta.items()}}
    cal = [chats[i] for i in plan.cal]
    held = [chats[i] for i in plan.test]
    fixed, tuned, cuts = evaluate_choices(cal, held, options)
    d = {c.chat_id: direct[c.chat_id] for c in held}
    combine_answers(fixed, d)
    combine_answers(tuned, d)
    prev = previous(held, outer)
    baseline = dict(zip(prev, predict(list(prev.values()), 0.), strict=True))
    ideal = oracle(held, fixed, first, d)
    header = ["Вариант", *VERTICALS, "Macro-F1"]
    extra = []
    for v in (*VERTICALS, "Все"):
        rows = [c for c in held if v in (c.vertical, "Все")]
        outside = [c for c in rows if d[c.chat_id] != NONE and d[c.chat_id] not in first[c.chat_id]]
        extra.append([v, len(rows), sum(raw[c.chat_id]["invalid"] for c in rows),
                      sum(not raw[c.chat_id]["ended"] for c in rows), len(outside),
                      sum(d[c.chat_id] == c.target for c in outside)])
    parts = [f"# Q3 · внешний фолд {outer}",
             table("Фиксированный порог", header, [score_row(n, held, p) for n, p in fixed.items()]
                   + [score_row(REFERENCE, held, baseline)]),
             table("Пороги по C", header, [score_row(n, held, p) for n, p in tuned.items()]),
             table("Пороги", ["Вариант", "Порог"], cuts),
             paired_results(held, fixed[CONTROL], fixed, "Относительно AB-mix · порог 0"),
             paired_results(held, tuned[CONTROL], tuned, "Относительно AB-mix · пороги по C"),
             paired_results(held, baseline, tuned, "Относительно этапа 4"),
             table("Oracle при доступном NONE", header, [score_row(n, held, p) for n, p in ideal.items()]),
             table("Прямое извлечение", ["Раздел", "N", "Невалидный ответ", "Без EOS",
                                       "Новая цена вне списка", "Из них точные"], extra),
             table("Ошибки при пороге 0", ["Вариант", "Раздел", "Лишняя", "Пропуск",
                                          "Другая цена", "Всего"], error_rows(held, fixed))]
    return "\n\n".join(parts)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--choice-run", default="choice42")
    parser.add_argument("--span-run", default="span42")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(report(args.outer, args.choice_run, args.span_run), encoding="utf-8", newline="\n")
