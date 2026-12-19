"""Reproduce the CPU experiments and optionally evaluate the chosen rule on val."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .baseline import last_number
from .data import NONE, VERTICALS, read_chats, training_subset
from .diagnostics import bootstrap
from .eda import table
from .features import extract
from .metric import evaluate, macro_f1, read_answer
from .models import FOLDS, blend, build, crossfit, fit_predict, fold_ids, top
from .thresholds import decide, nested, tune

HEADER = ["Вариант", *VERTICALS, "Macro-F1"]


def mapping(chats, values):
    return {c.chat_id: y for c, y in zip(chats, values, strict=True)}


def result(chats, values, name):
    scores = evaluate(chats, mapping(chats, values))
    row = [name, *(f"{s.f1:.5f}" for s in scores.values()), f"{macro_f1(scores):.5f}"]
    print(*row, flush=True)
    return row


def coverage(chats, expanded):
    rows = []
    for v in VERTICALS:
        group = [c for c in chats if c.vertical == v]
        total = sum(c.target != NONE for c in group)
        spans = [[s.value for s in extract(c, expanded)] for c in group]
        hits = sum(c.target in candidates for c, candidates in zip(group, spans))
        rows.append(["+" if expanded else "B2", v, sum(map(len, spans)), total, hits,
                     f"{hits / total:.2%}"])
    return rows


def errors(chats, values):
    rows = []
    for v, s in evaluate(chats, mapping(chats, values)).items():
        counts = Counter()
        for c, p in zip(chats, values):
            if c.vertical != v or p == c.target:
                continue
            if c.target == NONE:
                counts["extra"] += 1
            elif c.target not in {x.value for x in extract(c, True)}:
                counts["absent"] += 1
            elif p == NONE:
                counts["abstain"] += 1
            else:
                counts["choice"] += 1
        rows.append([v, s.predicted, s.truth, s.correct, f"{s.correct/s.predicted:.4f}",
                     f"{s.correct/s.truth:.4f}", counts["extra"], counts["absent"],
                     counts["abstain"], counts["choice"]])
    return rows


def error_table(title, chats, values):
    return table(title, ["Раздел", "P", "T", "C", "Precision", "Recall", "Лишняя",
                         "Нет кандидата", "Отказ при наличии", "Выбор"], errors(chats, values))


def slices(chats, values):
    rows = []
    for v in VERTICALS:
        counts = Counter()
        for c, p in zip(chats, values):
            if c.vertical != v:
                continue
            n = len(set(x.value for x in extract(c, True)))
            group = min(n, 2)
            counts[group, "total"] += 1
            counts[group, "errors"] += p != c.target
        rows.append([v, *(f"{counts[k, 'errors']} / {counts[k, 'total']}" for k in range(3))])
    return table("Val · ошибки / чаты по числу разных строк-кандидатов",
                 ["Раздел", "0", "1", "2+"], rows)


def cutoff_row(name, cuts):
    return [name, f"{cuts['common'][0]:.3f}", *(f"{x:.3f}" for x in cuts["separate"])]


def experiment(train, val, output, policy):
    start = perf_counter()
    folds = fold_ids(train)
    fold_rows = []
    for i in range(FOLDS):
        part = [c for c, f in zip(train, folds) if f == i]
        fold_rows.append([i + 1, len(part), *(sum(c.vertical == v and c.target != NONE for c in part)
                                               for v in VERTICALS)])
    parts = ["# Классические модели · результаты на CPU",
             table("Фолды и число положительных примеров", ["Фолд", "Строк", *VERTICALS], fold_rows),
             table("Покрытие на очищенном train", ["Список", "Раздел", "Кандидатов", "T", "Есть цель",
                   "Полнота"], coverage(train, False) + coverage(train, True))]
    rows = [result(train, [last_number(c.buyer) for c in train], "B2")]
    for expanded in (False, True):
        data = build(train, expanded)
        raw = crossfit(data, folds, ("linear", "dialogue", "local", "tree"))
        raw["blend"] = blend(raw)
        for name, scores in raw.items():
            best, choice = top(data, scores)
            for cutoff in (.50, .35):
                label = f"{'+' if expanded else 'B2'} {name} {cutoff:.2f}"
                rows.append(result(train, np.where(best >= cutoff, choice, NONE), label))
    parts.append(table("OOF · фиксированные пороги", HEADER, rows))
    tuned, cuts = nested(data, folds, raw["blend"])
    final = tune(train, *top(data, raw["blend"]), np.ones(len(train), dtype=bool))
    parts.append(table("Пороги из внутренних прогнозов", ["Внешний фолд", "Общий", *VERTICALS],
                       [cutoff_row(i+1, c) for i, c in enumerate(cuts)] + [cutoff_row("Весь train", final)]))
    rows = [result(train, values, name) for name, values in tuned.items()]
    parts.append(table("OOF · вложенный подбор порогов для + blend", HEADER, rows))
    rows = []
    for i in range(FOLDS):
        group = [c for c, f in zip(train, folds) if f == i]
        rows.append(result(group, tuned[policy][folds == i], f"{policy} {i+1}"))
    parts.append(table("Проверка по фолдам", HEADER, rows))
    parts.append(error_table(f"OOF · ошибки {policy}", train, tuned[policy]))
    strict = fold_ids(train, by_template=True)
    other, _ = nested(data, strict, blend(crossfit(data, strict, ("dialogue", "tree"))))
    parts.append(table("OOF · группировка по шаблону покупателя", HEADER,
                       [result(train, x, name) for name, x in other.items()]))
    print(f"CV complete in {perf_counter()-start:.1f} s", flush=True)
    if val:
        combined = build(train + val, True)
        mask = np.arange(len(combined.chats)) < len(train)
        ids, scores = fit_predict(combined, mask, ~mask, ("dialogue", "tree"))
        scores["blend"] = blend(scores)
        predictions = {}
        for name, p in scores.items():
            all_scores = np.full(len(combined.owner), -1.)
            all_scores[ids] = p
            best, choice = top(combined, all_scores)
            predictions[name] = np.where(best[~mask] >= .35, choice[~mask], NONE)
            if name == "blend":
                values = decide(val, best[~mask], choice[~mask], final[policy])
        predictions[policy] = values
        parts.append(table("Val · фиксированные модели 0.35 и выбранная стратегия", HEADER,
                           [result(val, x, name) for name, x in predictions.items()]))
        parts.append(error_table(f"Val · ошибки {policy}", val, values))
        parts.append(slices(val, values))
        intervals = []
        for name in ("tree", "dialogue", "blend"):
            paired = list(bootstrap(val, mapping(val, predictions[name]), mapping(val, values)))
            if not intervals:
                intervals.extend(paired[:-1])
            intervals.append([f"Δ к {name} 0.35", *paired[-1][1:]])
        parts.append(table("Val · 2 000 парных повторов", ["F1", "2.5%", "Медиана", "97.5%"],
                           intervals))
        path = Path("artifacts/val_predictions.csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "target_price"])
            writer.writerows(mapping(val, values).items())
        assert read_answer(path) == mapping(val, values)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print(f"Total {perf_counter()-start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("reports/stage2-tables.md"))
    parser.add_argument("--policy", choices=("common", "separate", "shrink"), default="separate")
    parser.add_argument("--with-val", action="store_true")
    args = parser.parse_args()
    val = read_chats(args.data / "val.csv", labeled=True)
    train = training_subset(read_chats(args.data / "train.csv", labeled=True), val)
    experiment(train, val if args.with_val else [], args.out, args.policy)


if __name__ == "__main__":
    main()
