"""Compare saved out-of-fold MiniLM predictions with the fixed stage 2 pipeline."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .data import NONE, VERTICALS, read_chats, training_subset
from .diagnostics import bootstrap
from .eda import table
from .metric import read_answer, validate_ids
from .models import FOLDS, blend, build, crossfit, fit_predict, fold_ids, top
from .stage2 import HEADER, error_table, mapping, result, slices
from .thresholds import decide, tune


def load_scores(folder, folds, owners):
    """Combine exactly one held-out prediction per training candidate and average val scores."""
    held = folds[owners]
    scores = None
    for fold in range(FOLDS):
        with np.load(folder / f"fold-{fold+1}.npz", allow_pickle=False) as file:
            if not np.array_equal(file["folds"], folds):
                raise ValueError("Saved and current folds differ")
            p = file["scores"]
        if scores is None:
            scores = np.zeros_like(p)
        if p.shape != scores.shape or p.shape[1] != len(held):
            raise ValueError("Inconsistent score arrays")
        if not np.isfinite(p).all() or (p > 1).any() or not np.all((p >= 0) == np.isin(held, [fold, -1])):
            raise ValueError("Missing or non-held-out scores")
        scores[:, held == fold] = p[:, held == fold]
        scores[:, held == -1] += p[:, held == -1] / FOLDS
    return scores


def classical(data, folds):
    models = ("tree", "dialogue")
    scores = blend(crossfit(data, folds, models))
    rows, raw = fit_predict(data, folds >= 0, folds == -1, models)
    scores[rows] = blend(raw)
    return scores


def save_predictions(val, values, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(mapping(val, values).items())
    assert read_answer(path) == mapping(val, values)


def changes(chats, before, after):
    rows = []
    for v in (*VERTICALS, "Все"):
        changed = [(x == c.target, y == c.target) for c, x, y in zip(chats, before, after, strict=True)
                   if x != y and v in (c.vertical, "Все")]
        rows.append([v, len(changed), changed.count((False, True)), changed.count((True, False)),
                     changed.count((False, False))])
    return table("Val · замена CPU на Mix25", ["Раздел", "Изменено", "Исправлено",
                 "Новых ошибок", "Оба ответа неверны"], rows)


def run(directory, folder, destination, with_val):
    val = read_chats(directory / "val.csv", labeled=True)
    train = training_subset(read_chats(directory / "train.csv", labeled=True), val)
    folds = np.r_[fold_ids(train), np.full(len(val), -1)]
    data = build(train + val, expanded=True)
    neural = load_scores(folder, folds, data.owner)
    cpu = classical(data, folds)
    n = len(train)
    rows = []
    selected = {"CPU": top(data, cpu)}
    for i, scores in enumerate(neural, 1):
        for name, p in (("MiniLM", scores), ("Mix", .75*scores + .25*cpu)):
            best, choice = top(data, p)
            values = np.where(best[:n] >= .35, choice[:n], NONE)
            rows.append(result(train, values, f"{name} {i}"))
            if i == len(neural):
                selected[name] = best, choice
    best, choice = selected["CPU"]
    rows.insert(0, result(train, np.where(best[:n] >= .35, choice[:n], NONE), "CPU"))
    weights = []
    for weight in (0., .25, .50, .75, 1.):
        best, choice = top(data, weight*neural[-1] + (1-weight)*cpu)
        if weight == .25:
            selected["Mix25"] = best, choice
        values = np.where(best[:n] >= .35, choice[:n], NONE)
        weights.append(result(train, values, f"{weight:.2f}"))
    detailed = []
    for f in range(FOLDS):
        ids = np.flatnonzero(folds == f)
        group = [train[j] for j in ids]
        for label, (best, choice) in selected.items():
            out = np.where(best[ids] >= .35, choice[ids], NONE)
            detailed.append(result(group, out, f"{label}, фолд {f+1}"))
    parts = ["# MiniLM · оценка кандидатов",
             table("OOF · порог 0,35, номер эпохи", HEADER, rows),
             table("OOF · последняя эпоха", HEADER, detailed),
             table("Разведочное сравнение весов MiniLM на OOF, порог 0,35",
                   ["Вес", *VERTICALS, "Macro-F1"], weights)]
    validation, cutrows = {}, []
    for name, (best, choice) in selected.items():
        cuts = tune(train, best[:n], choice[:n], np.ones(n, dtype=bool))
        cutrows.append([name, *[f"{t:.2f}" for t in cuts["separate"]]])
        if with_val:
            validation[name] = decide(val, best[n:], choice[n:], cuts["separate"])
    parts.append(table("Пороги, подобранные по OOF для val", ["Модель", *VERTICALS], cutrows))
    if with_val:
        rows, intervals = [], []
        for name in ("CPU", "MiniLM", "Mix", "Mix25"):
            values = validation[name]
            rows.append(result(val, values, name))
            path = folder / f"{name}-val.csv"
            save_predictions(val, values, path)
            validate_ids(val, read_answer(path))
        parts.append(table("Val · последняя эпоха", HEADER, rows))
        for a, b in [("CPU", "MiniLM"), ("CPU", "Mix"), ("MiniLM", "Mix"), ("CPU", "Mix25")]:
            paired = list(bootstrap(val, mapping(val, validation[a]), mapping(val, validation[b])))
            intervals.append([f"{b} − {a}", *paired[-1][1:]])
        parts.append(table("Парные разности на val", ["Δ macro-F1", "2.5%", "Медиана", "97.5%"],
                           intervals))
        for name in ("MiniLM", "Mix", "Mix25"):
            parts.append(error_table(f"Val · {name}", val, validation[name]))
        parts.append(changes(val, validation["CPU"], validation["Mix25"]))
        parts.append(slices(val, validation["Mix25"]))
        parts.append("Последний срез рассчитан для Mix25.")
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--scores", type=Path, default=Path("artifacts/minilm"))
    parser.add_argument("--out", type=Path, default=Path("reports/stage3-tables.md"))
    parser.add_argument("--with-val", action="store_true")
    args = parser.parse_args()
    run(args.data, args.scores, args.out, args.with_val)
