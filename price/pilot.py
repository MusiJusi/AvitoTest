"""Frozen comparisons for the intent and verification pilot. Only C selects cutoffs."""
import argparse
from collections import defaultdict
from pathlib import Path

from .nested import all_scores, prepare, read_scores
from .specialist import shortlist
from .compare import (choose_threshold, combine, compare_answers, pool, predict, read_run, winner)
from .data import NONE, VERTICALS
from .eda import table
from .metric import evaluate, macro_f1
from .oracle import FAMILIES
from .strong import ROOT, version

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CONTROL = "AB-mix"
PRIMARY = "AB + Verify"
REFERENCE = "Этап 4 · 80% train"
HEADS = ("A-qa", "B-qa", "A-list", "B-list", "A-mix", "B-mix", "AB-mix")


def candidate_features(chat, row, text):
    features = [float(chat.vertical == v) for v in VERTICALS]
    features += [float(any(x.isdigit() for x in text)), np.log1p(len(text)),
                 np.log1p(len(chat.messages)), np.log1p(len(row["AB-list"]))]
    for head in HEADS:
        values = row[head]
        score = max(-15., min(15., values.get(text, -15.)))
        other = max((x for t, x in values.items() if t != text), default=-15.)
        other = max(-15., min(15., other))
        features += [float(text in values), score, other, score - max(0., other),
                     float(text == winner(values)[0])]
    return features


def stack(chats, plan, oof, intent):
    """Fit on inner out-of-fold predictions from D. Never access targets from C or E."""
    x, y, z, owners = [], [], [], []
    for is_train, ids in ((True, plan.dev), (False, plan.cal + plan.test)):
        for i in ids:
            c = chats[i]
            key = c.chat_id
            row = oof[key]
            for t in shortlist(row):
                features = candidate_features(c, row, t)
                features.append(intent[key])
                if is_train:
                    x.append(features)
                    y.append(int(t == c.target))
                else:
                    z.append(features)
                    owners.append((key, t))
    results = {}
    for name, end in (("Stack", -1), ("Stack + Intent", None)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=10., max_iter=1000))
        with threadpool_limits(limits=1):
            clf.fit(np.asarray(x)[:, :end], y)
            logits = clf.decision_function(np.asarray(z)[:, :end])
        options = defaultdict(dict)
        for (key, text), margin in zip(owners, logits, strict=True):
            options[key][text] = float(margin)
        results[name] = options
    return results


def calibrated(cal, values):
    """No outer labels or scores are passed to threshold selection."""
    return choose_threshold(cal, values, np.ones(len(cal), dtype=bool))


def candidates(chats, plan, intent_only=False):
    load = read_scores if intent_only else all_scores
    ab = combine(load(chats, plan, "modern"), load(chats, plan, "large"))
    intent = load(chats, plan, "intent")
    extra = {}
    if not intent_only:
        extra = stack(chats, plan, ab, intent)
        extra["Verify"] = read_scores(chats, plan, "verify")
        extra["Hard"] = read_scores(chats, plan, "hard")
    options = defaultdict(list)
    for i in plan.cal + plan.test:
        key = chats[i].chat_id
        scores = ab[key][CONTROL]
        value, margin = winner(scores)
        options[CONTROL].append((value, margin))
        options["Intent"].append((value, intent[key] if value != NONE else -np.inf))
        options["AB + Intent"].append((value, .5*(margin+intent[key])))
        for name, values in extra.items():
            row = values.get(key, {})
            if set(row) != set(shortlist(ab[key])):
                raise ValueError(f"{name} and ensemble disagree on options")
            options[name].append(winner(row))
            if name in ("Verify", "Hard"):
                options["AB + " + name].append(winner(pool([scores, row])))
    return options


def previous(part, outer):
    scores = []
    for family in FAMILIES:
        path = ROOT / family / f"fold{outer}-e3.json"
        _, values = read_run(path, part, outer, version(Path(".")))
        scores.append(values)
    merged = combine(*scores)
    return {c.chat_id: winner(merged[c.chat_id][CONTROL]) for c in part}


def score_row(name, chats, pred):
    scores = evaluate(chats, pred)
    return [name, *(f"{s.f1:.5f}" for s in scores.values()), f"{macro_f1(scores):.5f}"]


def evaluate_fold(chats, plan, intent_only=False):
    options = candidates(chats, plan, intent_only)
    cal = [chats[i] for i in plan.cal]
    held = [chats[i] for i in plan.test]
    cuts, fixed, tuned = [], {}, {}
    for name, values in options.items():
        cut = calibrated(cal, values[:len(cal)])
        cuts.append([name, cut])
        for dest, threshold in ((fixed, 0.), (tuned, cut)):
            result = predict(values[len(cal):], threshold)
            dest[name] = {c.chat_id: t for c, t in zip(held, result, strict=True)}
    prev = previous(held, plan.outer)
    fixed[REFERENCE] = {k: t if m >= 0 else NONE for k, (t, m) in prev.items()}
    return held, cuts, fixed, tuned


def group_bootstrap(chats, a, b, repeats=2000):
    """Resample whole exact-message groups within vertical, paired across models."""
    rng = np.random.default_rng(42)
    deltas = []
    for v in VERTICALS:
        groups = defaultdict(lambda: np.zeros(5, dtype=np.int64))
        for c in chats:
            if c.vertical != v:
                continue
            y, p, q = c.target, a[c.chat_id], b[c.chat_id]
            groups[c.messages] += [y != NONE, p != NONE, q != NONE, y == p != NONE, y == q != NONE]
        # Sampling group types by frequency equals resampling their individual groups.
        matrix, counts = np.unique(list(groups.values()), axis=0, return_counts=True)
        sampled = rng.multinomial(len(groups), counts/len(groups), size=repeats)
        t, pa, pb, ca, cb = (sampled @ matrix).T
        deltas.append(2*cb/(pb+t) - 2*ca/(pa+t))
    return np.quantile(np.mean(deltas, axis=0), [.025, .975])


def error_rows(chats, predictions):
    rows = []
    for name, pred in predictions.items():
        for v in VERTICALS:
            pairs = [(c.target, pred[c.chat_id]) for c in chats if c.vertical == v]
            extra = sum(y == NONE != p for y, p in pairs)
            missed = sum(y != NONE == p for y, p in pairs)
            wrong = sum(y != p and NONE not in (y, p) for y, p in pairs)
            rows.append([name, v, extra, missed, wrong, extra+missed+wrong])
    return rows


def paired_results(chats, baseline, alternatives, title):
    rows = []
    before = macro_f1(evaluate(chats, baseline))
    for model, p in alternatives.items():
        if p is baseline:
            continue
        gain = sum(p[c.chat_id] == c.target != baseline[c.chat_id] for c in chats)
        loss = sum(baseline[c.chat_id] == c.target != p[c.chat_id] for c in chats)
        delta = macro_f1(evaluate(chats, p)) - before
        lo, hi = group_bootstrap(chats, baseline, p)
        rows.append([model, gain, loss, f"{delta:+.5f}", f"{lo:+.5f}", f"{hi:+.5f}"])
    return table(title, ["Вариант", "Исправлено", "Новых ошибок", "Δ", "2,5%", "97,5%"], rows)


def report(outers, intent_only=False):
    chats, fixed, tuned = [], defaultdict(dict), defaultdict(dict)
    cuts, fold_rows = [], []
    for outer in outers:
        part, limits, base, calibrated_preds = evaluate_fold(*prepare(outer), intent_only)
        cuts += [[outer, *row] for row in limits]
        chats.extend(part)
        for name, pred in base.items():
            row = score_row(name, part, pred)
            fold_rows.append([outer, *row])
            fixed[name].update(pred)
            if name in calibrated_preds:
                tuned[name].update(calibrated_preds[name])
    header = ["Вариант", *VERTICALS, "Macro-F1"]
    parts = [f"# Этап 5 · внешние фолды {', '.join(map(str, outers))}",
             table("Фиксированный порог 0", header, [score_row(n, chats, p) for n, p in fixed.items()]),
             table("Порог по C", header, [score_row(n, chats, p) for n, p in tuned.items()]),
             table("Пороги по C", ["Фолд", "Вариант", "Порог"], cuts)]
    if len(outers) > 1:
        parts.append(table("Внешние части · порог 0", ["Фолд", *header], fold_rows))
    parts.append(paired_results(chats, fixed[CONTROL], fixed, "Относительно AB-mix · порог 0"))
    parts.append(paired_results(chats, tuned[CONTROL], tuned, "Относительно AB-mix · пороги по C"))
    parts.append(paired_results(chats, fixed[REFERENCE], tuned,
                                "Относительно этапа 4 с порогом 0 · новые пороги по C"))
    key = "Intent" if intent_only else PRIMARY
    parts.append(compare_answers(chats, fixed[CONTROL], fixed[key], f"{CONTROL} → {key} · порог 0"))
    parts.append(table("Ошибки при пороге 0", ["Вариант", "Раздел", "Лишняя", "Пропуск",
                                               "Другая цена", "Всего"], error_rows(chats, fixed)))
    parts.append(table("Ошибки при порогах по C", ["Вариант", "Раздел", "Лишняя", "Пропуск",
                                                  "Другая цена", "Всего"], error_rows(chats, tuned)))
    return "\n\n".join(parts)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, nargs="+", default=[1])
    parser.add_argument("--intent-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(args.outer, args.intent_only), encoding="utf-8", newline="\n")
