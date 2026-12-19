"""Stage 5 diagnostics on frozen train OOF scores. Never fit a model or read test."""
from collections import Counter, defaultdict
from math import ceil, inf
from pathlib import Path

from .compare import combine, load_folds, winner
from .data import NONE, VERTICALS
from .eda import table
from .metric import evaluate, macro_f1
from .strong import ROOT, load_data, version

FAMILIES = ("modern-joint-384-seed42", "large-joint-384-seed42")
K_VALUES = (1, 2, 3, 5, 10)
HEAD = "AB-mix"
RAW_HEADS = ("A-qa", "B-qa", "A-list", "B-list")


def anchors(chat, value):
    """Absolute positions of every digit of one occurrence, within a buyer turn."""
    digits = [i for i, x in enumerate(value) if x.isdigit()]
    if not digits:
        return set()
    result = set()
    for turn, text in enumerate(chat.buyer):
        left = text.find(value)
        while left >= 0:
            result.add((turn, tuple(left + i for i in digits)))
            left = text.find(value, left + 1)
    return result


def same_amount(chat, guess, *, unique=False):
    """Proxy only. Stored scores identify strings, not occurrences or semantics."""
    if NONE in (chat.target, guess):
        return False
    a, b = anchors(chat, guess), anchors(chat, chat.target)
    return bool(a & b) and (not unique or len(a) == len(b) == 1)


def overlaps(chat, guess):
    """Permissive proxy allowing extra numbers in an overlong span."""
    if NONE in (chat.target, guess):
        return False
    for text in chat.buyer:
        start = text.find(guess)
        while start >= 0:
            target = text.find(chat.target, max(0, start - len(chat.target) + 1))
            while 0 <= target < start + len(guess):
                overlap = text[max(start, target):min(start+len(guess), target+len(chat.target))]
                if any(c.isalnum() for c in overlap):
                    return True
                target = text.find(chat.target, target+1)
            start = text.find(guess, start+1)
    return False


def read_oof(directory):
    chats, val, folds = load_data(directory)
    fp = version(directory)
    results = []
    for family in FAMILIES:
        cfg, scores, _ = load_folds(ROOT / family, chats, folds, val, 3, False, fp)
        if cfg["task"] != "joint" or cfg["model"] != family.split("-")[0]:
            raise ValueError(f"Unexpected checkpoint: {family}")
        results.append(scores)
    return chats, folds, combine(*results)


def decision(scores):
    quote, margin = winner(scores)
    return quote if margin >= 0 else NONE


def gap(scores):
    """Distance to the best alternative, including abstention as a contender."""
    ranked = sorted([0., *scores.values()], reverse=True)
    return ranked[0] - ranked[1] if len(ranked) > 1 else inf


def choices(scores):
    """Every Top-K here excludes NONE. Full means all saved strings."""
    ranked = {h: sorted(s, key=s.get, reverse=True) for h, s in scores.items()}
    for h in ("A-list", "B-list", "A-qa", "B-qa", "A-mix", "B-mix", "AB-qa", HEAD):
        yield h, set(ranked[h])
    for k in K_VALUES:
        yield f"AB-mix Top-{k}", set(ranked[HEAD][:k])
        yield f"Два mix Top-{k}", set(ranked["A-mix"][:k] + ranked["B-mix"][:k])
        yield f"Четыре выхода Top-{k}", {x for h in RAW_HEADS for x in ranked[h][:k]}
    yield "Короткий список", {x for h in (*RAW_HEADS, HEAD) for x in ranked[h][:2]}
    both = set(ranked["A-mix"] + ranked["B-mix"])
    if both != set(ranked[HEAD]) or both != set().union(*ranked.values()):
        raise ValueError("The combined head no longer covers the saved union")


def interventions(chat, scores):
    y = chat.target
    s = scores[HEAD]
    ordered = sorted(s, key=s.get, reverse=True)
    top, margin = winner(s)
    base = decision(s)
    present = y != NONE
    fired = base != NONE
    yield "Контроль, порог 0", base
    yield "Справочно, порог −0,5", top if margin >= -.5 else NONE
    yield "Убрать только ложные цены при NONE", base if present else NONE
    yield "Вернуть пропуски с правильным Top-1", top if y == top else base
    yield "Идеальное наличие цены", top if present else NONE
    yield "Границы, однозначная запись", y if same_amount(chat, base, unique=True) else base
    yield "Границы, любое совпавшее упоминание", y if same_amount(chat, base) else base
    yield "Границы, любое буквенно-цифровое пересечение", y if overlaps(chat, base) else base
    yield "Наличие и границы", (y if same_amount(chat, top) else top) if present else NONE
    for k in (2, 3, 5):
        hit = y in ordered[:k]
        yield f"Ранжирование Top-{k}, решение о NONE заморожено", y if fired and hit else base
        yield f"Наличие и Top-{k}, обязательный ответ", (y if hit else top) if present else NONE
    small = {x for h in RAW_HEADS
             for x in sorted(scores[h], key=scores[h].get, reverse=True)[:2]}
    small.update(ordered[:2])
    yield "Короткий список, решение о NONE заморожено", y if fired and y in small else base
    yield "Наличие и короткий список", (y if y in small else top) if present else NONE
    yield "Любая верная строка из пула при сохранении NONE", y if fired and y in s else base
    yield "Любая верная строка при сохранении NONE", y if fired and present else base


def diagnostics(chats, folds, oof):
    predictions = defaultdict(dict)
    hits, sizes = defaultdict(Counter), Counter()
    routes, errors = defaultdict(dict), Counter()
    relevant = Counter(c.vertical for c in chats if c.target != NONE)
    fold_ids = defaultdict(list)
    for c, f in zip(chats, folds, strict=True):
        fold_ids[f].append(c)
        scores = oof[c.chat_id]
        for name, value in interventions(c, scores):
            predictions[name][c.chat_id] = value
        for name, options in choices(scores):
            hits[name][c.vertical] += int(c.target != NONE and c.target in options)
            sizes[name] += len(options)
        base = decision(scores[HEAD])
        disagree = decision(scores["A-mix"]) != decision(scores["B-mix"])
        uncertain = abs(winner(scores[HEAD])[1]) <= 2
        heads = decision(scores["AB-qa"]) != decision(scores["AB-list"])
        errors[c.vertical] += int(base != c.target)
        for tag, flag in (("Энкодеры расходятся", disagree), ("QA и список расходятся", heads),
                          ("Модуль отступа ≤ 2", uncertain),
                          ("Любое из трёх условий", disagree or uncertain or heads)):
            if flag:
                routes[tag][c.chat_id] = c.target
    per_case = []
    for name, pred in predictions.items():
        scores = evaluate(chats, pred)
        per_case.append([name, *(f"{v.f1:.5f}" for v in scores.values()), f"{macro_f1(scores):.5f}"])
    if per_case[0][-1] != "0.88044":
        raise ValueError("Unexpected baseline")
    coverage = []
    for name, by_v in hits.items():
        t = sum(relevant.values())
        total = sum(by_v.values())
        f1 = [2 * by_v[v] / (by_v[v] + relevant[v]) for v in VERTICALS]
        coverage.append([name, f"{sizes[name]/len(chats):.2f}", *(by_v[v] for v in VERTICALS),
                         total, t-total, f"{total/t:.2%}", f"{sum(f1)/len(f1):.5f}"])
    upper, per_fold = [], []
    for k in K_VALUES:
        name = f"AB-mix Top-{k}"
        vals = [2 * hits[name][v] / (hits[name][v] + relevant[v]) for v in VERTICALS]
        upper.append([name + " и NONE", *(f"{x:.5f}" for x in vals), f"{sum(vals)/4:.5f}"])
    for f, part in sorted(fold_ids.items()):
        row = [f+1]
        for scenario in ("Контроль, порог 0", "Идеальное наличие цены", "Границы, любое совпавшее упоминание",
                         "Ранжирование Top-2, решение о NONE заморожено", "Наличие и Top-2, обязательный ответ"):
            pred = predictions[scenario]
            row.append(f"{macro_f1(evaluate(part, {c.chat_id: pred[c.chat_id] for c in part})):.5f}")
        per_fold.append(row)
    baseline = predictions["Контроль, порог 0"]
    # This diagnostic ranks uncertainty within each held-out fold without seeing labels.
    for pct in (5, 10, 20, 30):
        subset = routes[f"Малый разрыв, {pct}%"]
        for part in fold_ids.values():
            ranked = sorted(part, key=lambda c: gap(oof[c.chat_id][HEAD]))
            subset.update((c.chat_id, c.target) for c in ranked[:ceil(len(part)*pct/100)])
    routing = []
    for name, subset in routes.items():
        rescued = Counter(c.vertical for c in chats if c.chat_id in subset and baseline[c.chat_id] != c.target)
        routing.append([name, len(subset), f"{len(subset)/len(chats):.1%}",
                        *(f"{rescued[v]}/{errors[v]}" for v in VERTICALS),
                        f"{sum(rescued.values())}/{sum(errors.values())}",
                        f"{macro_f1(evaluate(chats, baseline | subset)):.5f}"])
    cols = ["Сценарий", *VERTICALS, "Macro-F1"]
    return "\n\n".join([
        "# Потолки на отложенных частях train · этап 5",
        "Определения и ограничения приведены в [плане](plan5.md). Верхние оценки используют эталон.",
        table("Изменение одного или нескольких решений", cols, per_case),
        table("Идеальный выбор с правом отказа", cols, upper),
        table("Покрытие положительных примеров",
              ["Пул", "Строк на чат", *(f"{v} / {relevant[v]}" for v in VERTICALS),
               "Всего", "Недоступно", "Доля", "F1 с отказом"], coverage),
        table("Стабильность потолков", ["Фолд", "Контроль", "Наличие", "Границы",
                                       "Top-2 при фиксированном NONE", "Наличие и Top-2"], per_fold),
        table("Если исправить все ошибки выбранных диалогов", ["Условие", "N", "Доля", *VERTICALS,
                                                              "Ошибок", "Macro-F1"], routing)
    ]) + "\n"


if __name__ == "__main__":
    report = diagnostics(*read_oof(Path(".")))
    Path("reports/oracle5.md").write_text(report, encoding="utf-8", newline="\n")
