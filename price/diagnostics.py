"""Validation probes and paired resampling by vertical."""
import random
from collections import Counter
from statistics import mean

from .baseline import candidates, last_number
from .data import NONE, VERTICALS
from .metric import Counts, evaluate, macro_f1

SEED = 42
REPEATS = 2000


def bootstrap(chats, before, after):
    """Sample outcome triples jointly. Preserve each vertical's size, not label counts."""
    rng = random.Random(SEED)
    by_vertical = {}
    for v in VERTICALS:
        outcomes = Counter()
        for c in chats:
            if c.vertical == v:
                a, b, y = before[c.chat_id], after[c.chat_id], c.target
                outcomes[(y != NONE, a != NONE, a == y != NONE, b != NONE, b == y != NONE)] += 1
        by_vertical[v] = (list(outcomes), list(outcomes.values()), sum(outcomes.values()))
    scores = {v: [] for v in VERTICALS}
    scores.update(macro=[], delta=[])
    for _ in range(REPEATS):
        old, new = [], []
        for v, (events, weights, n) in by_vertical.items():
            sample = Counter(rng.choices(events, weights=weights, k=n))
            t, p0, c0, p1, c1 = [sum(count * event[i] for event, count in sample.items())
                                  for i in range(5)]
            old.append(Counts(p0, t, c0).f1)
            new.append(Counts(p1, t, c1).f1)
            scores[v].append(new[-1])
        scores["macro"].append(mean(new))
        scores["delta"].append(mean(new) - mean(old))
    for name, values in scores.items():
        values.sort()
        yield [name, *(f"{values[int(q * REPEATS)]:.4f}" for q in (.025, .5, .975))]


def baseline_tables(chats, table):
    spans = {c.chat_id: candidates(c.buyer) for c in chats}
    raw = {c.chat_id: (candidates(c.buyer, escapes=False) or [NONE])[-1] for c in chats}
    clean = {c.chat_id: last_number(c.buyer) for c in chats}
    first = {k: (nums or [NONE])[0] for k, nums in spans.items()}
    oracle = {c.chat_id: c.target if c.target in spans[c.chat_id] else NONE for c in chats}
    results = []
    for name, predictions in [("B0 · NONE", dict.fromkeys(spans, NONE)),
                              ("B1 · последнее, только теги", raw),
                              ("B2 · последнее, обе маски", clean),
                              ("B3 · первое, обе маски", first),
                              ("Потолок списка с подсказкой", oracle)]:
        scores = evaluate(chats, predictions)
        results.append([name, *(f"{scores[v].f1:.6f}" for v in VERTICALS), f"{macro_f1(scores):.6f}"])
    yield table("Контрольные правила на val", ["Правило", *VERTICALS, "Macro-F1"], results)
    yield ("Потолок рассчитан с доступом к эталону только для анализа. Если в списке есть "
           "точная строка, берём её, иначе NONE. Это недостижимая на практике идеализация.")
    detail = []
    for v, s in evaluate(chats, clean).items():
        errors = Counter()
        for c in chats:
            y, p = c.target, clean[c.chat_id]
            if c.vertical != v or p == y:
                continue
            if y == NONE:
                errors["extra"] += 1
            elif p == NONE:
                errors["miss"] += 1
            elif y in spans[c.chat_id]:
                errors["selection"] += 1
            else:
                errors["absent"] += 1
        detail.append([v, s.predicted, s.truth, s.correct,
                       f"{s.correct / s.predicted:.4f}", f"{s.correct / s.truth:.4f}",
                       errors["extra"], errors["miss"], errors["selection"], errors["absent"]])
    yield table("Ошибки B2 на val",
                ["Раздел", "P", "T", "C", "Precision", "Recall", "Лишняя", "Пропуск",
                 "Ошибка выбора", "Нет точного кандидата при P+"], detail)
    yield ("Последние четыре столбца разбивают все ошибочные диалоги. В последних двух "
           "предсказана неверная цена при наличии цены в разметке. Это одновременно FP и FN.")
    yield table("Разброс F1 правила B2 и разности B2 − B1 на val",
                ["Показатель", "2.5%", "Медиана", "97.5%"], bootstrap(chats, raw, clean))
    yield (f"Парный бутстрэп по диалогам внутри вертикали, с возвращением, {REPEATS} повторов, "
           f"seed={SEED}. Процентили эмпирического распределения при фиксированных правилах. "
           "Не учитывают сдвиг данных, зависимость похожих чатов и подбор решений.")
