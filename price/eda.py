"""Regenerate aggregate tables locally. Never write messages, IDs or individual targets."""
import argparse
import hashlib
import itertools
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .baseline import ESCAPE, TAG, candidates, mask_noise
from .data import Chat, NONE, VERTICALS, read_chats, training_subset
from .diagnostics import baseline_tables

SIZES = {"train": 19876, "val": 3621, "test": 3349}


def pct(n, total):
    return f"{100 * n / total:.1f}%" if total else "—"


def quantiles(values):
    ordered = sorted(values)
    return " / ".join(str(ordered[math.ceil(q * len(ordered)) - 1]) for q in (.5, .95, .99, 1))


def table(title, header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join(["## " + title, "", line(header), line(["---"] * len(header)),
                      *map(line, rows)])


def groups(rows):
    for v in VERTICALS:
        yield v, [c for c in rows if c.vertical == v]
    yield "Все", rows


def overview(data):
    totals, structure, noise, length = [], [], [], []
    for split, rows in data.items():
        labels = defaultdict(set)
        for c in rows:
            labels[c.chat_id].add(c.target)
        totals.append([split, len(rows), len(labels), sum(len(x) > 1 for x in labels.values()),
                       len({c.messages for c in rows}), sum(len(c.messages) for c in rows),
                       sum(c.messages[0][0] for c in rows), sum(not c.buyer for c in rows),
                       sum(c.target is not None and c.target.strip() != c.target for c in rows)])
        for v, chats in groups(rows):
            n = len(chats)
            labeled = chats[0].target is not None
            positive = sum(c.target != NONE for c in chats) if labeled else None
            counts = Counter(min(3, len(candidates(c.buyer))) for c in chats)
            structure.append([split, v, n, pct(n, len(rows)), positive if labeled else "—",
                              pct(positive, n) if labeled else "—", pct(n - counts[0], n),
                              *(counts[i] for i in range(4))])
            sizes = [sum(len(t) for _, t in c.messages) for c in chats]
            length.append([split, v, quantiles([len(c.messages) for c in chats]),
                           quantiles([len(c.buyer) for c in chats]), quantiles(sizes),
                           pct(sum(x > 1000 for x in sizes), n)])
        buyers = ["\n".join(c.buyer) for c in rows]
        noise.append([split, sum(bool(TAG.search(t)) for t in buyers),
                      sum(bool(ESCAPE.search(t)) for t in buyers),
                      sum(bool(re.search(r"\d", t)) and not re.search(r"\d", mask_noise(t))
                          for t in buyers),
                      sum(any(re.search(r"\d", mask_noise(t)) for seller, t in c.messages if seller)
                          and not candidates(c.buyer) for c in rows)])
    yield table("Контроль входа", ["Часть", "Строк", "ID", "ID с конфликтом", "Разных диалогов",
                "Реплик", "Начал продавец", "Нет покупателя", "Пробелы/контролы по краям цели"], totals)
    yield ("Диалог здесь — точная упорядоченная последовательность пар (side, text). "
           "Все строки учитываются как получены, включая повторы train. "
           "Проверяются схема CSV, обязательные поля, непустой JSON-массив, "
           "строковый text и логический side. ID читаются строкой.")
    yield table("Состав и число числовых кандидатов у покупателя",
                ["Часть", "Раздел", "N", "Доля", "Цен", "Доля цен", "Есть число", "0", "1", "2", "3+"],
                structure)
    yield ("Кандидат — совпадение регулярного выражения из price/baseline.py после маскирования "
           "тегов и буквальных Unicode-escape. Повторные упоминания считаются отдельно. "
           "В test разметка отсутствует.")
    yield table("Длины, медиана / p95 / p99 / максимум",
                ["Часть", "Раздел", "Реплик", "У покупателя", "Символов в чате", ">1000 симв."], length)
    yield ("Квантили по ближайшему рангу. Символы считаются в исходных текстах без разделителей "
           "и служебных меток ролей. Это не число токенов.")
    yield table("Помехи, число диалогов", ["Часть", "Тег у покупателя", "Escape у покупателя",
                "Все цифры покупателя служебные", "Числа только у продавца после маскирования"], noise)


def template(chat: Chat):
    return tuple(re.sub(r"\s+", " ", re.sub(r"\d+", "#", mask_noise(t).casefold())).strip()
                 for t in chat.buyer)


def overlaps(data):
    keys = [lambda c: c.chat_id, lambda c: c.messages, lambda c: c.buyer, template]
    rows = []
    for a, b in itertools.combinations(data, 2):
        counts = []
        for index, key in enumerate(keys):
            known = {key(c) for c in data[a] if index < 2 or c.buyer}
            counts.append(sum(key(c) in known for c in data[b]))
        rows.append([a, b, *counts])
    yield table("Пересечения", ["A", "B", "ID", "Весь диалог", "Все реплики покупателя",
                "Шаблон покупателя"], rows)
    yield ("Количество строк B с совпадением в A без учёта вертикали. Для двух последних "
           "столбцов исключены пустые списки реплик. Шаблон сохраняет границы реплик, "
           "маскирует служебные вставки и группы цифр, приводит регистр и пробелы. "
           "Общий шаблон может быть обычной короткой фразой.")
    train, val = data["train"], data["val"]
    subset = training_subset(train, val)
    by_id = defaultdict(list)
    for c in train:
        by_id[c.chat_id].append(c)
    repeats = [group for group in by_id.values() if len(group) > 1]
    conflicts = sum(len(set(group)) > 1 for group in repeats)
    clean_prices = {c.target for c in subset}
    unseen = sum(c.target != NONE and c.target not in clean_prices for c in val)
    yield (f"Повторяющихся ID в train — {len(repeats)}, из них с различиями — {conflicts}. "
           f"После объединения полных дублей одного ID, исключения конфликтных ID и пересечений "
           f"с val по ID или переписке остаётся {len(subset)} строк. "
           f"В val у {unseen} положительных диалогов строка цены не встречается среди целей "
           "этой обучающей части ни в одной вертикали. Файлы на диске не изменяются.")


def target_type(y):
    if not re.search(r"\d", y):
        return "words"
    if y.isdecimal():
        return "integer"
    if re.fullmatch(r"[\d\s.,]+", y):
        return "separated"
    return "mixed"


def targets(data):
    formats, matches, context, bins = [], [], [], []
    for split in ("train", "val"):
        for v, rows in groups(data[split]):
            pos = [c for c in rows if c.target != NONE]
            ys = [c.target for c in pos]
            n = len(pos)
            kinds = Counter(map(target_type, ys))
            formats.append([split, v, n, len(set(ys)), *(kinds[k] for k in
                            ("integer", "separated", "mixed", "words")),
                            sum("," in y for y in ys), sum("\xa0" in y for y in ys),
                            sum(y.lower() != y for y in ys), quantiles(list(map(len, ys)))])
            hits = Counter()
            for c in pos:
                y = c.target
                buyer = [y in t for t in c.buyer]
                seller = any(y in t for side, t in c.messages if side)
                hits["buyer"] += any(buyer)
                hits["both"] += any(buyer) and seller
                hits["seller_only"] += not any(buyer) and seller
                hits["neither"] += not any(buyer) and not seller
                hits["many"] += sum(buyer) > 1
                hits["first"] += bool(buyer) and buyer[0]
                hits["last"] += bool(buyer) and buyer[-1]
                nums = candidates(c.buyer)
                hits["found"] += y in nums
                hits["several"] += nums.count(y) > 1
                hits["none"] += not nums
                hits["cut"] += any(buyer) and not any(y in t for t in c.buyer[:1] + c.buyer[-1:])
            matches.append([split, v, n, hits["buyer"], hits["both"], hits["seller_only"],
                            hits["neither"], hits["found"], pct(hits["found"], n),
                            hits["several"], hits["none"]])
            context.append([split, v, n, hits["first"], hits["last"], hits["many"], hits["cut"]])
            all_counts = Counter(min(3, len(candidates(c.buyer))) for c in rows)
            pos_counts = Counter(min(3, len(candidates(c.buyer))) for c in pos)
            bins.append([split, v, *(f"{pos_counts[i]}/{all_counts[i]} ({pct(pos_counts[i], all_counts[i])})"
                                     for i in range(4))])
    yield table("Форматы эталонов с ценой",
                ["Часть", "Раздел", "T", "Разных", "Цифры", "С разделителями", "Прочие с цифрами",
                 "Без цифр", "Запятая", "NBSP", "Верхний регистр", "Длина"], formats)
    yield ("Четыре взаимоисключающих класса идут после «Разных». Разделители — пробельные "
           "символы, точки и запятые. Остальные признаки могут пересекаться. "
           "Длина в символах, медиана / p95 / p99 / максимум.")
    yield table("Где можно найти размеченную цену",
                ["Часть", "Раздел", "T", "Покупатель", "В т. ч. обе роли", "Только продавец", "Нигде",
                 "Среди кандидатов", "Покрытие", "Повтор кандидата", "Нет чисел"], matches)
    yield ("Поиск подстроки чувствителен ко всем символам, включая пробелы. Короткая строка может "
           "войти в более длинное число или тег случайно. Покрытие требует равенства целому "
           "кандидату, это верхняя граница полноты для фиксированного списка.")
    yield table("Позиция точной подстроки у покупателя",
                ["Часть", "Раздел", "T", "Первая", "Последняя", "Несколько реплик", "Только внутри"], context)
    yield ("Первая и последняя реплики могут совпадать. «Только внутри» — число цен, для которых "
           "совпадение есть, но отсутствует на обоих краях.")
    yield table("Доля цен в зависимости от числа кандидатов",
                ["Часть", "Раздел", "0", "1", "2", "3+"], bins)


OFFER = re.compile(
    r"\b(?:забер\w*|возьм\w*|куплю|отда[шд]\w*|предлага\w*|бюджет\w*|максимум\w*)\b",
    re.IGNORECASE,
)


def signals(data):
    markers, comparison = [], []
    for split in ("train", "val"):
        for v, chats in groups(data[split]):
            totals, positives = Counter(), Counter()
            eligible = last = largest = 0
            for c in chats:
                nums = candidates(c.buyer)
                if not nums:
                    continue
                marker = any(OFFER.search(t) for t in c.buyer)
                totals[marker] += 1
                positives[marker] += c.target != NONE
                if len(set(nums)) >= 2 and all(x.isdecimal() for x in nums) and c.target in nums:
                    eligible += 1
                    last += nums[-1] == c.target
                    largest += max(nums, key=int) == c.target
            markers.append([split, v, *(f"{positives[m]}/{totals[m]} ({pct(positives[m], totals[m])})"
                                         for m in (True, False))])
            comparison.append([split, v, eligible, last, largest, eligible - largest])
    yield table("Доля цен в чатах с числами у покупателя",
                ["Часть", "Раздел", "Есть маркер предложения", "Нет маркера"], markers)
    yield ("Маркер в любой реплике покупателя — совпадение с OFFER из price/eda.py "
           "(например, «куплю», «бюджет», «заберу»). Проверяется связь с наличием цены, "
           "без привязки к конкретному числу. Это не оценка F1.")
    yield table("Выбор среди целых чисел при известном наличии ответа в списке",
                ["Часть", "Раздел", "Чатов", "Верно последнее", "Верен максимум", "Ошибок максимума"],
                comparison)
    yield ("Только диалоги с двумя и более различными строками, где все кандидаты состоят "
           "из цифр и эталон точно есть в списке. При равной величине максимум выбирает "
           "первое вхождение. Числа могут иметь разные единицы и смысл. "
           "Срез зависит от разметки и не оценивает качество на всех чатах.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("reports/tables.md"))
    args = parser.parse_args()
    data, hashes = {}, []
    for split, expected in SIZES.items():
        path = args.data / f"{split}.csv"
        data[split] = read_chats(path, labeled=split != "test")
        if len(data[split]) != expected:
            raise ValueError(f"{split}: expected {expected} chats")
        hashes.append([path.name, hashlib.sha256(path.read_bytes()).hexdigest()])
    parts = ["# Статистика данных и диагностика правил", *overview(data), *overlaps(data),
             *targets(data), *signals(data), *baseline_tables(data["val"], table),
             table("SHA-256", ["Файл", "Хеш"], hashes)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
