"""Fixed pilot and five-fold evaluation for Russian encoders. No data downloads."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import NONE, VERTICALS, read_chats, training_subset
from .diagnostics import bootstrap
from .dialogs import DialogTokenizer, answers
from .eda import table
from .metric import evaluate, macro_f1, read_answer
from .models import FOLDS, fold_ids
from .stage2 import HEADER, mapping, result
from .features import extract
from .strong import HEADS, ROOT, version

GRID = np.arange(-4, 4.01, .5)


def read_run(path, split, fold, fingerprint):
    doc = json.loads(path.read_text(encoding="utf-8"))
    cfg = doc["config"]
    if cfg["version"] != fingerprint or cfg["fold"] != fold:
        raise ValueError(f"{path}: wrong dataset or fold")
    if set(doc["scores"]) != {chat.chat_id for chat in split}:
        raise ValueError(f"{path}: unexpected chat IDs")
    return cfg, doc["scores"]


def choose_threshold(chats, best, keep):
    """Single threshold shared across all categories. Break ties toward zero."""
    selected = np.flatnonzero(keep)
    scores = np.array([best[i][1] for i in selected])
    correct = np.array([best[i][0] == chats[i].target != NONE for i in selected])
    truth = np.array([chats[i].target != NONE for i in selected])
    vert = np.array([chats[i].vertical for i in selected])
    curves = []
    for v in VERTICALS:
        group = vert == v
        count = truth[group].sum()
        if not count:
            raise ValueError("Missing validation stratum")
        accepted = scores[group, None] >= GRID
        curves.append(2 * (accepted & correct[group, None]).sum(axis=0) / (count+accepted.sum(axis=0)))
    avg = np.mean(curves, axis=0)
    return float(GRID[max(range(len(GRID)), key=lambda k: (avg[k], -abs(GRID[k])))])


def winner(scores):
    return max(scores.items(), key=lambda p: p[1], default=(NONE, -np.inf))


def predict(best, threshold):
    return [text if margin >= threshold else NONE for text, margin in best]


def compare_answers(chats, previous, current, title):
    rows = []
    for v in [*VERTICALS, "Все"]:
        a = b = both = 0
        for chat in chats:
            if v not in (chat.vertical, "Все"):
                continue
            x, y = previous[chat.chat_id], current[chat.chat_id]
            if x != y:
                a += int(y == chat.target)
                b += int(x == chat.target)
                both += int(chat.target not in (x, y))
        rows.append([v, a+b+both, a, b, both])
    return table(title, ["Раздел", "Изменено", "Исправлено", "Новых ошибок", "Оба неверны"], rows)


def slices(chats, best):
    """Error types on train for a fixed decision threshold. Rows may overlap."""
    groups = defaultdict(list)
    for chat, guess in zip(chats, predict(best, 0), strict=True):
        opts = {s.value for s in extract(chat, expanded=True)}
        group = [chat.vertical, "Все", f"Кандидаты · {min(len(opts), 2)}" + ("+" if len(opts) >= 2 else "")]
        if chat.target != NONE and chat.target not in opts:
            group.append("Положительные вне списка")
        for key in group:
            groups[key].append((chat.target, guess))
    rows = []
    for key in [*VERTICALS, "Все", "Кандидаты · 0", "Кандидаты · 1", "Кандидаты · 2+",
                "Положительные вне списка"]:
        items = groups[key]
        rows.append([key, len(items), sum(y != NONE for y, p in items),
                     sum(y == p != NONE for y, p in items), sum(y == NONE != p for y, p in items),
                     sum(y != NONE == p for y, p in items), sum(y != p and NONE not in (y, p)
                                                              for y, p in items)])
    return rows


def inspect_mistakes(chats, best):
    """Partition missed and mismatched prices without disclosing any text."""
    counts = defaultdict(lambda: np.zeros(5, dtype=int))
    for chat, (price, margin) in zip(chats, best, strict=True):
        y = chat.target
        if y == NONE:
            continue
        group = counts[chat.vertical]
        if margin < 0:
            group[0 if price == y else 1] += 1
        elif price != y:
            digits = "".join(filter(str.isdigit, price))
            if digits and digits == "".join(filter(str.isdigit, y)):
                group[2] += 1
            elif y in price or price in y:
                group[3] += 1
            else:
                group[4] += 1
    return [[v, *counts[v]] for v in VERTICALS]


def runners_up(chats, oof, head):
    """How often is the alternative exact answer already the runner-up?"""
    counts = defaultdict(lambda: np.zeros(5, dtype=int))
    for chat in chats:
        target = chat.target
        scores = oof[chat.chat_id][head]
        price, margin = winner(scores)
        if target == NONE or margin < 0 or price == target:
            continue
        group = counts[chat.vertical]
        group[0] += 1
        second = target in sorted(scores, key=scores.get, reverse=True)[:2]
        group[1] += int(second)
        digits = "".join(filter(str.isdigit, price))
        if digits and digits == "".join(filter(str.isdigit, target)):
            group[2] += int(second)
            group[3] += int(target.startswith(price))
            group[4] += int(price.startswith(target))
    return table(f"OOF · неверные суммы для {head}, порог 0, без NONE",
                 ["Раздел", "Неверная цена", "Эталон второй", "Второй с теми же цифрами",
                  "Те же цифры, ответ короче и в начале эталона",
                  "Те же цифры, ответ длиннее и начинается с эталона"],
                 [[v, *counts[v]] for v in VERTICALS])


def pool(options, threshold=0.):
    """Apply the single-model cutoff to NONE before pooling posterior shares."""
    totals = defaultdict(lambda: -np.inf)
    null = -np.inf
    for model in options:
        log_norm = np.logaddexp.reduce([threshold, *model.values()])
        null = np.logaddexp(null, threshold - log_norm)
        for text, margin in model.items():
            totals[text] = np.logaddexp(totals[text], margin - log_norm)
    return {t: float(x - null) for t, x in totals.items()}


def combine(first, second):
    """Keep both baselines and an equally weighted ensemble of matching heads."""
    if first.keys() != second.keys():
        raise ValueError("Mismatched IDs across encoders")
    combined = {}
    for key, a in first.items():
        b = second[key]
        combined[key] = {**{f"A-{h}": a[h] for h in HEADS},
                         **{f"B-{h}": b[h] for h in HEADS},
                         **{f"AB-{h}": pool([a[h], b[h]]) for h in HEADS}}
    return combined


def write_predictions(chats, pred, path):
    from .metric import validate_ids
    validate_ids(chats, pred)
    for c in chats:
        p = pred[c.chat_id]
        if p != NONE and not any(p in t for t in c.buyer):
            raise ValueError("Prediction outside buyer messages")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(pred.items())
    if read_answer(path) != pred:
        raise ValueError("CSV round trip failed")


def compare_pilots(directory, names, output):
    val = read_chats(directory / "val.csv", labeled=True)
    train = training_subset(read_chats(directory / "train.csv", labeled=True), val)
    part = [c for c, f in zip(train, fold_ids(train)) if f == 0]
    rows, russian = [], {}
    for name in names:
        paths = sorted((ROOT / name).glob("fold1-e*.json"))
        if not paths:
            raise FileNotFoundError(name)
        for path in paths:
            config, scores = read_run(path, part, 1, version(directory))
            if config["task"] == "joint" and config["epoch"] == 3:
                russian[config["model"]] = scores
            for head in HEADS if config["task"] == "joint" else (config["task"],):
                values = predict([winner(scores[c.chat_id][head]) for c in part], 0.)
                label = f"{name}, {head}, {config['epoch']}"
                rows.append(result(part, values, label))
    if not rows:
        raise ValueError("No pilots available")
    extra = ""
    if "modern" in russian and "large" in russian:
        combined = combine(russian["modern"], russian["large"])
        preds = {}
        for key in next(iter(combined.values())):
            values = predict([winner(combined[c.chat_id][key]) for c in part], 0.)
            preds[key] = mapping(part, values)
            if key.startswith("AB-"):
                rows.append(result(part, values, key + ", 3"))
        a, b = [max((k for k in preds if k.startswith(prefix)),
                    key=lambda k: macro_f1(evaluate(part, preds[k]))) for prefix in ("A-", "B-")]
        extra = "\n\n" + table(f"Фолд 1 · {b} относительно {a}, A — modern, B — large",
                               ["F1", "2.5%", "Медиана", "97.5%"],
                               bootstrap(part, preds[a], preds[b]))
    output.write_text(table("Пилоты на фолде 1 · порог 0", HEADER, rows) + extra + "\n",
                      encoding="utf-8", newline="\n")


def coverage(directory, names, output):
    val = read_chats(directory / "val.csv", labeled=True)
    train = training_subset(read_chats(directory / "train.csv", labeled=True), val)
    rows, windows = [], []
    for name in names:
        tok = DialogTokenizer(name)
        counts = defaultdict(lambda: np.zeros(5, dtype=int))
        sizes = []
        for i, chat in enumerate(train):
            parts = tok.example(i, chat).segments
            sizes.append(len(parts))
            if chat.target == NONE:
                continue
            qa = any(answers(chat, s) for s in parts)
            rank = any(v == chat.target for s in parts for _, _, v in s.candidates)
            counts[chat.vertical] += [1, qa, rank, qa and not rank, not (qa or rank)]
        for v in VERTICALS:
            rows.append([name, v, *counts[v]])
        rows.append([name, "Все", *sum(counts.values())])
        windows.append([name, len(sizes), sum(sizes), sum(x > 1 for x in sizes), max(sizes)])
    output.write_text(table("Достижимость эталона на train",
                            ["Модель", "Раздел", "T", "QA", "Список", "Только QA", "Ни один"],
                            rows) + "\n\n" + table("Окна с текстом покупателя",
                            ["Модель", "Диалогов", "Окон", "Более одного окна", "Максимум"],
                            windows) + "\n", encoding="utf-8", newline="\n")


def load_folds(folder, train, folds, val, epoch, with_val, fp):
    oof, heldout = {}, []
    common = None
    for fold in range(1, FOLDS+1):
        split = [c for i, c in enumerate(train) if folds[i] == fold-1]
        config, scores = read_run(folder / f"fold{fold}-e{epoch}.json", split, fold, fp)
        if config["epoch"] != epoch:
            raise ValueError("Mismatched epoch")
        settings = {k: v for k, v in config.items() if k not in ("history", "fold")}
        if common and common != settings:
            raise ValueError("Mixed training configurations")
        common = settings
        oof.update(scores)
        if with_val:
            meta, scores = read_run(folder / f"fold{fold}-val.json", val, fold, fp)
            if meta != config:
                raise ValueError("Different epoch or training run used to score val")
            heldout.append(scores)
    return common, oof, heldout


def compare_full(directory, name, epoch, with_val, output, partner=None):
    val = read_chats(directory / "val.csv", labeled=True)
    train = training_subset(read_chats(directory / "train.csv", labeled=True), val)
    folds = fold_ids(train)
    folder = ROOT / name
    families = [name]
    inputs = (train, folds, val, epoch, with_val, version(directory))
    common, oof, heldout = load_folds(folder, *inputs)
    fixed, calibrated, per_fold, limits, valid_rows, analyses, audit = [], [], [], [], [], [], []
    heads = HEADS if common["task"] == "joint" else (common["task"],)
    if partner:
        families.append(partner)
        meta, other, other_val = load_folds(ROOT / partner, *inputs)
        if common["task"] != "joint" or meta["task"] != "joint" or meta["model"] == common["model"]:
            raise ValueError("Expected distinct joint encoders")
        oof = combine(oof, other)
        heldout = [combine(a, b) for a, b in zip(heldout, other_val, strict=True)]
        heads = tuple(next(iter(oof.values())))
        name = f"A — {name}, B — {partner}, AB — среднее вероятностей"
        folder = ROOT / "combined"
        folder.mkdir(exist_ok=True)
    options = {h: [winner(oof[c.chat_id][h]) for c in train] for h in heads}
    fixed_preds = {h: mapping(train, predict(options[h], 0)) for h in heads}
    chosen = max(heads, key=lambda h: macro_f1(evaluate(train, fixed_preds[h])))
    if partner:
        single = max((h for h in heads if not h.startswith("AB-")),
                     key=lambda h: macro_f1(evaluate(train, fixed_preds[h])))
        duo = max((h for h in heads if h.startswith("AB-")),
                  key=lambda h: macro_f1(evaluate(train, fixed_preds[h])))
        audit.append(table(f"OOF · {duo} и разность относительно {single}, порог 0",
                           ["F1", "2.5%", "Медиана", "97.5%"],
                           bootstrap(train, fixed_preds[single], fixed_preds[duo])))
        audit.append(compare_answers(train, fixed_preds[single], fixed_preds[duo],
                                     f"OOF · переход от {single} к {duo} при пороге 0"))
    prefix = chosen.split("-")[0] + "-" if partner else ""
    if prefix+"list" in heads and prefix+"qa" in heads:
        audit.append(compare_answers(train, fixed_preds[prefix+"list"], fixed_preds[prefix+"qa"],
                                     "OOF · переход от списка к QA при пороге 0"))
    audit.append(table(f"OOF · пропуски и неверные суммы для {chosen}, порог 0",
                       ["Раздел", "Пропуск, цена на первом месте", "Другие пропуски",
                        "Те же цифры", "Вложенные строки с другими цифрами или без цифр", "Остальные неверные"],
                       inspect_mistakes(train, options[chosen])))
    audit.append(runners_up(train, oof, chosen))
    for head, best in options.items():
        base = predict(best, 0)
        fixed.append(result(train, base, head))
        if not partner or head.startswith(prefix):
            audit.append(table(f"OOF · ошибки {head}, порог 0",
                               ["Срез", "N", "T", "C", "Лишняя", "Пропуск", "Неверная цена"],
                               slices(train, best)))
        cv = np.full(len(train), NONE, dtype=object)
        cuts = []
        for f in range(FOLDS):
            cut = choose_threshold(train, best, folds != f)
            cuts.append(cut)
            ids = np.flatnonzero(folds == f)
            cv[ids] = predict([best[i] for i in ids], cut)
            per_fold.append(result([train[i] for i in ids], [base[i] for i in ids], f"{head} · {f+1}"))
        calibrated.append(result(train, cv, head))
        final = choose_threshold(train, best, folds >= 0)
        limits.append([head, *cuts, final])
        if head == chosen and epoch == common["epochs"] and (not partner or epoch == meta["epochs"]):
            selected = families
            if partner and not head.startswith("AB-"):
                selected = [families[int(head.startswith("B-"))]]
            recipe = dict(families=selected, head=head.split("-")[-1], threshold=final,
                          epoch=epoch, version=common["version"])
            (folder / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        if with_val and head == chosen:
            pooled = [winner(pool([s[c.chat_id][head] for s in heldout], final)) for c in val]
            values = predict(pooled, 0.)
            valid_rows.append(result(val, values, head))
            pred = mapping(val, values)
            path = folder / f"{head}-val.csv"
            write_predictions(val, pred, path)
            rows = []
            for v, s in evaluate(val, pred).items():
                group = [c for c in val if c.vertical == v]
                extra = sum(c.target == NONE != pred[c.chat_id] for c in group)
                missed = sum(c.target != NONE == pred[c.chat_id] for c in group)
                rows.append([v, s.predicted, s.truth, s.correct, extra, missed, s.truth - missed - s.correct])
            analyses.append(table(f"Val · {head}", ["Раздел", "P", "T", "C", "Лишняя", "Пропуск",
                                                   "Неверная цена"], rows))
            reference = Path("artifacts/minilm/Mix25-val.csv")
            if reference.exists():
                analyses.append(compare_answers(val, read_answer(reference), pred,
                                                 f"Val · переход от Mix25 к {head}"))
                analyses.append(table(f"Val · {head} и разность относительно Mix25",
                                      ["F1", "2.5%", "Медиана", "97.5%"],
                                      bootstrap(val, read_answer(reference), pred)))
    parts = [f"# {name} · эпоха {epoch}", table("OOF · фиксированный порог 0", HEADER, fixed),
             table("Фолды · фиксированный порог 0", HEADER, per_fold),
             table("Диагностика · порог по четырём другим наборам OOF", HEADER, calibrated),
             "Это не вложенная валидация. Прогнозы на соседних фолдах получены моделями с пересекающимися обучающими выборками.",
             table("Общие пороги", ["Вариант", "1", "2", "3", "4", "5", "Весь OOF"], limits)]
    parts.append(f"Выбор по OOF при пороге 0 — **{chosen}**.")
    if with_val:
        parts.append(table("Val · усреднение пяти фолдов", HEADER, valid_rows))
        parts.extend(analyses)
    parts.extend(audit)
    output.write_text("\n\n".join(parts)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilots", nargs="+")
    group.add_argument("--full")
    parser.add_argument("--partner", help="Second joint encoder family for --full")
    group.add_argument("--coverage", nargs="+")
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--with-val", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.pilots:
        compare_pilots(args.data, args.pilots, args.out)
    elif args.full:
        compare_full(args.data, args.full, args.epoch, args.with_val, args.out, args.partner)
    else:
        coverage(args.data, args.coverage, args.out)
