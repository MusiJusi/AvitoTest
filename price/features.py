"""Candidate generation and label-free features for one chat."""
import re
from collections import Counter
from dataclasses import dataclass

from .baseline import NUMBER, mask_noise
from .data import Chat, VERTICALS

# Additional spans compete with, and never replace, the original candidates.
COMPOUND = re.compile(
    r"(?:\d+\s*(?:миллион(?:а|ов)?|млн|мил|лям|м)|\b(?:миллион|лям))"
    r"\s*\d{1,3}(?!\d)(?:\s*(?:тысяч|тыс|т\.?р?|рублей|руб|р|₽)\b)?", re.I)
WORDS = re.compile(
    r"\b(?:полмиллиона|миллион|тысяч[ау]|лям|сотку|полтинник|десятку|пят[её]рку|тыщу"
    r"|(?:один|одну|дв[ае]|три|четыре|пять|десять|двадцать|тридцать|сорок|пятьдесят|"
    r"сто|двести|триста|пятьсот)\s+(?:миллион(?:а|ов)?|тысяч[ауи]?|млн))"
    r"(?:\s+рублей)?\b", re.I)
ENDING = re.compile(r"(?:\s*м\b|\s*рэ\b|/(?:мес(?:яц)?|час)\b)", re.I)
MONEY = re.compile(r"₽|€|\$|руб|тыс|млн|мил|лям|[ткрk]\.?$", re.I)
OFFER = r"заб[еи]р|забрал|купл|купил|возьм|взял|беру|отда[шдт]|отпуст|продад|уступ|отдал|дам\b|даю\b|предлаг|предлож|готов|забрать|сделае"
LIMIT = r"бюджет|макс|потолок|налич|на руках|располага|больше нет|хватит|рассчитыва|могу дать|готов"
DISCOUNT = r"скидк|сброс|скин|скид|доплат|доставк|добав|докин|сверху|разниц"
UNIT = r"^\s*[-–]?\s*(?:шт|кг|км|мм|см|м2|кв|соток|метр|л[. ]|лет|год|года|мин|час|чел|дн|недел|месяц|этаж|комн|гб|процент|%|дюйм|размер|объем)"
REJECT = r"\bнет\b|мало|низк|дешев|смешно|не отдам|без торга|не готов|не интересно|не продам|откаж|отпадает|не устроит|не подходит|не будет"
REQUEST = r"сколько|поч[её]м|стоить|стоимост|какая цена|в какую|цен[ау] за|рассчита"
DATE = r"\b(?:завтра|сегодня|вечера|утра|приеду|встреч|звон|после|врем|числа|дата)"


@dataclass(frozen=True)
class Span:
    message: int
    start: int
    stop: int
    value: str
    kind: str


def extract(chat: Chat, expanded=False) -> list[Span]:
    spans = []
    for i, (seller, raw) in enumerate(chat.messages):
        if seller:
            continue
        text = mask_noise(raw)
        offsets = {m.span(): "base" for m in NUMBER.finditer(text)}
        if expanded:
            for a, b in list(offsets):
                if text[b:b+1] == "." and text[b-1].isalpha():
                    offsets[a, b+1] = "dot"
                suffix = ENDING.match(text, b)
                if suffix:
                    offsets[a, suffix.end()] = "suffix"
            for regex, kind in [(COMPOUND, "compound"), (WORDS, "words")]:
                for m in regex.finditer(text):
                    if any(a <= m.start() and b >= m.end() for a, b in offsets):
                        continue
                    offsets[m.span()] = kind
        for (a, b), kind in sorted(offsets.items()):
            spans.append(Span(i, a, b, raw[a:b], kind))
    return spans


def magnitude(value):
    """Approximate numeric feature only. Ambiguous units never affect the output string."""
    value = value.lower()
    parts = re.findall(r"\d+", value)
    if not parts:
        return 0
    if len(parts) == 2 and re.search(r"\d\s*(?:миллион\w*|млн|мил|лям|м)\s*\d", value):
        return float(parts[0]) * 1e6 + float(parts[1]) * 1e3
    if len(parts) == 1:
        n = float(parts[0])
    elif len(parts) == 2 and len(parts[-1]) < 3 and re.search(r"\d[.,]\d", value):
        n = float(".".join(parts))
    else:
        n = float("".join(parts))
    if re.search("млн|мил|лям", value):
        n *= 1e6
    elif re.search(r"[ткk]|тыс", value):
        n *= 1e3
    return min(n, 1e12)


def has(pattern, text):
    return int(bool(re.search(pattern, text)))


def normalized(text):
    return re.sub(r"\s+", " ", re.sub(r"\d+", "0", mask_noise(text).lower()))


def features(chat, spans):
    """Yield the marked local text and named numeric features in span order."""
    messages = [mask_noise(t).lower() for _, t in chat.messages]
    counts = Counter(s.message for s in spans)
    repeats = Counter(s.value for s in spans)
    amounts = [magnitude(s.value) for s in spans]
    seller_text = "\n".join(t for role, t in chat.messages if role)
    for j, s in enumerate(spans):
        i = s.message
        msg = messages[i]
        left, right = msg[:s.start], msg[s.stop:]
        value = s.value.lower()
        number = amounts[j]
        before = messages[i-1][-120:] if i else ""
        after = messages[i+1][:120] if i+1 < len(messages) else ""
        next_seller = next((messages[k][:140] for k in range(i+1, len(messages))
                            if chat.messages[k][0]), "")
        suffix = re.sub(r"[\d\s.,]", "", value)
        window = normalized(left[-65:]) + " ЦЕНА" + suffix + " " + normalized(right[:65])
        local = f"{chat.vertical} {window}"
        digits = re.sub(r"\D", "", value)
        attrs = {
            **{v: int(chat.vertical == v) for v in VERTICALS},
            **{k: int(s.kind == k) for k in ("base", "dot", "words", "compound", "suffix")},
            "messages": len(messages), "index": i, "from_end": len(messages)-1-i,
            "position": i / len(messages), "n": len(spans), "in_message": counts[i],
            "ordinal": j, "n_after": len(spans)-j-1, "repeated": repeats[s.value],
            "seller_echo": int(s.value in seller_text), "next_echo": int(value in next_seller),
            "length": len(msg), "left": len(left.strip()), "right": len(right.strip()),
            "digits": len(digits), "amount": number, "max": int(number == max(amounts)),
            "zeroes": len(digits) - len(digits.rstrip("0")), "year": int(1950 <= number <= 2035),
            "scale": has(r"тыс|т\.?|к|k|млн|мил|лям", value), "money": has(r"[₽$€р]", value),
            "grouped": has(r"\d\s+\d", value), "decimal": has(r"\d[.,]\d", value),
            "question": int("?" in msg), "q_after": has(r"^\s*\?", right),
            "unit": has(UNIT, right), "date": has(DATE, msg),
            "attached": has(r"[а-яёa-z]$", left) or has(r"^[а-яёa-z]", right),
            "clock": has(r"\d:$", left) or has(r"^:\d", right),
            "range_end": has(r"\d\s*[-–—]\s*$", left), "range_start": has(r"^\s*[-–—]\s*\d", right),
            "za": has(r"\bза\s*$", left), "do": has(r"\bдо\s*$", left),
            "preposition": has(r"\b(?:с|по|после|в|к|от|на)\s*$", left),
            "offer": has(OFFER, msg), "limit": has(LIMIT, msg), "discount": has(DISCOUNT, msg),
            "ask": has(REQUEST, msg), "exchange": has("обмен|меняю", msg),
            "offer_left": has(OFFER, left[-28:]), "offer_right": has(OFFER, right[:28]),
            "near_discount": has(DISCOUNT, left[-15:] + " " + right[:15]),
            "other_money": has(MONEY.pattern, left + " " + right),
            "prev_ask": has(REQUEST, before), "prev_offer": has(OFFER, before),
            "prev_number": has(r"\d", before), "after_offer": has(OFFER, after),
            "reply_number": has(r"\d", next_seller), "reply_reject": has(REJECT, next_seller),
            "reply_question": int("?" in next_seller), "reply_len": len(next_seller),
            "reply_money": has(MONEY.pattern, next_seller), "prev_limit": has(LIMIT, before),
        }
        yield local, attrs


def dialogue_context(chat, spans):
    """Keep the closest words and roles separate from the local TF-IDF block."""
    messages = [normalized(t) for _, t in chat.messages]
    for span in spans:
        i = span.message
        prev = messages[i-1][-70:] if i else ""
        reply = messages[i+1][:80] if i+1 < len(messages) else ""
        role = "продавец" if i+1 < len(messages) and chat.messages[i+1][0] else "покупатель"
        shape = re.sub(r"[1-9]", "X", span.value)
        yield f"{chat.vertical} сумма {shape} до {prev} далее {role} {reply}"
