"""Fixed numeric probes. Return verbatim substrings of individual buyer messages."""
import re

from .data import NONE

TAG = re.compile(r"<[A-Z_]+(?:-#\d+)?>")
ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")
NUMBER = re.compile(
    r"\d+(?:[ \xa0\u202f]\d{3}(?!\d))*(?:[.,]\d+)*"
    r"(?:[ \xa0\u202f]*(?:"
    r"(?:тысяч(?:а|и|у)?|тыс|тыщ|т|кк?|k|миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?)"
    r"(?:\.? *(?:рублей|рубля|рубль|руб|р|₽))?"
    r"|рублей|рубля|рубль|руб|р|₽|\$|€"
    r")(?![а-яёa-z]))?",
    re.IGNORECASE,
)


def mask_noise(text: str, *, escapes: bool = True) -> str:
    # A non-space barrier prevents joining numbers on opposite sides of a tag.
    text = TAG.sub(lambda m: "#" * len(m[0]), text)
    return ESCAPE.sub("######", text) if escapes else text


def candidates(buyer: tuple[str, ...], *, escapes: bool = True) -> list[str]:
    spans = []
    for text in buyer:
        for m in NUMBER.finditer(mask_noise(text, escapes=escapes)):
            spans.append(text[m.start():m.end()])
    return spans


def last_number(buyer: tuple[str, ...]) -> str:
    prices = candidates(buyer)
    return prices[-1] if prices else NONE
