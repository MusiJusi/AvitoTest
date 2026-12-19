"""Strict, string-preserving CSV and JSON readers. No row deduplication."""
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None

    @property
    def buyer(self) -> tuple[str, ...]:
        return tuple(text for seller, text in self.messages if not seller)


def read_chats(path: Path, *, labeled: bool) -> list[Chat]:
    fields = ["chat_id", "vertical", "payload"]
    if labeled:
        fields.append("target")
    chats = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"{path}: expected {fields}")
        for row in reader:
            where = f"{path}, line {reader.line_num}"
            if None in row or not all(v and v.strip() for v in row.values()):
                raise ValueError(f"{where}: missing or extra field")
            if row["vertical"] not in VERTICALS:
                raise ValueError(f"{where}: unknown vertical")
            payload = json.loads(row["payload"])
            if not isinstance(payload, list) or not payload:
                raise ValueError(f"{where}: expected a non-empty list")
            messages = []
            for m in payload:
                if (not isinstance(m, dict) or set(m) != {"side", "text"}
                        or type(m["side"]) is not bool
                        or not isinstance(m["text"], str) or not m["text"].strip()):
                    raise ValueError(f"{where}: invalid message")
                messages.append((m["side"], m["text"]))
            chats.append(Chat(row["chat_id"], row["vertical"], tuple(messages), row.get("target")))
    return chats


def training_subset(train: list[Chat], val: list[Chat]) -> list[Chat]:
    """Keep one copy of consistent IDs and exclude full validation matches."""
    groups = defaultdict(list)
    for chat in train:
        groups[chat.chat_id].append(chat)
    held_out = {c.messages for c in val}
    val_ids = {c.chat_id for c in val}
    return [
        rows[0] for key, rows in groups.items()
        if key not in val_ids and rows[0].messages not in held_out and len(set(rows)) == 1
    ]
