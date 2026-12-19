import csv
import json
import tempfile
import unittest
from pathlib import Path

from price.data import Chat, NONE, read_chats, training_subset


class InputTests(unittest.TestCase):
    def test_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.csv"
            payload = [{"side": True, "text": "18"}, {"side": False, "text": "12,5к?"}]
            for side in [False, 0, "false", None]:
                payload[-1]["side"] = side
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["chat_id", "vertical", "payload", "target"])
                    writer.writerow(["007", "Goods", json.dumps(payload), "12,5к"])
                if side is False:
                    chat, = read_chats(path, labeled=True)
                    self.assertEqual((chat.chat_id, chat.buyer, chat.target), ("007", ("12,5к?",), "12,5к"))
                else:
                    with self.assertRaises(ValueError):
                        read_chats(path, labeled=True)

    def test_training_subset(self):
        def row(key, text, y=NONE):
            return Chat(key, "Goods", ((False, text),), y)
        a = row("01", "a")
        train = [a, a, row("02", "2"), row("02", "2", "2"), row("03", "c"), row("04", "d")]
        val = [row("04", "e"), row("05", "c")]
        self.assertEqual(training_subset(train, val), [a])
        self.assertEqual(len(train), 6)
