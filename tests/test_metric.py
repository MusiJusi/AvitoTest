import csv
import tempfile
import unittest
from pathlib import Path

from price.data import Chat, NONE, VERTICALS
from price.metric import Counts, evaluate, macro_f1, read_answer


def gold(key, target, vertical="Goods"):
    return Chat(key, vertical, (), target)


class MetricTests(unittest.TestCase):
    def test_screenshot(self):
        chats = [gold("007", "13 тысяч"), gold("008", NONE), gold("009", "8.5к"),
                 gold("010", "шесть сотен"), gold("011", NONE)]
        predictions = {"011": NONE, "008": "1 лям", "009": "8к",
                       "010": NONE, "007": "13 тысяч"}
        for v in VERTICALS[1:]:
            chats.append(gold(v, "42", v))
            predictions[v] = "42"
            if v != "Transport":
                for i in "12":
                    chats.append(gold(v + i, "43", v))
                    predictions[v + i] = NONE
        scores = evaluate(chats, predictions)
        self.assertEqual(scores["Goods"], Counts(3, 3, 1))
        self.assertEqual([s.f1 for s in scores.values()], [1/3, 1, .5, .5])
        self.assertAlmostEqual(macro_f1(scores), 7/12)

    def test_literal_and_wrong_price(self):
        for pred in ["12500", "12,5К", "12,5k", "12,5 к", "12.5к", "12,5к ", "12,5к?"]:
            result = evaluate([gold("1", "12,5к")], {"1": pred})
            self.assertEqual(result["Goods"], Counts(1, 1, 0))
        result = evaluate([gold("1", "1 000")], {"1": "1\xa0000"})
        self.assertEqual(result["Goods"].f1, 0)

    def test_ids_and_fields(self):
        for predictions in [{}, {"7": "1"}, {"007": "1", "7": NONE},
                            {"007": ""}, {"007": " "}, {"007": 123}]:
            with self.assertRaises(ValueError):
                evaluate([gold("007", "1")], predictions)
        with self.assertRaises(ValueError):
            evaluate([gold("1", "2")] * 2, {"1": "2"})
        with self.assertRaises(ValueError):
            evaluate([gold("1", None)], {"1": NONE})

    def test_extremes(self):
        chats = [gold(v, "5", v) for v in VERTICALS]
        for pred, expected in [(NONE, 0), ("5", 1)]:
            self.assertEqual(macro_f1(evaluate(chats, dict.fromkeys(VERTICALS, pred))), expected)
        with self.assertRaises(ValueError):
            macro_f1(evaluate([], {}))

    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.csv"
            header = "chat_id,target_price\n"
            path.write_text(header + '007,"12,5к"\n008,NONE\n', encoding="utf-8")
            self.assertEqual(read_answer(path), {"007": "12,5к", "008": NONE})
            for text in ["chat_id,target\n", header + "1,\n", header + "1,none\n",
                         header + "1,12,5к\n", header + "1,NONE\n1,42\n", header + '1,"5']:
                path.write_text(text, encoding="utf-8")
                with self.assertRaises((ValueError, csv.Error)):
                    read_answer(path)
