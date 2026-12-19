import importlib.util
import unittest

from price.data import Chat, NONE


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "requires requirements-gpu.txt")
class OracleTests(unittest.TestCase):
    def test_bounds_require_same_turn_and_digits(self):
        from price.oracle import same_amount, overlaps
        c = Chat("007", "Realty", ((False, "10"), (False, "10 млн"), (True, "10 м")), "10 млн")
        self.assertTrue(same_amount(c, "10"))
        self.assertFalse(same_amount(c, "10", unique=True))
        self.assertFalse(same_amount(c, "1"))
        self.assertTrue(overlaps(c, "1"))
        self.assertFalse(overlaps(c, NONE))
        self.assertFalse(overlaps(c, "10 м."))
        self.assertFalse(overlaps(Chat("008", "Goods", ((False, "10"), (False, "20"),
                                                         (True, "10 20")), "20"), "10 20"))

    def test_presence_is_different_from_abstaining_on_wrong_price(self):
        from price.oracle import interventions, HEAD, RAW_HEADS
        c = Chat("007", "Goods", ((False, "10 20"),), "20")
        scores = {h: {"10": -1., "20": -2.} for h in (*RAW_HEADS, HEAD)}
        p = dict(interventions(c, scores))
        self.assertEqual(p["Идеальное наличие цены"], "10")
        self.assertEqual(p["Контроль, порог 0"], NONE)
        self.assertEqual(p["Ранжирование Top-2, решение о NONE заморожено"], NONE)
        self.assertEqual(p["Наличие и Top-2, обязательный ответ"], "20")

    def test_gap_includes_abstention(self):
        from price.oracle import gap
        self.assertEqual(gap({"5": -2., "6": -3.}), 2.)
        self.assertEqual(gap({"5": 3., "6": 2.}), 1.)
        self.assertEqual(gap({"5": 1., "6": -2.}), 1.)
        self.assertEqual(gap({}), float("inf"))

    def test_shortlist_deduplicates_heads(self):
        from price.oracle import choices
        scores = {h: {"5": 3., "6": 2.} for h in ("A-list", "B-list", "A-qa", "B-qa", "A-mix",
                                                  "B-mix", "AB-qa", "AB-mix")}
        picks = dict(choices(scores))
        self.assertEqual(picks["Четыре выхода Top-1"], {"5"})
        self.assertEqual(picks["Короткий список"], {"5", "6"})
