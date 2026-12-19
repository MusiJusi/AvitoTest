import unittest

from price.baseline import candidates, last_number


class BaselineTests(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(candidates(("За 12,5к?", "до 10\xa0000 ₽", "13 ТЫСЯЧ рублей!")),
                         ["12,5к", "10\xa0000 ₽", "13 ТЫСЯЧ рублей"])
        self.assertEqual(last_number(("за 12 тысяч", "максимум 13 тысяч")), "13 тысяч")

    def test_tags(self):
        self.assertEqual(last_number(("<PERSON_NAME-#1>", "<IMAGE>")), "NONE")
        self.assertEqual(candidates(("2<PHONE-#0>000",)), ["2", "000"])

    def test_literal_escape_after_json_decoding(self):
        self.assertEqual(last_number((r"За 1 500₽ \uD83D\uDE42",)), "1 500₽")
