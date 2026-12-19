import importlib.util
import unittest

from price.data import Chat, NONE


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "requires requirements-gpu.txt")
class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        from price.dialogs import Segment, Example, MASKED
        self.chat = Chat("007", "Goods", ((False, "250 250"), (True, "500"), (False, "300")), "250")
        self.seg = Segment([1, 21, 21, 99, 22, 2],
                           [MASKED, (0, 0, 3), (0, 4, 7), MASKED, (2, 0, 3), MASKED],
                           [(1, 1, "250"), (2, 2, "250"), (4, 4, "300")])
        self.example = Example(0, [self.seg])

    def test_correct_occurrences_are_marginalized(self):
        import math
        import torch
        from price.objectives import supervision, qa_loss, list_loss
        y = supervision([self.chat], [self.example], 6, "cpu")
        self.assertEqual(y.qa_pairs.tolist(), [[[1, 1], [2, 2]]])
        self.assertAlmostEqual(qa_loss(torch.zeros((1, 6, 2)), y.qa_pairs).item(),
                               -.5*math.log(2/36), places=5)
        rank = torch.zeros(3, requires_grad=True)
        loss = list_loss(rank, y)
        # Repetition of the same text must not give it extra mass against the null option.
        self.assertAlmostEqual(loss.item(), math.log(3), places=5)
        loss.backward()
        torch.testing.assert_close(rank.grad, torch.tensor([-1/3, -1/3, 1/3]))

    def test_pool_with_missing_answers_and_large_logits(self):
        import math
        from price.compare import pool, winner, predict
        self.assertEqual(predict([winner(pool([{}, {}]))], -4), [NONE])
        self.assertAlmostEqual(pool([{"20": 1000.}] * 5)["20"], 1000.)
        # First model gives "20" half the mass, the second gives NONE all of it.
        self.assertAlmostEqual(pool([{"20": 0.}, {}])["20"], math.log(1/3))
        self.assertEqual(pool([{"2": 1.}, {"20": -1.}]), pool([{"20": -1.}, {"2": 1.}]))

    def test_global_threshold_only_uses_included_rows(self):
        import numpy as np
        from dataclasses import replace
        from price.compare import choose_threshold
        from price.data import VERTICALS
        chats = [replace(self.chat, vertical=v) for v in VERTICALS]
        best = [("250", 1.)] * len(chats)
        self.assertEqual(choose_threshold(chats, best, np.ones(len(chats), bool)), 0.)
        chats.append(replace(self.chat, target=NONE))
        best.append(("250", 0.))
        self.assertEqual(choose_threshold(chats, best, np.ones(len(chats), bool)), .5)
        self.assertEqual(choose_threshold(chats, best, np.arange(len(chats)) < 4), 0.)

    def test_threshold_applies_before_averaging(self):
        from price.compare import pool, predict, winner
        # A single confident extraction cannot beat four confident abstentions.
        options = [{"5": 100.}] + [{"5": -100.}] * 4
        self.assertEqual(predict([winner(pool(options, -4.))], 0.), [NONE])
        for x in [-5., -4., -3.]:
            self.assertAlmostEqual(pool([{"5": x}] * 5, -4.)["5"], x + 4)

    def test_pairing_encoders_by_chat_and_head(self):
        from price.compare import combine
        one = {"007": {"qa": {"10": 1.}, "mix": {"20": 1.}, "list": {}}}
        two = {"007": {"qa": {"30": 1.}, "mix": {"20": 1.}, "list": {}}}
        row = combine(one, two)["007"]
        self.assertEqual(set(row["AB-qa"]), {"10", "30"})
        self.assertEqual(row["AB-list"], {})
        self.assertAlmostEqual(row["AB-mix"]["20"], 1.)
        self.assertEqual(row["A-qa"], {"10": 1.})
        with self.assertRaises(ValueError):
            combine(one, {"7": two["007"]})

    def test_inference_aggregates_by_fold_then_by_chat(self):
        from price.predict_strong import aggregate
        x = [[{"10": 3.}, {"15": -1.}], [{}, {"15": -1.}], [{"10": 2.}, {}]]
        y = [[{"10": 4.}, {}], [{"20": 5.}, {"15": -3.}], [{"10": 2.}, {}]]
        self.assertEqual(aggregate([x, y], 0.), ["10", NONE])
        self.assertEqual(aggregate([x], -3.), ["10", "15"])
        with self.assertRaises(ValueError):
            aggregate([x, y[:-1]], 0.)

    def test_null_and_unavailable_label(self):
        from dataclasses import replace
        from price.objectives import supervision
        labels = supervision([replace(self.chat, target=NONE)], [self.example], 6, "cpu")
        self.assertEqual(labels.rank_gold.tolist(), [[0]])
        self.assertEqual(labels.qa_pairs.tolist(), [[[0, 0]]])
        missing = supervision([replace(self.chat, target="90")], [self.example], 6, "cpu")
        self.assertEqual(len(missing.rank_gold), 0)
        self.assertEqual(len(missing.qa_pairs), 0)

    def test_cross_window_and_different_chats(self):
        from dataclasses import replace
        from price.dialogs import Example
        from price.objectives import supervision
        y = supervision([self.chat, replace(self.chat, target="300")],
                        [Example(0, [self.seg, self.seg]), Example(1, [self.seg])], 8, "cpu")
        self.assertEqual(y.rank_gold.tolist(), [[1, 2, 4, 5], [9, -1, -1, -1]])
        self.assertEqual(y.qa_pairs[2, 0].tolist(), [20, 20])

    def test_no_seller_or_cross_turn_answer(self):
        import numpy as np
        from price.reader import decode_qa
        scores = np.zeros((6, 2))
        scores[1, 0] = 10
        scores[3, :] = 999
        scores[4, 1] = 11
        result = decode_qa(self.chat, self.seg, scores)
        self.assertEqual(max(result, key=result.get), "300")
        self.assertNotIn("500", result)

    def test_multiple_bytes_and_digit_boundary(self):
        from dataclasses import replace
        from price.dialogs import answers, Segment, MASKED
        c = replace(self.chat, messages=((False, "25₽ 250"),), target="25₽")
        s = Segment([1, 2, 3, 4, 5, 6, 7],
                    [MASKED, (0, 0, 2), (0, 2, 3), (0, 2, 3), (0, 4, 6), (0, 6, 7), MASKED], [])
        self.assertEqual(answers(c, s), [(1, 3)])
        self.assertEqual(answers(replace(c, target="25"), s), [(1, 1)])
