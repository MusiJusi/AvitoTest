import unittest
from dataclasses import replace

import numpy as np

from price.baseline import candidates
from price.data import Chat, NONE, VERTICALS
from price.features import extract, features, magnitude
from price.models import build, fit_predict, fold_ids, top
from price.thresholds import decide, tune


def example(key="1"):
    return Chat(key, "Goods", ((False, "За 12,5к?"), (True, "14"), (False, "До 13 тысяч")), "13 тысяч")


class ModelTests(unittest.TestCase):
    def test_candidate_offsets_and_roles(self):
        chat = example()
        spans = extract(chat)
        self.assertEqual([s.value for s in spans], candidates(chat.buyer))
        self.assertEqual([s.message for s in spans], [0, 2])
        for s in spans:
            self.assertEqual(chat.messages[s.message][1][s.start:s.stop], s.value)

    def test_extra_spans(self):
        chat = replace(example(), messages=((False, "До 1 млн 200. За 100т.р. или лям?"),))
        base = set(extract(chat))
        more = extract(chat, True)
        self.assertTrue(base.issubset(more))
        self.assertTrue({"1 млн 200", "100т.р.", "лям"}.issubset(s.value for s in more))
        self.assertEqual(magnitude("1 млн 200"), 1200000)
        self.assertEqual(magnitude("12,5к"), 12500)

    def test_no_labels_or_ids_in_features(self):
        chat = example()
        other = replace(chat, chat_id="02", target=None)
        self.assertEqual(list(features(chat, extract(chat))), list(features(other, extract(other))))

    def test_split(self):
        chats = [Chat(str(i), v, ((False, f"За {i} {chr(1072+i%20)}"),), "5" if i % 2 else NONE)
                 for v in VERTICALS for i in range(50)]
        for mode in (False, True):
            folds = fold_ids(chats, mode)
            self.assertEqual(set(folds), set(range(5)))
            np.testing.assert_array_equal(folds[:50], folds[50:100])
            if mode:
                self.assertEqual(folds[0], folds[20])

    def test_best_candidate_and_empty(self):
        data = build([example(), replace(example("2"), messages=((True, "300"),))], False)
        score, value = top(data, np.array([.1, .7]))
        self.assertEqual(list(value), ["13 тысяч", NONE])
        np.testing.assert_allclose(score, [.7, -1])

    def test_thresholds_use_only_training_fold(self):
        chats = [Chat(str(i), v, (), y) for v in VERTICALS
                 for i, y in enumerate(("1", NONE, "1"))]
        mask = np.tile([True, True, False], 4)
        best = np.tile([.7, .31, .12], 4)
        choice = np.repeat("1", 12)
        cuts = tune(chats, best, choice, mask)
        np.testing.assert_allclose(cuts["separate"], .35)
        np.testing.assert_array_equal(decide(chats, best, choice, cuts["common"]),
                                      np.tile(["1", NONE, NONE], 4))
        best[~mask] = .99
        np.testing.assert_array_equal(tune(chats, best, choice, mask)["common"], cuts["common"])

    def test_unavailable_gold_and_validation_labels_do_not_affect_fit(self):
        train = [example(), replace(example("2"), target=NONE)]
        valid = example("4")
        unknown = replace(example("3"), target="absent")
        estimates = []
        for chats in (train + [valid], train + [unknown, replace(valid, target=None)]):
            mask = np.arange(len(chats)) < len(chats)-1
            _, scores = fit_predict(build(chats, True), mask, ~mask, ("dialogue", "tree"))
            estimates.append(scores)
        for name in estimates[0]:
            np.testing.assert_allclose(estimates[0][name], estimates[1][name])
