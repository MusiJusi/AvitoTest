import tempfile
import unittest
from pathlib import Path

import numpy as np

from price.data import Chat, NONE
from price.stage3 import load_scores


class ScoreTests(unittest.TestCase):
    def test_select_only_held_out_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            folds = np.array([0, 1, 2, 3, 4, -1])
            owners = np.arange(6)
            for i in range(5):
                p = np.full((1, 6), -1.)
                p[0, i] = i / 10
                p[0, -1] = i / 5
                np.savez(path / f"fold-{i+1}.npz", scores=p, folds=folds)
            scores = load_scores(path, folds, owners)
            np.testing.assert_allclose(scores[0], [0, .1, .2, .3, .4, .4])
            with self.assertRaises(ValueError):
                load_scores(path, folds[::-1], owners)
            p[0, 0] = .99
            np.savez(path / "fold-5.npz", scores=p, folds=folds)
            with self.assertRaises(ValueError):
                load_scores(path, folds, owners)


try:
    from price.windows import Corpus, labels, pack, render
except ModuleNotFoundError as e:
    if e.name != "tokenizers":
        raise
    Corpus = None


@unittest.skipIf(Corpus is None, "Install requirements-gpu.txt for the encoding tests")
class WindowTests(unittest.TestCase):
    def test_original_offsets(self):
        chat = Chat("1", "Goods", ((True, "200"), (False, r"<PHONE-#0>\uD83D 100")), NONE)
        text, base = render(chat)
        index = base[1] + chat.buyer[0].index("100")
        self.assertEqual(text[index:index+3], "100")
        self.assertNotIn("#0", text)

    def test_long_dialogue(self):
        tokens = list(range(450))
        spans = [(0, 0, 1), (1, 60, 63), (2, 222, 223), (3, 448, 449)]
        seen = []
        for w in pack(0, tokens, spans, [-2], -1, 100):
            self.assertLessEqual(len(w.tokens), 100)
            for j, a, b in w.spans:
                seen.append(j)
                self.assertEqual(w.tokens[a:b+1], tokens[spans[j][1]:spans[j][2]+1])
        self.assertEqual(seen, list(range(4)))

    def test_unavailable_gold_and_held_out(self):
        chats = [Chat(str(i), "Goods", (), t) for i, t in enumerate(("5", "6", NONE, None))]
        data = Corpus(chats, [], np.array([0, 0, 1, 2, 3]), np.array(["5"]*5), 1)
        y, keep = labels(data, np.array([True, True, True, False]))
        np.testing.assert_array_equal(y, [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(keep, [True, False, True, False])


@unittest.skipIf(Corpus is None, "Install requirements-gpu.txt for QA tests")
class ReaderTests(unittest.TestCase):
    def test_loss_matches_cross_entropy(self):
        import torch
        from price.qa import boundary_loss
        x = torch.tensor([[[1., 0.], [2., 4.], [0., 1.]], [[0., 1.], [2., 3.], [1., 4.]]],
                         requires_grad=True)
        y = torch.tensor([[0, 0], [1, 2]])
        reference = torch.nn.functional.cross_entropy(x, y)
        loss = boundary_loss(x, y)
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.autograd.grad(reference, x)[0])

    def test_alignment_and_no_partial_numbers(self):
        from price.qa import align
        chat = Chat("1", "Goods", ((False, "250 25"),), "25")
        positions = [(-1, 0, 0), (0, 0, 2), (0, 2, 3), (0, 4, 6)]
        self.assertEqual(align(chat, positions), (3, 3))
        self.assertEqual(align(chat, positions[:3]), (0, 0))

    def test_no_cross_message_answer(self):
        from price.qa import decode
        chat = Chat("1", "Goods", ((False, "12"), (False, "15 к")), NONE)
        positions = [(-1, 0, 0), (0, 0, 2), (1, 0, 2), (1, 3, 4)]
        logits = np.array([[0., 0.], [8., 1.], [5., 1.], [0., 7.]])
        score, value = decode(chat, positions, logits)
        self.assertEqual(value, "15 к")
        self.assertEqual(score, 6.)
