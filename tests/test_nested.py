import importlib.util
import unittest
from dataclasses import replace

from price.data import Chat, NONE, VERTICALS


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "requires requirements-gpu.txt")
class NestedTests(unittest.TestCase):
    def setUp(self):
        from price.dialogs import Example, MASKED, Segment
        self.chats = [Chat("07", "Goods", ((False, "20 25"),), "25"),
                      Chat("08", "Goods", ((False, "10"),), NONE)]
        a = Segment([1, 21, 22, 2], [MASKED]*4, [(1, 1, "20"), (2, 2, "25")])
        b = Segment([1, 23, 2], [MASKED]*3, [(1, 1, "10")])
        self.group = [Example(0, [a, a]), Example(1, [b])]

    def test_partition_separates_duplicates_and_covers_all_ids(self):
        from price.nested import partition, JOBS
        from price.models import fold_ids
        chats = [Chat(str(i), VERTICALS[i%4], ((False, str(i//2)),), NONE if i%7 else "20")
                 for i in range(480)]
        plan = partition(chats, fold_ids(chats), 1)
        seen = []
        for job in JOBS:
            train, hold = plan.job(job)
            self.assertFalse(set(train) & set(hold))
            self.assertTrue(set(train) <= set(plan.dev))
            seen.extend(hold)
        self.assertEqual(sorted(seen), list(range(len(chats))))
        altered = list(chats)
        altered[plan.cal[0]] = replace(altered[plan.cal[0]], messages=chats[plan.dev[0]].messages)
        with self.assertRaises(ValueError):
            plan.audit(altered)

    def test_intent_and_options_have_distinct_pooling(self):
        from price.specialist import merge_windows
        import torch
        x = torch.tensor([1., 3., 4., 2., 6.], requires_grad=True)
        scores = merge_windows(x, self.group, False)
        self.assertEqual(scores.tolist(), [[4., 3.], [6., -1e4]])
        scores.sum().backward()
        self.assertEqual(x.grad.tolist(), [0., 1., 1., 0., 1.])
        self.assertEqual(merge_windows(torch.tensor([2., 1., 3.]), self.group, True).tolist(),
                         [[2.], [3.]])

    def test_missing_answer_only_supplies_negative_binary_examples(self):
        from price.specialist import objective
        import math
        import torch
        miss = [replace(self.chats[0], target="30")]
        a = torch.zeros((1, 2), requires_grad=True)
        loss = objective(a, miss, self.group[:1], False)
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        loss.backward()
        self.assertEqual(a.grad.tolist(), [[.25, .25]])
        self.assertAlmostEqual(objective(a, self.chats, self.group[:1], False).item(),
                               math.log(2)+math.log(3), places=5)

    def test_hard_only_uses_dev(self):
        from price.verification import mining_set
        from types import SimpleNamespace
        oof = {"07": {"AB-mix": {"20": 2.}}}
        self.assertEqual(mining_set(self.chats, SimpleNamespace(dev=[0]), oof), {0})
        oof["07"]["AB-mix"] = {"25": .1}
        self.assertEqual(mining_set(self.chats, SimpleNamespace(dev=[0]), oof), set())

    def test_options_are_verbatim_sorted_and_repeated_across_windows(self):
        from price.specialist import shortlist, add_options
        from types import SimpleNamespace
        tok = SimpleNamespace(ids=lambda s: list(range(len(s))), eos=2)
        scores = {h: {"25": .9, "20": .3, "7": -3.}
                  for h in ("A-list", "B-list", "A-qa", "B-qa", "AB-mix")}
        texts = shortlist(scores)
        self.assertEqual(texts, ["20", "25"])
        options = add_options(tok, self.group[0], texts)
        for seg in options.segments:
            self.assertEqual(len(seg.ids), len(seg.offsets))
            self.assertEqual([x[-1] for x in seg.candidates], texts)
            for a, b, text in seg.candidates:
                self.assertEqual(seg.ids[a:b+1], tok.ids(" " + text))

    def test_stack_never_needs_heldout_targets(self):
        from types import SimpleNamespace
        from price.pilot import stack, HEADS
        rows = [replace(self.chats[0], chat_id=str(i), target="25" if i % 2 else NONE)
                for i in range(12)]
        oof = {c.chat_id: {h: {"25": .75, "20": -.8} for h in HEADS + ("AB-list",)} for c in rows}
        intent = {c.chat_id: .01*i for i, c in enumerate(rows)}
        split = SimpleNamespace(dev=tuple(range(8)), cal=(8, 9), test=(10, 11))
        normal = stack(rows, split, oof, intent)
        blinded = rows[:8] + [replace(c, target=None) for c in rows[8:]]
        self.assertEqual(normal, stack(blinded, split, oof, intent))
        self.assertEqual(set(normal["Stack"]), {"8", "9", "10", "11"})

    def test_pairing_equal_models_gives_zero_interval(self):
        from price.pilot import group_bootstrap
        rows = [replace(self.chats[0], chat_id=v, vertical=v) for v in VERTICALS]
        result = {v: "25" for v in VERTICALS}
        self.assertEqual(group_bootstrap(rows, result, result, repeats=10).tolist(), [0., 0.])
