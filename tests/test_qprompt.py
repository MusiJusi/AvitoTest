from dataclasses import replace
import importlib.util
import unittest

from price.data import Chat, NONE
from price.qprompt import Formatter, check_options, occurrences, dialogue, Prompt


class CharTokenizer:
    """One Unicode codepoint per token, used only in prompt tests."""
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\n>"


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.chat = Chat("007", "Realty", ((True, "5 млн"), (False, "4,5 млн? 4,5 млн")), "4,5 млн")
        self.options = ["4,5", "4,5 млн"]

    def test_exact_string_and_source(self):
        self.assertEqual(list(occurrences(self.chat, "4,5 млн")), [(1, 0, 7), (1, 9, 16)])
        for bad in (["5 млн? "], ["4,5", "4,5"], [NONE], ["4,5 МЛН"], [""]):
            with self.assertRaises(ValueError):
                check_options(self.chat, bad)
        with self.assertRaises(ValueError):
            check_options(replace(self.chat, messages=((True, "5 млн"),)), ["5 млн"])

    def test_blind_and_permutation(self):
        fmt = Formatter(CharTokenizer(), 1024)
        one = fmt.build(2, self.chat, self.options)
        self.assertEqual(one, fmt.build(2, replace(self.chat, target=None), self.options))
        two = fmt.build(2, self.chat, self.options[::-1])
        self.assertEqual(one.label(self.chat.target), 2)
        self.assertEqual(two.label(self.chat.target), 1)
        self.assertEqual(two.label(NONE), 0)
        self.assertIsNone(one.label("unknown"))
        self.assertIsNone(fmt.build(2, self.chat, []).label(NONE))

    def test_long_middle_offer(self):
        msgs = ((True, "x"*5000), (False, "z"*1000+"4,5 млн"+"y"*1000), (True, "Нет"))
        c = replace(self.chat, messages=msgs)
        body, clipped, missing = dialogue(c, self.options, 150, list)
        self.assertTrue(clipped)
        self.assertEqual(missing, 0)
        self.assertIn("4,5 млн", body)
        self.assertLessEqual(len(body), 150)
        self.assertNotIn("x"*100, body)


@unittest.skipUnless(importlib.util.find_spec("peft"), "requires requirements-qwen.txt")
class BatchTests(unittest.TestCase):
    def test_selective_abstention(self):
        from price.qabstain import veto
        chat = Chat("7", "Transport", ((False, "А 40?"),), None)
        votes = ["40", "40", NONE]
        scores = {"40": -.8, NONE: -.6}
        self.assertEqual(veto(chat, "40", votes, -1., scores), NONE)
        self.assertEqual(veto(chat, "40", votes, 1., scores), "40")
        self.assertEqual(veto(chat, "40", votes, -1., {NONE: -1.}), "40")
        self.assertEqual(veto(chat, "40", votes, -1., {"40": -.6, NONE: -.6}), "40")
        self.assertEqual(veto(chat, "40", ["40"]*3, -1., scores), "40")
        self.assertEqual(veto(chat, NONE, votes, -1., scores), NONE)

    def test_pairwise_comparison(self):
        from price.qpair import alternative, choose, prompts
        self.assertEqual(alternative("90", [NONE, "90", "90"]), NONE)
        self.assertIsNone(alternative("90", [NONE, "90", "110"]))
        self.assertIsNone(alternative("90", [NONE, "110"]))
        chat = Chat("7", "Transport", ((False, "Могу за 90."),), None)
        fmt = Formatter(CharTokenizer(), 1024)
        first, second = prompts(fmt, chat, NONE, "90", 0)
        self.assertIn("A) NONE\nB) 90", fmt.tokenizer.decode(first.ids))
        self.assertIn("A) 90\nB) NONE", fmt.tokenizer.decode(second.ids))
        self.assertEqual(choose(NONE, "90", [NONE, "90", 3., 1.])["presence"], NONE)
        strong = choose(NONE, "90", [NONE, "90", 3., 3.])
        self.assertEqual(strong, {"baseline": NONE, "presence": "90", "amount": NONE})
        self.assertEqual(choose("90", "110", ["90", "110", 3., 3.])["amount"], "110")

    def test_numeric_disagreement_and_trim(self):
        from price.refine import HEADS, alternate, trim_extra
        chat = Chat("7", "Goods", ((False, "Хочу за 2500 сегодня, могу за 2800 руб"),), None)
        votes = ["2500", "2500", "2800 руб"]
        self.assertEqual(alternate(chat, "2500", votes, {"2800 руб": 2.}), "2800 руб")
        self.assertEqual(alternate(chat, NONE, votes, {"2800 руб": 2.}), NONE)
        self.assertEqual(alternate(chat, "2500", votes, {"2800": 2.}), "2500")
        self.assertEqual(alternate(chat, "2800 руб", ["2800"], {"2800": 2.}), "2800 руб")
        ab = {name: {"2500": 2.} for name in (*HEADS, "AB-mix")}
        self.assertEqual(trim_extra(chat, "2500 сегодня", ab), "2500")
        money = Chat("7", "Goods", ((False, "За 2500 рублей?"),), None)
        self.assertEqual(trim_extra(money, "2500 рублей", ab), "2500 рублей")
        ab["AB-mix"] = {}
        self.assertEqual(trim_extra(chat, "2500 сегодня", ab), "2500 сегодня")

    def test_hard_case_arbitration(self):
        from price.qarbiter import policies
        chat = Chat("7", "Goods", ((False, "За 2500?"),), None)
        base = {"combined": NONE, "control": NONE, "trim": NONE}
        row = (chat, base, ["2500", NONE, NONE], {}, {"2500": 3.}, 3.)
        yes, no = {"2500": 3.}, {"2500": -3.}
        self.assertEqual(policies(row, [yes, yes])["presence"], "2500")
        self.assertEqual(policies(row, [yes, no])["presence"], NONE)
        self.assertEqual(policies((*row[:-1], -3.), [yes, yes])["presence"], NONE)

    def test_scoring_answers_requires_model_support(self):
        from price.qconfidence import decide
        chat = Chat("7", "Transport", ((False, "За 30 или 35?"),), None)
        row = ("val", chat, NONE, ["30", NONE, NONE], {"AB-mix": {"30": -2.}},
               {"30": 1.}, 1.)
        strong = {"30": -.01, NONE: -3.}
        self.assertEqual(decide(row, strong)["presence"], "30")
        self.assertEqual(decide(row, strong)["confident"], "30")
        self.assertEqual(decide((*row[:-1], -1.), strong)["presence"], NONE)
        self.assertEqual(decide(row, {"35": -.01, NONE: -3.})["presence"], NONE)
        self.assertEqual(decide(row, {"30": -.01, NONE: -.1})["confident"], NONE)
        self.assertEqual(decide(row, {"30": -.01})["sequence"], NONE)
        # A previous change in the final ensemble has priority over greedy votes.
        protected = (*row[:2], "35", *row[3:])
        self.assertEqual(set(decide(protected, strong).values()), {"35"})

    def test_conservative_currency_suffix(self):
        from price.postprocess import correct_boundary
        chat = Chat("7", "Goods", ((True, "12000 руб"), (False, "За 12,5к или 1000?")), "12,5к")
        self.assertEqual(correct_boundary(chat, "12,5", ["12,5к"]), "12,5к")
        self.assertEqual(correct_boundary(chat, "100", ["1000", "12000 руб"]), "100")
        self.assertEqual(correct_boundary(chat, "12000", ["12000 руб"]), "12000")
        self.assertEqual(correct_boundary(chat, NONE, ["12,5к"]), NONE)

    def test_direct_prompt_and_answer_boundary(self):
        from price.qspan import SpanFormatter
        chat = Chat("7", "Goods", ((False, "За 12,5к?"),), "12,5к")
        fmt = SpanFormatter(CharTokenizer(), 1024)
        prompt, visible = fmt.build(0, chat, ["12,5к"])
        self.assertEqual((prompt, visible), fmt.build(0, replace(chat, target=NONE), ["12,5к"]))
        ex = fmt.example(prompt, chat.target, visible)
        self.assertEqual(ex.answer_start, len(prompt.ids))
        self.assertEqual(ex.ids[:ex.answer_start], prompt.ids)
        self.assertEqual(ex.ids[ex.answer_start:], fmt.encode(chat.target) + [0])
        self.assertIsNone(fmt.example(prompt, "12", "Отсутствует"))

    def test_direct_answers_and_vote(self):
        from price.qensemble import log_pool, oracle, vote
        from price.qspan import valid_answer
        self.assertEqual(vote("100", NONE, "90"), "100")
        self.assertEqual(vote("100", NONE, NONE), NONE)
        self.assertEqual(log_pool({"100": 2.}, {"100": 0., "90": 1.}), {"100": 1.})
        chat = Chat("7", "Goods", ((True, "100"), (False, "90 руб")), "90 руб")
        self.assertTrue(valid_answer(chat, chat.target))
        for invalid in ("100", "90 РУБ", " 90 руб", ""):
            self.assertFalse(valid_answer(chat, invalid))
        pred = {"AB-mix": {"7": "90"}, "Q1": {"7": NONE}, "Q2": {"7": "90 руб"}}
        result = oracle([chat], pred, {"7": {"90"}}, pred["Q2"])
        self.assertEqual(result["Q1 list"]["7"], NONE)
        self.assertEqual(result["Q1 list + Q2"]["7"], chat.target)

    def test_outer_labels_do_not_change_thresholds_or_predictions(self):
        from price.data import VERTICALS
        from price.qreport import evaluate_choices
        cal = [Chat(str(i), v, ((False, "44"),), "44") for i, v in enumerate(VERTICALS)]
        held = [replace(c, chat_id="h"+c.chat_id) for c in cal]
        options = {"Q": {c.chat_id: {"44": -.9} for c in cal + held}}
        fixed, tuned, cuts = evaluate_choices(cal, held, options)
        changed = [replace(c, target=NONE) for c in held]
        self.assertEqual((fixed, tuned, cuts), evaluate_choices(cal, changed, options))
        self.assertEqual(cuts, [["Q", -1.]])
        self.assertEqual(set(fixed["Q"].values()), {NONE})
        self.assertEqual(set(tuned["Q"].values()), {"44"})

    def test_groups_and_limits(self):
        from price.qmodel import batches, epoch
        rows = [Prompt(i, [1] * (i+1), ("x",), False, 0) for i in range(71)]
        groups = epoch(rows, 42)
        self.assertEqual(groups, epoch(rows, 42))
        self.assertEqual(sorted(p.index for g in groups for p in g), list(range(71)))
        for g in groups:
            self.assertLessEqual(len(g), 16)
            for batch in batches(g, 150, 6):
                self.assertLessEqual(len(batch), 6)
                self.assertLessEqual(max(len(p.ids) for p in batch)*len(batch), 150)
