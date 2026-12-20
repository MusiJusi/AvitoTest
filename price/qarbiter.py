"""Evaluate the extra adapter on disagreements using fixed fusion policies."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import time

import torch

from .compare import pool, write_predictions
from .data import NONE, VERTICALS
from .metric import read_answer
from .oracle import gap
from .pilot import error_rows, paired_results, score_row
from .postprocess import correct_boundary
from .qdata import tokenizer
from .qdifficult import ROOT, LENGTH
from .qfinal import OUT
from .qfinal_predict import guess
from .qmodel import attach, batches, load_base, score
from .qprompt import Formatter
from .qsubmission import read_json, sha
from .qtrain import verify_weights, write_json
from .refine import alternate, records, trim_extra
from .specialist import shortlist
from .strong import version, write_scores


POLICIES = ("control", "combined", "presence", "two_adapters", "specialist")


def needs_review(row):
    chat, variants, votes, ab, q4, intent = row
    price = variants["combined"]
    return (any(v != price for v in votes) or guess(q4) != price
            or (intent >= 0) != (price != NONE))


def infer(split, rows):
    path = ROOT / f"{split}.json"
    info = read_json(ROOT / "trained.json")
    weights = ROOT / "adapter/adapter_model.safetensors"
    if info["weights"] != sha(weights) or info["config"]["dataset"] != version(Path(".")):
        raise ValueError("Adapter or data checksum mismatch")
    cfg = dict(train=info, input=sha(Path(f"{split}.csv")), length=LENGTH, budget=2048)
    review = [r for r in rows if needs_review(r)]
    expected = {r[0].chat_id: shortlist(r[3]) for r in review}
    print(split, "disagreements", len(review), flush=True)
    if path.exists():
        doc = read_json(path)
        if doc["config"] != cfg:
            raise ValueError("Difficult-case cache configuration mismatch")
        results = doc["scores"]
    else:
        verify_weights()
        tok = tokenizer()
        fmt = Formatter(tok, LENGTH)
        prompts = []
        for i, row in enumerate(review):
            c = replace(row[0], target=None)
            opts = expected[c.chat_id]
            prompts.append(fmt.build(2*i, c, opts))
            prompts.append(fmt.build(2*i + 1, c, opts[::-1]))
        model = attach(load_base(), ROOT / "adapter", train=False)
        labels = torch.tensor(fmt.labels, device="cuda")
        raw = {}
        start = time.perf_counter()
        for batch in batches(sorted(prompts, key=lambda x: len(x.ids)), cfg["budget"], 16):
            raw.update(score(model, batch, labels, tok.pad_token_id, cfg["budget"]))
            if len(raw) % 50 < len(batch) or len(raw) == len(prompts):
                print(split, len(raw), "/", len(prompts), round(time.perf_counter()-start), flush=True)
            if torch.cuda.memory_reserved() >= 8192 * 2**20:
                torch.cuda.empty_cache()
        results = {r[0].chat_id: [raw[2*i], raw[2*i+1]] for i, r in enumerate(review)}
        write_scores(path, cfg, results)
    if results.keys() != expected.keys():
        raise ValueError("Disagreement set mismatch")
    for k, pair in results.items():
        if len(pair) != 2 or any(sorted(v) != expected[k] for v in pair):
            raise ValueError("Candidate set mismatch")
    return results


def policies(row, pair):
    chat, variants, votes, ab, q4, intent = row
    price = variants["combined"]
    out = {name: price for name in POLICIES}
    out["control"] = variants["control"]
    if pair is None:
        return out
    q6 = pool(pair)
    candidate = guess(q6)
    stable = all(guess(s) == candidate for s in pair)
    if not stable or candidate == price:
        return out
    if (candidate == NONE) != (price == NONE):
        # A reversal of presence requires both other Qwen adapters to agree.
        if ((candidate != NONE) == (intent >= 0) and guess(q4) == candidate
                and candidate in votes and gap(q6) >= 1.):
            out["presence"] = correct_boundary(chat, candidate, votes)
            out["two_adapters"] = out["specialist"] = out["presence"]
        return out
    if price == NONE or variants["trim"] != variants["control"]:
        return out
    # For two distinct numbers require support from an original prediction.
    # The specialist can break a tie or confirm Q4, preserving the suffix rule.
    if candidate in votes and gap(q6) >= 1.:
        out["specialist"] = alternate(chat, price, votes, q6)
    if guess(q4) == candidate and gap(q6) >= 1.:
        supported = correct_boundary(chat, candidate, votes)
        if supported != price:
            out["two_adapters"] = trim_extra(chat, supported, ab)
    return out


def run(split, policy):
    torch.set_num_threads(4)
    rows = list(records(split))
    scores = infer(split, rows)
    answers = {n: {} for n in POLICIES}
    chats = [r[0] for r in rows]
    for row in rows:
        k = row[0].chat_id
        blind = (replace(row[0], target=None), *row[1:])
        for name, result in policies(blind, scores.get(k)).items():
            answers[name][k] = result
    if split == "val":
        print("Variant", *VERTICALS, "Macro-F1")
        for name, result in answers.items():
            print(*score_row(name, chats, result))
        print(paired_results(chats, answers["combined"], answers, "Relative to the two rules"))
        print(paired_results(chats, answers["control"], answers, "Relative to 0.92774 recipe"))
        for row in error_rows(chats, answers):
            print(*row)
        return
    if read_answer(OUT / "test/Q3-Q5-suffix/answer.csv") != answers["control"]:
        raise ValueError("Cannot reproduce the prior submission")
    if read_answer(OUT / "test/final/answer.csv") != answers["combined"]:
        raise ValueError("Rule comparison mismatch")
    output = ROOT.parent / policy / "answer.csv"
    write_predictions(chats, answers[policy], output)
    changes = Counter(c.vertical for c in chats if answers[policy][c.chat_id] != answers["control"][c.chat_id])
    write_json(output.parent / "stats.json", dict(rows=len(chats), policy=policy, changes=dict(changes),
                                                  sha256=sha(output)))
    print(output.resolve(), changes, sha(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--policy", choices=POLICIES, default="combined")
    args = parser.parse_args()
    run(args.split, args.policy)
