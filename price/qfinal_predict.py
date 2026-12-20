"""Reproducible low-memory prediction and fixed ensembles for the deadline run."""
import argparse
from collections import Counter
from dataclasses import replace
import math
import time
from pathlib import Path

import torch

from .compare import pool, predict, winner, write_predictions
from .data import NONE, VERTICALS, read_chats
from .eda import table
from .metric import evaluate, macro_f1, read_answer
from .pilot import error_rows, paired_results, score_row
from .qdata import tokenizer
from .qensemble import vote
from .qfinal import EXISTS, OUT, FinalFormatter
from .qmodel import attach, batches, load_base, score
from .qsubmission import DEST, llm_stage, read_ab, read_json, sha, validate_llm
from .qtrain import memory, verify_weights, write_json
from .specialist import shortlist
from .strong import write_scores


def paths(split):
    source = Path(f"{split}.csv")
    directory = OUT / split
    directory.mkdir(exist_ok=True, parents=True)
    base = directory if split == "val" else DEST
    return source, directory, base


def inputs(split):
    source, directory, base = paths(split)
    chats = read_chats(source, labeled=split == "val")
    ab, ab_hash = read_ab(chats, base, sha(source))
    return chats, ab, ab_hash, directory, base


def check_scores(chats, ab, mode, scores, partial=False):
    by_id = {c.chat_id: c for c in chats}
    if not scores.keys() <= by_id.keys() or (not partial and scores.keys() != by_id.keys()):
        raise ValueError("Prediction IDs do not match")
    for key, row in scores.items():
        expected = [EXISTS] if mode == "intent" else shortlist(ab[key])
        if sorted(row) != expected:
            raise ValueError("Different output options")


def adapter(mode):
    directory = OUT / mode
    info = read_json(directory / "trained.json")
    if sha(directory / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Adapter checksum mismatch")
    for name, fingerprint in info["config"]["code"].items():
        if sha(Path(__file__).with_name(name)) != fingerprint:
            raise ValueError(f"Code differs from training: {name}")
    return directory, info


def predict_stage(split, mode, budget):
    chats, ab, ab_hash, directory, _ = inputs(split)
    model_mode = "intent" if mode == "intent" else "choice"
    folder, info = adapter(model_mode)
    cfg = dict(input=sha(Path(f"{split}.csv")), ab=ab_hash, mode=mode, budget=budget,
               train=info, code=sha(Path(__file__)))
    output = directory / f"full-{mode}.json"
    partial = directory / f"full-{mode}-partial.json"
    scores = {}
    if output.exists():
        doc = read_json(output)
        if doc["config"] != cfg:
            raise ValueError("Prediction configuration changed")
        check_scores(chats, ab, mode, doc["scores"])
        print("Already completed", split, mode, flush=True)
        return
    if partial.exists():
        doc = read_json(partial)
        if doc["config"] != cfg:
            raise ValueError("Incompatible partial predictions")
        scores.update(doc["scores"])
        check_scores(chats, ab, mode, scores, partial=True)
    verify_weights()
    tok = tokenizer()
    fmt = FinalFormatter(tok, info["config"]["length"], model_mode)
    rows = []
    for i, chat in enumerate(chats):
        if chat.chat_id in scores:
            continue
        candidates = shortlist(ab[chat.chat_id])
        if mode == "reverse":
            candidates.reverse()
        rows.append(fmt.build(i, replace(chat, target=None), candidates))
    model = attach(load_base(), folder / "adapter", train=False)
    labels = torch.tensor(fmt.labels, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start, initial, saved = time.perf_counter(), len(scores), len(scores)
    for batch in batches(sorted(rows, key=lambda r: len(r.ids)), budget, 16):
        for index, result in score(model, batch, labels, tok.pad_token_id, budget).items():
            scores[chats[index].chat_id] = result
        if len(scores) - saved >= 100 or saved == initial:
            saved = len(scores)
            write_scores(partial, cfg, scores)
            elapsed = time.perf_counter() - start
            eta = elapsed / max(1, len(scores) - initial) * (len(chats) - len(scores))
            print(split, mode, len(scores), "/", len(chats), "remaining_s", round(eta), memory(), flush=True)
        if torch.cuda.memory_reserved() >= 8192 * 2**20:
            torch.cuda.empty_cache()
    check_scores(chats, ab, mode, scores)
    write_scores(output, cfg, scores)
    write_json(directory / f"full-{mode}-stats.json",
               dict(seconds=time.perf_counter() - start, resumed=initial, peak=memory()))
    print("Completed", split, mode, len(scores), flush=True)


def load_full(chats, ab, ab_hash, directory, mode):
    doc = read_json(directory / f"full-{mode}.json")
    _, info = adapter("intent" if mode == "intent" else "choice")
    if doc["config"]["ab"] != ab_hash or doc["config"]["train"] != info:
        raise ValueError("Mismatched full-train prediction sources")
    check_scores(chats, ab, mode, doc["scores"])
    return doc["scores"]


def guess(scores):
    return predict([winner(scores)], 0.)[0]


def intent_margin(ab, intent):
    """Undo the known subsampling of straightforward negative examples."""
    hardest = max(winner(ab[h])[1] for h in ("A-mix", "B-mix", "AB-mix"))
    # 2,000 of 12,556 easy negatives were selected on the fixed train OOF.
    # All positives and all hard negatives were retained.
    return intent[EXISTS] + (math.log(2000 / 12556) if hardest < -2.0 else 0.)


def combine_row(ab, q1, q2, forward, reverse, intent=None):
    """Predeclared policies. All ties between exact strings favour Q4, then Q1."""
    baseline = guess(ab["AB-mix"])
    first = guess(q1)
    direct = q2["prediction"]
    q4_scores = pool([forward, reverse])
    q4 = guess(q4_scores)
    original = vote(first, direct, baseline)
    new = vote(q4, first, direct, baseline)
    result = {"stage6": original, "Q4-forward": guess(forward), "Q4-TTA": q4, "Q4-vote": new}
    if intent is not None:
        # Strong binary evidence permits correcting a unanimous prediction.
        # To restore a price, require some support for the exact string from Q4.
        margin = intent_margin(ab, intent)
        best, price_margin = winner(q4_scores)
        gated = new
        if new != NONE and margin <= -2.0:
            gated = NONE
        elif new == NONE and margin >= 2.0 and price_margin >= -2.0:
            gated = best
        result["Q5-gated"] = gated
        # Treat both LLM intent and Q4 as individual existence votes.
        # When recovering a rejected offer, use Q4's strongest positive option.
        positive = sum(p != NONE for p in (q4, first, direct, baseline)) + int(margin >= 0.)
        accepted = NONE
        if positive >= 3:
            options = [p for p in (q4, first, direct, baseline) if p != NONE]
            accepted = vote(*options)
        result["Q5-factorized"] = accepted
    return result


def predictions(split, use_intent):
    chats, ab, ab_hash, directory, base = inputs(split)
    q1 = read_json(base / "choice.json")["scores"]
    q2 = read_json(base / "span.json")["scores"]
    validate_llm("choice", chats, ab, q1)
    validate_llm("span", chats, ab, q2)
    forward = load_full(chats, ab, ab_hash, directory, "choice")
    reverse = load_full(chats, ab, ab_hash, directory, "reverse")
    intent = load_full(chats, ab, ab_hash, directory, "intent") if use_intent else None
    result = {}
    for chat in chats:
        k = chat.chat_id
        row = combine_row(ab[k], q1[k], q2[k], forward[k], reverse[k], intent[k] if intent else None)
        for name, pred in row.items():
            result.setdefault(name, {})[k] = pred
    return chats, result, directory


def report(use_intent):
    chats, results, directory = predictions("val", use_intent)
    baseline = results["stage6"]
    parts = ["# Full-train Qwen evaluation on val",
             "All new adapters were fitted on train. No validation labels enter the fit. "
             "The historical validation set has been inspected in earlier stages, and this "
             "comparison does not constitute a fresh nested cross-validation.",
             table("Exact macro-F1", ["Variant", *VERTICALS, "Macro-F1"],
                   [score_row(name, chats, p) for name, p in results.items()]),
             paired_results(chats, baseline, results, "Paired comparison with stage 6"),
             table("Errors", ["Variant", "Category", "False positive", "False negative",
                              "Wrong exact text", "Total"], error_rows(chats, results))]
    text = "\n\n".join(parts) + "\n"
    path = directory / ("report-intent.md" if use_intent else "report-choice.md")
    path.write_text(text, encoding="utf-8")
    print(text, flush=True)
    for name, p in results.items():
        write_predictions(chats, p, directory / f"{name}.csv")


def assemble(policy, use_intent):
    chats, results, directory = predictions("test", use_intent)
    previous = read_answer(DEST / "answer.csv")
    if results["stage6"] != previous:
        raise ValueError("Stage-6 reconstruction changed")
    selected = results[policy]
    output = directory / policy / "answer.csv"
    write_predictions(chats, selected, output)
    counts = {v: Counter() for v in VERTICALS}
    for c in chats:
        stats = counts[c.vertical]
        p = selected[c.chat_id]
        stats["n"] += 1
        stats["positive"] += p != NONE
        stats["changed"] += p != previous[c.chat_id]
    info = dict(policy=policy, rows=len(chats), sha256=sha(output),
                categories={v: dict(c) for v, c in counts.items()})
    write_json(output.parent / "stats.json", info)
    print(info, "\nSubmission", output.resolve(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("choice", "reverse", "intent", "old-choice", "old-span",
                                          "report", "assemble"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--with-intent", action="store_true")
    parser.add_argument("--policy", choices=("stage6", "Q4-forward", "Q4-TTA", "Q4-vote",
                                             "Q5-gated", "Q5-factorized"), default="Q4-vote")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "report":
        report(args.with_intent)
    elif args.stage == "assemble":
        assemble(args.policy, args.with_intent)
    elif args.stage.startswith("old-"):
        source, directory, _ = paths(args.split)
        if args.split != "val":
            raise ValueError("Saved test predictions already exist")
        llm_stage(read_chats(source, labeled=True), directory, sha(source), args.stage[4:], args.budget)
    else:
        predict_stage(args.split, args.stage, args.budget)
