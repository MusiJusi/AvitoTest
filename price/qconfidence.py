"""Score entire Q2 strings including EOS on disputed decisions."""
import argparse
from collections import defaultdict
from dataclasses import replace
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .compare import winner
from .data import NONE, VERTICALS
from .nested import prepare
from .pilot import paired_results, score_row
from .postprocess import correct_boundary
from .qdata import read_ab, tokenizer
from .qensemble import vote
from .qfinal_predict import guess
from .qmodel import attach, batches, load_base
from .qspan import SpanFormatter, span_loss
from .qsubmission import PILOT, adapter_info, read_json, sha
from .qtrain import verify_weights
from .refine import records
from .specialist import shortlist
from .strong import write_scores


ROOT = Path("artifacts/stage8/confidence")


@torch.inference_mode()
def log_likelihoods(model, rows, pad):
    """Teacher-forced log P(string + EOS | dialogue); right padding is causal."""
    width = max(len(row.ids) for row in rows)
    ids = torch.tensor([r.ids + [pad]*(width-len(r.ids)) for r in rows], device="cuda")
    base = model.get_base_model()
    owners, positions, targets = [], [], []
    for i, row in enumerate(rows):
        answer = row.ids[row.answer_start:]
        owners.extend([i] * len(answer))
        positions.extend(range(row.answer_start-1, len(row.ids)-1))
        targets.extend(answer)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = base.lm_head(hidden[owners, positions]).float()
    losses = F.cross_entropy(logits, torch.tensor(targets, device="cuda"), reduction="none")
    sizes = [len(row.ids) - row.answer_start for row in rows]
    return [-part.sum().item() for part in losses.split(sizes)]


def cases(split):
    if split == "dev":
        chats, plan = prepare(1)
        ab = read_ab(chats, plan, False)
        q1 = read_json(PILOT / "choice42/choice.json")["scores"]
        q2 = read_json(PILOT / "span42/span.json")["scores"]
        for name, ix in (("C", plan.cal), ("E", plan.test)):
            for index in ix:
                c = chats[index]
                k = c.chat_id
                votes = [guess(q1[k]), q2[k]["prediction"], guess(ab[k]["AB-mix"])]
                old = correct_boundary(c, vote(*votes), votes)
                yield name, c, old, votes, ab[k], q1[k], None
    else:
        folder = Path("artifacts/stage7/val")
        q1 = read_json(folder / "choice.json")["scores"]
        for c, variants, votes, ab, q4, intent in records(split):
            yield split, c, variants["combined"], votes, ab, q1[c.chat_id], intent


def score_cases(split, rows):
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / f"{split}.json"
    folder, info = adapter_info("span")
    cfg = dict(train=info, input=sha(Path("train.csv" if split == "dev" else split + ".csv")),
               code=sha(Path(__file__)))
    if path.exists():
        doc = read_json(path)
        if doc["config"] != cfg:
            raise ValueError("Changed inputs for Q2")
        return doc["scores"]
    verify_weights()
    tok = tokenizer()
    fmt = SpanFormatter(tok, info["config"]["length"])
    examples, owners = [], {}
    for _, c, base, votes, ab, q1, _ in rows:
        if len(set(votes)) == 1:
            continue
        blind = replace(c, target=None)
        prompt, text = fmt.build(0, blind, shortlist(ab))
        options = sorted({NONE, base, *votes, winner(q1)[0], winner(ab["AB-mix"])[0]})
        for value in options:
            idx = len(examples)
            example = fmt.example(replace(prompt, index=idx), value, text)
            if example:
                owners[idx] = (c.chat_id, value)
                examples.append(example)
    print(split, "sequences", len(examples), flush=True)
    model = attach(load_base(), folder / "adapter", train=False)
    values = defaultdict(dict)
    done = 0
    start = time.perf_counter()
    for batch in batches(sorted(examples, key=lambda x: len(x.ids)), 2048, 12):
        scores = log_likelihoods(model, batch, tok.pad_token_id)
        if done == 0:
            with torch.inference_mode():
                reference = span_loss(model, batch, tok.pad_token_id).item()
            measured = sum(-s / (len(r.ids)-r.answer_start) for r, s in zip(batch, scores))
            if not math.isclose(reference, measured, abs_tol=1e-4):
                raise ValueError("Q2 log probability check failed")
        for item, score in zip(batch, scores, strict=True):
            k, value = owners[item.index]
            values[k][value] = score
        done += len(batch)
        if done % 50 < len(batch) or done == len(examples):
            print(split, done, "/", len(examples), round(time.perf_counter()-start), flush=True)
        if torch.cuda.memory_reserved() >= 8192*2**20:
            torch.cuda.empty_cache()
    write_scores(path, cfg, values)
    return values


def decide(row, scores):
    name, chat, old, votes, ab, q1, intent = row
    out = {k: old for k in ("baseline", "sequence", "confident", "presence")}
    if not scores or NONE not in scores:
        return out
    # Replace greedy decoding by maximum likelihood on the competing strings.
    best = max(scores, key=scores.get)
    original = correct_boundary(chat, vote(*votes), votes)
    if old != original:
        return out
    new = correct_boundary(chat, vote(votes[0], best, votes[2]), [*votes, best])
    out["sequence"] = new
    if best != votes[1] and scores[best] - scores.get(votes[1], math.inf) >= 1.:
        out["confident"] = new
    # Require strong likelihood from Q2 plus support from at least one other model.
    # For dev we only have Q1 and encoder support. On val also require Q5.
    quote, ll = winner({k: v for k, v in scores.items() if k != NONE})
    if quote != NONE:
        margin = ll - scores[NONE]
        if old == NONE and margin >= 2. and quote in (winner(q1)[0], winner(ab["AB-mix"])[0]):
            if intent is None or intent >= 0:
                out["presence"] = correct_boundary(chat, quote, votes)
        if old != NONE and margin <= -2. and (intent is None or intent < 0):
            out["presence"] = NONE
    return out


def run(split):
    torch.set_num_threads(4)
    rows = list(cases(split))
    scores = score_cases(split, rows)
    for subset in sorted({r[0] for r in rows}):
        chats = []
        results = defaultdict(dict)
        for row in rows:
            if row[0] != subset:
                continue
            c = row[1]
            chats.append(c)
            blind = (subset, replace(c, target=None), *row[2:])
            for n, value in decide(blind, scores.get(c.chat_id)).items():
                results[n][c.chat_id] = value
        print(subset, *VERTICALS, "macro")
        for name, pred in results.items():
            print(*score_row(name, chats, pred))
        print(paired_results(chats, results["baseline"], results, subset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "val"), required=True)
    run(parser.parse_args().split)
