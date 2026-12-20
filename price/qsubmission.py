"""Offline provisional submission from the saved stage-4 and stage-6 models."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time

import torch

from .compare import combine, pool, predict, winner, write_predictions
from .data import NONE, VERTICALS, read_chats
from .metric import read_answer, validate_ids
from .models import FOLDS
from .predict_strong import run_family
from .qdata import OUT, Formatter, tokenizer
from .qensemble import vote
from .qmodel import attach, batches, load_base, score
from .qspan import SpanFormatter, generate, valid_answer
from .qtrain import memory, verify_weights, write_json
from .specialist import shortlist
from .strong import HEADS, ROOT, version, write_scores

PILOT = OUT / "outer1"
RECIPE = ROOT / "combined/recipe.json"
DEST = Path("artifacts/submission6")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_sources(chats, scores, heads):
    """Check all spans against buyer text before constructing any LLM prompts."""
    if set(scores) != {c.chat_id for c in chats}:
        raise ValueError("Unexpected encoder prediction IDs")
    for chat in chats:
        row = scores[chat.chat_id]
        if set(row) != set(heads):
            raise ValueError("Unexpected encoder heads")
        for values in row.values():
            if any(value == NONE or not valid_answer(chat, value) for value in values):
                raise ValueError("Invalid source candidate")


def encoder_stage(chats, directory, source_sha):
    recipe = read_json(RECIPE)
    if recipe["version"] != version(Path(".")) or len(recipe["families"]) != 2:
        raise ValueError("Incompatible stage-4 recipe")
    torch.use_deterministic_algorithms(True)
    families = []
    fingerprints = []
    for family in recipe["families"]:
        folder = ROOT / family
        cache = directory / f"{family}.json"
        files = [folder / f"fold{f}{suffix}" for f in range(1, FOLDS+1)
                 for suffix in (".safetensors", f"-e{recipe['epoch']}.json")]
        config = dict(input=source_sha, recipe=recipe, model=family,
                      weights={p.name: sha(p) for p in files})
        if cache.exists():
            doc = read_json(cache)
            if doc["config"] != config:
                raise ValueError("Invalid encoder cache")
            pooled = doc["scores"]
        else:
            folds = run_family(chats, folder, recipe, all_heads=True)
            for fold in folds:
                audit_sources(chats, fold, HEADS)
            pooled = {}
            for chat in chats:
                key = chat.chat_id
                pooled[key] = {head: pool([fold[key][head] for fold in folds]) for head in HEADS}
            write_scores(cache, config, pooled)
        audit_sources(chats, pooled, HEADS)
        families.append(pooled)
        fingerprints.append(sha(cache))
        gc.collect()
        torch.cuda.empty_cache()
    ab = combine(*families)
    audit_sources(chats, ab, [f"{family}-{head}" for family in ("A", "B", "AB") for head in HEADS])
    write_scores(directory / "ab.json", dict(input=source_sha, recipe=recipe, family_scores=fingerprints), ab)
    print("Combined encoder scores", len(ab), flush=True)


def read_ab(chats, directory, source_sha):
    path = directory / "ab.json"
    doc = read_json(path)
    if doc["config"]["input"] != source_sha or doc["config"]["recipe"] != read_json(RECIPE):
        raise ValueError("Wrong prediction input or recipe")
    audit_sources(chats, doc["scores"], [f"{family}-{head}" for family in ("A", "B", "AB") for head in HEADS])
    return doc["scores"], sha(path)


def adapter_info(mode):
    folder = PILOT / ("choice42" if mode == "choice" else "span42")
    info = read_json(folder / "trained.json")
    if sha(folder / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Adapter checksum mismatch")
    for name, fingerprint in info["config"]["code"].items():
        if sha(Path(__file__).with_name(name)) != fingerprint:
            raise ValueError(f"Code differs from training: {name}")
    return folder, info


def records(chats, tok, options, mode, length):
    fmt = (Formatter if mode == "choice" else SpanFormatter)(tok, length)
    rows = []
    for i, chat in enumerate(chats):
        candidates = shortlist(options[chat.chat_id])
        row = fmt.build(i, chat, candidates)
        rows.append(row if mode == "choice" else row[0])
    print("Prompts", mode, len(rows), "tokens", sum(len(r.ids) for r in rows),
          "clipped", sum(r.clipped for r in rows), "lost options", sum(r.invisible for r in rows), flush=True)
    return rows, fmt


def validate_llm(mode, chats, ab, scores, complete=True):
    ids = {c.chat_id for c in chats}
    if not scores.keys() <= ids or (complete and scores.keys() != ids):
        raise ValueError("Unexpected LLM prediction IDs")
    by_id = {c.chat_id: c for c in chats}
    for key, row in scores.items():
        if mode == "choice":
            if set(row) != set(shortlist(ab[key])):
                raise ValueError("Invalid candidate set")
        elif not valid_answer(by_id[key], row["prediction"]):
            raise ValueError("Invalid extracted price")


def llm_stage(chats, directory, source_sha, mode, budget):
    if budget < 1024:
        raise ValueError("Budget must fit one prompt")
    ab, ab_hash = read_ab(chats, directory, source_sha)
    folder, info = adapter_info(mode)
    cfg = dict(input=source_sha, ab=ab_hash, mode=mode, budget=budget, train=info,
               code=sha(Path(__file__)))
    final, partial = directory / f"{mode}.json", directory / f"{mode}-partial.json"
    if final.exists():
        doc = read_json(final)
        if doc["config"] != cfg:
            raise ValueError("Stale completed predictions")
        validate_llm(mode, chats, ab, doc["scores"])
        print(mode, "already complete", flush=True)
        return
    results = {}
    if partial.exists():
        doc = read_json(partial)
        if doc["config"] != cfg:
            raise ValueError("Incompatible partial predictions")
        results.update(doc["scores"])
        validate_llm(mode, chats, ab, results, complete=False)
    verify_weights()
    tok = tokenizer()
    rows, fmt = records(chats, tok, ab, mode, info["config"]["length"])
    model = attach(load_base(), folder / "adapter", train=False)
    labels = torch.tensor(fmt.labels, device="cuda")
    pad = tok.pad_token_id
    pending = sorted([r for r in rows if chats[r.index].chat_id not in results],
                     key=lambda row: len(row.ids))
    torch.cuda.reset_peak_memory_stats()
    initial, start = len(results), time.perf_counter()
    saved = initial
    for i, group in enumerate(batches(pending, budget, 16)):
        if mode == "choice":
            raw = score(model, group, labels, pad, budget)
        else:
            raw = generate(model, group, tok, budget)
        for row in group:
            chat = chats[row.index]
            if mode == "choice":
                results[chat.chat_id] = raw[row.index]
            else:
                text, ended = raw[row.index]
                valid = ended and valid_answer(chat, text)
                results[chat.chat_id] = dict(prediction=text if valid else NONE, invalid=not valid, ended=ended)
        if len(results) - saved >= 100 or i == 0:
            saved = len(results)
            write_scores(partial, cfg, results)
            elapsed = time.perf_counter()-start
            count = len(results)-initial
            eta = elapsed / count * (len(rows)-len(results))
            print(mode, len(results), "/", len(rows), "elapsed_s", round(elapsed),
                  "eta_s", round(eta), memory(), flush=True)
        if torch.cuda.memory_reserved() >= 8192*2**20:
            torch.cuda.empty_cache()
    validate_llm(mode, chats, ab, results)
    write_scores(final, cfg, results)
    write_json(directory / f"{mode}-stats.json", dict(seconds=time.perf_counter()-start,
                                                    peak=memory(), resumed=initial))
    print(mode, "complete", len(results), flush=True)


def assemble(chats, directory, source_sha):
    ab, ab_hash = read_ab(chats, directory, source_sha)
    data = {}
    for mode in ("choice", "span"):
        folder, info = adapter_info(mode)
        doc = read_json(directory / f"{mode}.json")
        if (doc["config"]["input"] != source_sha or doc["config"]["ab"] != ab_hash or
                doc["config"]["train"] != info):
            raise ValueError("Mismatched sources for voting")
        validate_llm(mode, chats, ab, doc["scores"])
        data[mode] = doc["scores"]
    values = {}
    counts = {v: Counter() for v in VERTICALS}
    for chat in chats:
        key = chat.chat_id
        q1 = predict([winner(data["choice"][key])], 0.)[0]
        q2 = data["span"][key]["prediction"]
        baseline = predict([winner(ab[key]["AB-mix"])], 0.)[0]
        y = vote(q1, q2, baseline)
        values[key] = y
        c = counts[chat.vertical]
        c["n"] += 1
        c["price"] += y != NONE
        c["unanimous"] += q1 == q2 == baseline
        c["span_invalid"] += data["span"][key]["invalid"]
    output = directory / "answer.csv"
    write_predictions(chats, values, output)
    validate_ids(chats, read_answer(output))
    stats = dict(input=source_sha, output=sha(output), rows=len(values),
                 verticals={k: dict(v) for k, v in counts.items()},
                 recipe="Q1, Q2, AB-mix majority vote, tie Q1, threshold 0")
    previous = Path("answer.csv")
    if previous.resolve() != output.resolve() and previous.exists():
        old = read_answer(previous)
        validate_ids(chats, old)
        stats["changed_vs_stage4"] = sum(values[k] != old[k] for k in values)
        stats["previous_sha"] = sha(previous)
    write_json(directory / "answer-stats.json", stats)
    print(stats, flush=True)
    print("Submission", output.resolve(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encoders", "choice", "span", "assemble"))
    parser.add_argument("--input", type=Path, default=Path("test.csv"))
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--budget", type=int, default=2048)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    chats = read_chats(args.input, labeled=False)
    if len({c.chat_id for c in chats}) != len(chats):
        raise ValueError("Duplicate input identifier")
    source_sha = sha(args.input)
    torch.set_num_threads(4)
    if args.stage == "encoders":
        encoder_stage(chats, args.out, source_sha)
    elif args.stage == "assemble":
        assemble(chats, args.out, source_sha)
    else:
        llm_stage(chats, args.out, source_sha, args.stage, args.budget)
