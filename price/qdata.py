"""Build local Q1 prompts from fold-safe scores. No model or target goes into the prompt."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from transformers import AutoTokenizer

from .compare import combine
from .fetch_qwen import ROOT, REV
from .nested import JOBS, cache, prepare, read_scores
from .qprompt import Formatter, Prompt
from .specialist import shortlist
from .strong import version

OUT = Path("artifacts/stage6")
ENCODERS = ("modern", "large")


def tokenizer():
    return AutoTokenizer.from_pretrained(ROOT, local_files_only=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(plan, training, length, seed):
    jobs = JOBS[1:] if training else ["full"]
    return dict(revision=REV, dataset=version(Path(".")), outer=plan.outer,
                jobs={job: plan.signature(job) for job in jobs}, length=length, seed=seed,
                inputs={f"{name}-{job}": digest(cache(plan, name, job))
                        for name in ENCODERS for job in jobs},
                code={p: digest(Path(__file__).with_name(p)) for p in
                      ("qprompt.py", "qdata.py", "specialist.py", "compare.py")})


def read_ab(chats, plan, training):
    jobs = JOBS[1:] if training else ["full"]
    scores = {}
    for job in jobs:
        block = combine(*(read_scores(chats, plan, name, job) for name in ENCODERS))
        if scores.keys() & block.keys():
            raise ValueError("Repeated OOF prediction")
        scores.update(block)
    return scores


def prompts(chats, plan, fmt, training, seed, reverse=False):
    if training and reverse:
        raise ValueError("Reversal only applies to inference")
    indices = plan.dev if training else plan.cal + plan.test
    cfg = signature(plan, training, fmt.length, seed)
    cfg["reverse"] = reverse
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    directory = OUT / f"outer{plan.outer}" / "inputs"
    directory.mkdir(exist_ok=True, parents=True)
    file = directory / f"{key}.jsonl"
    if not file.exists():
        scores = read_ab(chats, plan, training)
        rng = random.Random(seed)
        with file.with_suffix(".tmp").open("w", encoding="utf-8") as f:
            for i in indices:
                c = replace(chats[i], target=None)
                options = shortlist(scores[c.chat_id])
                if training:
                    rng.shuffle(options)
                elif reverse:
                    options.reverse()
                ex = fmt.build(i, c, options)
                f.write(json.dumps(vars(ex), ensure_ascii=False) + "\n")
        file.with_suffix(".tmp").replace(file)
    with file.open(encoding="utf-8") as f:
        rows = [Prompt(**{**p, "options": tuple(p["options"])}) for p in map(json.loads, f)]
    if [p.index for p in rows] != list(indices):
        raise ValueError("Unexpected prompt cache order")
    return rows, key


def describe(rows):
    lens = [len(row.ids) for row in rows]
    return dict(n=len(rows), tokens=sum(lens), p50_p95_p99_max=np.percentile(lens, [50, 95, 99, 100]).tolist(),
                clipped=sum(row.clipped for row in rows), lost_options=sum(row.invisible for row in rows),
                empty=sum(not row.options for row in rows))


def training_rows(chats, rows):
    return [(row, label) for row in rows if (label := row.label(chats[row.index].target)) is not None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--length", type=int, default=1024)
    args = parser.parse_args()
    chats, plan = prepare(args.outer)
    fmt = Formatter(tokenizer(), args.length)
    print("Label token ids", fmt.labels)
    for training, reverse in ((True, False), (False, False), (False, True)):
        rows, key = prompts(chats, plan, fmt, training, 42, reverse)
        print("D" if training else "C+E", "reverse" if reverse else "", key[:12], describe(rows))
        if training:
            print("Trainable", len(training_rows(chats, rows)))
