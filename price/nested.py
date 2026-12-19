"""Leakage-safe train-only splits and prediction cache for the stage 5 pilot."""
import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .strong import load_data, version, fit, write_scores
from .dialogs import DialogTokenizer
from .data import NONE, VERTICALS
from .models import FOLDS, SEED

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

ROOT = Path("artifacts/stage5")
INNER = 3
JOBS = ("full", "inner1", "inner2", "inner3")


def subgroup(chats, ids, n, seed):
    groups = {}
    g = [groups.setdefault(chats[i].messages, len(groups)) for i in ids]
    y = [VERTICALS.index(chats[i].vertical)*2 + int(chats[i].target != NONE) for i in ids]
    split = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return [tuple(ids[i] for i in hold) for _, hold in split.split(ids, y, groups=g)]


@dataclass
class Split:
    outer: int
    dev: tuple
    cal: tuple
    test: tuple  # held-out training fold, never test.csv
    inner: list

    def job(self, key):
        if key == "full":
            return self.dev, self.cal + self.test
        hold = self.inner[JOBS.index(key)-1]
        excluded = set(hold)
        return tuple(i for i in self.dev if i not in excluded), hold

    def audit(self, chats):
        parts = [self.test, self.cal, *self.inner]
        indices = [i for part in parts for i in part]
        if sorted(indices) != list(range(len(chats))) or any(not p for p in parts):
            raise ValueError("Invalid partition")
        if sorted(self.dev) != sorted(i for part in self.inner for i in part):
            raise ValueError("Unexpected rows in development set")
        if len(set(c.chat_id for c in chats)) != len(chats):
            raise ValueError("Duplicate chat ID")
        owners = {}
        for j, part in enumerate(parts):
            for i in part:
                if owners.setdefault(chats[i].messages, j) != j:
                    raise ValueError("Dialogue shared between partitions")

    @property
    def folder(self):
        return ROOT / f"outer{self.outer}"

    def signature(self, job):
        return hashlib.sha256(json.dumps(self.job(job)).encode()).hexdigest()


def partition(chats, folds, outer):
    if outer not in range(1, FOLDS + 1):
        raise ValueError(outer)
    available = [i for i, f in enumerate(folds) if f != outer-1]
    test = tuple(i for i, f in enumerate(folds) if f == outer-1)
    cal = subgroup(chats, available, 8, SEED+outer)[0]
    excluded = set(cal)
    dev = tuple(i for i in available if i not in excluded)
    inner = subgroup(chats, dev, INNER, SEED+100+outer)
    plan = Split(outer, dev, cal, test, inner)
    plan.audit(chats)
    return plan


def prepare(outer):
    directory = Path(".")
    chats, _, folds = load_data(directory)
    plan = partition(chats, folds, outer)
    manifest = dict(version=version(directory), outer=outer, ids=[c.chat_id for c in chats],
                    evaluation=plan.test, calibration=plan.cal, inner=plan.inner)
    plan.folder.mkdir(parents=True, exist_ok=True)
    file = plan.folder / "split.json"
    payload = json.dumps(manifest, separators=(",", ":"))
    if file.exists() and file.read_text("utf-8") != payload:
        raise ValueError("Stale partition cache. Use a fresh directory.")
    if not file.exists():
        file.write_text(payload, encoding="utf-8")
    print("outer", outer, "fit", len(plan.dev), "cal", len(plan.cal), "eval", len(plan.test),
          "inner", [len(p) for p in plan.inner], flush=True)
    return chats, plan


def metadata(plan, name, job):
    return dict(name=name, outer=plan.outer, job=job, split=plan.signature(job),
                version=version(Path(".")), seed=SEED+plan.outer-1 + 10*JOBS.index(job),
                epochs=3, length=384, protocol=1)


def cache(plan, name, job="full"):
    return plan.folder / f"{name}-{job}.json"


def read_scores(chats, plan, name, job="full"):
    doc = json.loads(cache(plan, name, job).read_text(encoding="utf-8"))
    cfg = metadata(plan, name, job)
    if any(doc["config"].get(k) != v for k, v in cfg.items()):
        raise ValueError("Wrong producer or split")
    _, hold = plan.job(job)
    if set(doc["scores"]) != {chats[i].chat_id for i in hold}:
        raise ValueError("Scores do not match requested holdout")
    return doc["scores"]


def all_scores(chats, plan, name):
    """One and only one out-of-training prediction per chat."""
    merged = {}
    for job in JOBS:
        values = read_scores(chats, plan, name, job)
        if merged.keys() & values.keys():
            raise ValueError("Duplicated held-out row")
        merged.update(values)
    if len(merged) != len(chats):
        raise ValueError("Incomplete OOF matrix")
    return merged


def run_base(chats, plan, name, jobs):
    todo = []
    for job in jobs:
        if cache(plan, name, job).exists():
            read_scores(chats, plan, name, job)
        else:
            todo.append(job)
    if not todo:
        return
    encoder = "modern" if name == "intent" else name
    tok = DialogTokenizer(encoder)
    blind = [replace(c, target=None) for c in chats]
    examples = [tok.example(i, c) for i, c in enumerate(blind)]
    for job in todo:
        train, hold = plan.job(job)
        cfg = metadata(plan, name, job)
        x = [examples[i] for i in train]
        y = [examples[i] for i in hold]
        print(name, job, len(x), len(y), flush=True)
        if name == "intent":
            from .specialist import train_specialist
            history, scores = train_specialist(chats, x, y, tok.pad, cfg)
        else:
            args = SimpleNamespace(encoder=encoder, seed=cfg["seed"], epochs=cfg["epochs"],
                                   task="joint", length=cfg["length"], data=Path("."),
                                   smoke=False, save=False)
            history, scores = fit(args, plan.folder, 0, chats, x, None, blind, y, tok.pad)
        write_scores(cache(plan, name, job), dict(cfg, history=history), scores)
        read_scores(chats, plan, name, job)
        print("saved", name, job, flush=True)


def setup():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--models", nargs="+", choices=("intent", "modern", "large"), default=[])
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
    args = parser.parse_args()
    chats, plan = prepare(args.outer)
    if args.models:
        setup()
    for model in args.models:
        run_base(chats, plan, model, args.jobs)
