"""Tune the abstention decision on inner folds, preserving chat-level F1."""
from itertools import combinations

import numpy as np

from .data import NONE, VERTICALS
from .models import FOLDS, blend, fit_predict, top

GRID = np.arange(10, 71, 5) / 100


def tune(chats, best, choice, mask):
    """Use only the specified training chats, including price-free and candidate-free chats."""
    ids = np.flatnonzero(mask)
    vertical = np.array([chats[i].vertical for i in ids])
    truth = np.array([chats[i].target for i in ids])
    positive = truth != NONE
    exact = (choice[ids] == truth) & positive
    accepts = best[ids, None] >= GRID
    curves = []
    for v in VERTICALS:
        group = vertical == v
        count = positive[group].sum()
        if not count:
            raise ValueError(f"No training positives in {v}")
        curves.append(2 * accepts[group & exact].sum(axis=0) / (count + accepts[group].sum(axis=0)))
    curves = np.array(curves)
    common = GRID[curves.mean(axis=0).argmax()]
    separate = GRID[curves.argmax(axis=1)]
    return {"common": np.full(4, common), "separate": separate, "shrink": (common + separate) / 2}


def decide(chats, best, choice, thresholds):
    cuts = dict(zip(VERTICALS, thresholds, strict=True))
    return np.where(best >= [cuts[c.vertical] for c in chats], choice, NONE)


def nested(data, folds, scores):
    """Each pair of omitted folds supplies two inner validation sets with one fit."""
    inside = np.full((FOLDS, len(data.owner)), -1.)
    for a, b in combinations(range(FOLDS), 2):
        test = (folds == a) | (folds == b)
        train = (folds >= 0) & ~test
        rows, raw = fit_predict(data, train, test, models=("tree", "dialogue"))
        p = blend(raw)
        for outer in (a, b):
            inner = folds[data.owner[rows]] != outer
            inside[outer, rows[inner]] = p[inner]
    best, choice = top(data, scores)
    predictions = {name: np.full(len(folds), NONE, dtype=object)
                   for name in ("common", "separate", "shrink")}
    cutoffs = []
    for i, p in enumerate(inside):
        train = (folds >= 0) & (folds != i)
        assert np.array_equal(p >= 0, train[data.owner])
        limits = tune(data.chats, *top(data, p), train)
        cutoffs.append(limits)
        for name, thresholds in limits.items():
            output = decide(data.chats, best, choice, thresholds)
            predictions[name][folds == i] = output[folds == i]
    return predictions, cutoffs
