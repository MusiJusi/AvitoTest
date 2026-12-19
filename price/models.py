"""Group-aware evaluation of candidate models. No fitting on validation data."""
from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS
from .eda import template
from .features import dialogue_context, extract, features

SEED = 42
FOLDS = 5


def fold_ids(chats, by_template=False):
    """Split at chat level before expanding to candidates."""
    groups = {}
    ids, labels = [], []
    for c in chats:
        key = template(c) if by_template else c.messages
        ids.append(groups.setdefault(key, len(groups)))
        labels.append(2 * VERTICALS.index(c.vertical) + (c.target != NONE))
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    result = np.full(len(chats), -1)
    for i, (_, valid) in enumerate(cv.split(ids, labels, groups=ids)):
        result[valid] = i
    assert (result >= 0).all()
    assert len(set(zip(ids, result))) == len(groups)
    return result


@dataclass
class Dataset:
    chats: list
    owner: np.ndarray
    values: np.ndarray
    dense: np.ndarray
    names: list
    text: sparse.csr_matrix
    context: sparse.csr_matrix

    def labels(self, rows):
        return np.array([self.chats[i].target for i in self.owner[rows]]) == self.values[rows]


def build(chats, expanded):
    owners, values, contexts, dense = [], [], [], []
    neighbors = []
    names = []
    for i, c in enumerate(chats):
        spans = extract(c, expanded)
        if spans:
            neighbors.extend(dialogue_context(c, spans))
        for span, (local, attrs) in zip(spans, features(c, spans), strict=True):
            owners.append(i)
            values.append(span.value)
            contexts.append(local)
            dense.append(list(attrs.values()))
            if not names:
                names = list(attrs)
    # Hashing is stateless. Fit IDF separately on each training fold.
    blocks = []
    for analyzer, size in [("char", (2, 4)), ("word", (1, 2))]:
        encoder = HashingVectorizer(analyzer=analyzer, ngram_range=size, n_features=2**17,
                                    norm=None, alternate_sign=False, dtype=np.float32)
        blocks.append(encoder.transform(contexts))
    context = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17,
                                norm=None, alternate_sign=False, dtype=np.float32).transform(neighbors)
    return Dataset(chats, np.array(owners), np.array(values, dtype=object),
                   np.array(dense, dtype=np.float32), names, sparse.hstack(blocks, format="csr"), context)


def fit_predict(data, train, valid, models=("linear", "tree")):
    """Return scores for held-out candidates. Skip positive training bags lacking the gold span."""
    rows = np.flatnonzero(train[data.owner])
    test = np.flatnonzero(valid[data.owner])
    y = data.labels(rows)
    learnable = np.zeros(len(data.chats), dtype=bool)
    learnable[data.owner[rows[y]]] = True
    for i in np.flatnonzero(train):
        learnable[i] |= data.chats[i].target == NONE
    keep = learnable[data.owner[rows]]
    rows, y = rows[keep], y[keep]
    out = {}
    if "linear" in models or "dialogue" in models:
        tfidf = TfidfTransformer(sublinear_tf=True)
        x = tfidf.fit_transform(data.text[rows])
        z = tfidf.transform(data.text[test])
        for name in ("linear", "dialogue"):
            if name not in models:
                continue
            if name == "dialogue":
                ctx = TfidfTransformer(sublinear_tf=True)
                x = sparse.hstack([x, .7 * ctx.fit_transform(data.context[rows])], format="csr")
                z = sparse.hstack([z, .7 * ctx.transform(data.context[test])], format="csr")
            model = LogisticRegression(solver="newton-cg", alpha=.2, max_iter=100, random_state=SEED)
            with threadpool_limits(limits=1, user_api="blas"):
                model.fit(x, y)
                out[name] = model.predict_proba(z)[:, 1]
    for name in set(models) - {"linear", "dialogue"}:
        cols = np.ones(len(data.names), dtype=bool)
        if name == "local":
            cols = np.array([not k.startswith(("reply_", "prev_", "after_", "seller_", "next_"))
                             for k in data.names])
        elif name != "tree":
            raise ValueError(name)
        model = LGBMClassifier(n_estimators=180, learning_rate=.055, num_leaves=19,
                               min_child_samples=25, reg_lambda=1.5, n_jobs=5, verbosity=-1,
                               random_state=SEED, deterministic=True, force_col_wise=True)
        model.fit(data.dense[rows][:, cols], y)
        out[name] = model.booster_.predict(data.dense[test][:, cols], num_threads=5)
    return test, out


def top(data, scores):
    """Argmax over mentions also computes max pooling over repeated strings."""
    best = np.full(len(data.chats), -1.)
    choice = np.full(len(data.chats), NONE, dtype=object)
    np.maximum.at(best, data.owner, scores)
    for j in np.flatnonzero(scores == best[data.owner]):
        choice[data.owner[j]] = data.values[j]
    return best, choice


def crossfit(data, folds, models):
    out = {m: np.full(len(data.owner), -1.) for m in models}
    for i in range(FOLDS):
        test, scores = fit_predict(data, (folds >= 0) & (folds != i), folds == i, models)
        for m, p in scores.items():
            out[m][test] = p
    for p in out.values():
        assert (p[folds[data.owner] >= 0] >= 0).all()
    return out


def blend(scores):
    return .3 * scores["dialogue"] + .7 * scores["tree"]
