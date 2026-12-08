"""Fit pair attractiveness and personal boosting on separate interaction splits."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import user_seed


def anchors_for(user, known, limit, seed):
    positive = np.array(sorted(k for k, v in known.items() if v == 1), dtype=int)
    if len(positive) <= limit:
        return positive
    rng = np.random.default_rng(user_seed(user.uid, seed))
    return np.sort(rng.choice(positive, size=limit, replace=False))


def labels_for(part, size):
    labels = np.full(size, -1, np.int8)
    labels[list(part)] = list(part.values())
    return labels


def classifier(seed):
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=.07, max_leaf_nodes=15,
                  min_samples_leaf=40, l2_regularization=4, early_stopping=False, random_state=seed)


def fit_attraction(users, lists, rel, kept, anchor_limit, seed):
    pair_features = np.concatenate([lists.features, rel[:, :, None]], axis=2)
    chunks, targets = [], []
    for user in users:
        seeds = anchors_for(user, user.history, anchor_limit, seed)
        labels = labels_for(user.attraction, len(lists.items))[lists.items[seeds]]
        observed = kept[seeds] & (labels >= 0)
        if observed.any():
            chunks.append(pair_features[seeds][observed])
            targets.append(labels[observed])
    x, y = np.concatenate(chunks), np.concatenate(targets)
    model = classifier(seed).fit(x, y)
    score = np.full(rel.shape, -np.inf, np.float32)
    score[kept] = model.predict_proba(pair_features[kept])[:, 1]
    return score, np.bincount(y, minlength=2)


@dataclass
class Pool:
    ids: np.ndarray
    x: np.ndarray


def user_pool(lists, rel, attr, mask, known, seeds, limit):
    """Deduplicate by ID, cap with raw RRF, then aggregate the surviving pair evidence."""
    ids = lists.items[seeds]
    seen = np.zeros(len(lists.items), bool)
    seen[list(known)] = True
    use = mask[seeds] & ~seen[ids]
    candidates, inverse = np.unique(ids[use], return_inverse=True)
    matches = np.bincount(inverse, minlength=len(candidates))
    raw = lists.raw[seeds][use]
    relevance = rel[seeds][use]
    attractiveness = attr[seeds][use]

    def maximum(values):
        best = np.full(len(candidates), -np.inf)
        np.maximum.at(best, inverse, values)
        return best

    best_raw = maximum(raw)
    best_rel = maximum(relevance)
    best_attr = maximum(attractiveness)
    order = np.lexsort((candidates, -best_raw))[:limit]
    candidates = candidates[order]
    counts = matches[order]
    popularity = lists.likes[candidates]
    ctr = (popularity + 2) / (lists.views[candidates] + 10)
    x = np.column_stack([best_rel[order], best_attr[order], best_raw[order],
        np.bincount(inverse, weights=relevance, minlength=len(matches))[order] / counts,
        np.bincount(inverse, weights=attractiveness, minlength=len(matches))[order] / counts,
        counts, np.log1p(popularity), ctr, np.full(len(counts), len(known)),
        np.full(len(counts), (sum(known.values()) + 1) / (len(known) + 2))])
    return Pool(candidates, x)


def fit_personal(users, lists, rel, attr, kept, anchor_limit, limit, seed):
    chunks, targets = [], []
    for user in users:
        known = user.known('ranking')
        seeds = anchors_for(user, known, anchor_limit, seed)
        pool = user_pool(lists, rel, attr, kept, known, seeds, limit)
        labels = labels_for(user.ranking, len(lists.items))[pool.ids]
        observed = labels >= 0
        if observed.any():
            chunks.append(pool.x[observed])
            targets.append(labels[observed])
    x, y = np.concatenate(chunks), np.concatenate(targets)
    return classifier(seed).fit(x, y), np.bincount(y, minlength=2)
