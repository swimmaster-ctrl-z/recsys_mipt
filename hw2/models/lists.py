"""Item graph, content retrieval and weakly supervised pair relevance."""
from dataclasses import dataclass
import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize


def top_indices(scores, count):
    # Stable ties follow the catalog index, which is itself deterministic.
    return np.argsort(-scores, axis=1, kind='stable')[:, :count]


def graph(users, size, degree=35):
    row, col = [], []
    views = np.zeros(size)
    for u, user in enumerate(users):
        views[list(user.history)] += 1
        liked = [item for item, value in user.history.items() if value == 1]
        row.extend([u] * len(liked))
        col.extend(liked)
    likes = sparse.csr_matrix((np.ones(len(row), np.float32), (row, col)),
                              shape=(len(users), size))
    gram = (likes.T @ likes).tocsr()
    counts = gram.diagonal().copy()
    gram.setdiag(0)
    gram.eliminate_zeros()
    weights = gram.tocoo()
    cosine = weights.data / np.sqrt(counts[weights.row] * counts[weights.col])
    weights.data = cosine * weights.data / (weights.data + 5.)
    similarity = weights.tocsr()
    tops, vals = [], []
    for i in range(size):
        row = similarity.getrow(i)
        order = np.lexsort((row.indices, -row.data))[:degree]
        if len(order):
            tops.extend((i, j) for j in row.indices[order])
            vals.extend(row.data[order])
        else:
            tops.append((i, i))
            vals.append(1.)
    r, c = zip(*tops)
    adjacency = sparse.csr_matrix((np.float32(vals), (r, c)), shape=(size, size))
    return normalize(adjacency, norm='l1'), similarity, views, counts


@dataclass
class Lists:
    items: np.ndarray
    raw: np.ndarray
    features: np.ndarray
    teacher: np.ndarray
    valid: np.ndarray
    views: np.ndarray
    likes: np.ndarray


def build_lists(users, meta, seed, per_source=55, degree=35, alpha=.7, steps=4):
    size = len(meta)
    transition, cosine, views, likes = graph(users, size, degree)
    vectorizer = TfidfVectorizer(sublinear_tf=True, max_features=40000, dtype=np.float32)
    words = vectorizer.fit_transform(meta['text'])
    chars = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=2,
                            max_features=50000, sublinear_tf=True, dtype=np.float32)
    char = chars.fit_transform(meta['text'])
    svd = TruncatedSVD(n_components=min(80, size-1, words.shape[1]-1), random_state=seed)
    # Accelerate on macOS may set floating-point flags for finite BLAS results.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        embedding = normalize(svd.fit_transform(words))
    if not np.isfinite(embedding).all():
        raise ValueError("Нечисловые значения в эмбеддингах")
    width = min(per_source, size-1)
    shape = (size, width * 2)
    items = np.zeros(shape, np.int32)
    raw = np.full(shape, -np.inf, np.float32)
    valid = np.zeros(shape, bool)
    teacher = np.zeros(shape, bool)
    features = np.zeros((*shape, 7), np.float32)
    ctr = (likes + 2) / (views + 10)
    title_tokens = [set(re.findall(r'\w{3,}', title.lower())) for title in meta['title']]
    for start in range(0, size, 64):
        seeds = np.arange(start, min(start + 64, size))
        eye = np.zeros((len(seeds), size), np.float32)
        eye[np.arange(len(seeds)), seeds] = 1.
        prob = eye
        for _ in range(steps):
            prob = (1-alpha) * eye + alpha * (transition.T @ prob.T).T
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            dense = embedding[seeds] @ embedding.T
        if not np.isfinite(dense).all():
            raise ValueError("Нечисловое текстовое сходство")
        for scores in (prob, dense):
            scores[np.arange(len(seeds)), seeds] = -np.inf
        graph_top, text_top = top_indices(prob, width), top_indices(dense, width)
        direct = cosine[seeds].toarray()
        for j, anchor in enumerate(seeds):
            g = graph_top[j][prob[j, graph_top[j]] > 0]
            t = text_top[j][dense[j, text_top[j]] > 0]
            candidates = np.union1d(g, t)
            if not len(candidates):
                continue
            # Reciprocal rank fusion gives the two retrieval sources equal weight.
            fusion = np.zeros(size)
            for neighbors in (g, t):
                fusion[neighbors] += 1 / (20 + np.arange(1, len(neighbors) + 1))
            candidates = candidates[np.lexsort((candidates, -fusion[candidates]))]
            sl = slice(0, len(candidates))
            items[anchor, sl] = candidates
            raw[anchor, sl] = fusion[candidates]
            valid[anchor, sl] = True
            tokens = title_tokens[anchor]
            overlap = [len(tokens & title_tokens[i]) / max(1, len(tokens | title_tokens[i]))
                       for i in candidates]
            features[anchor, sl] = np.column_stack([
                np.log1p(1000 * prob[j, candidates]), direct[j, candidates],
                dense[j, candidates], overlap, np.log1p(views[candidates]),
                ctr[candidates], np.full(len(candidates), ctr[anchor])])
            lexical = (words[candidates] @ words[anchor].T).toarray().ravel()
            spelling = (char[candidates] @ char[anchor].T).toarray().ravel()
            teacher[anchor, sl] = (lexical >= .15) & (spelling >= .20)
    return Lists(items, raw, features, teacher, valid, views, likes)


def fit_relevance(lists, seed, threshold=.45):
    # Assign unordered pairs to the fold of their two endpoints. The audit uses
    # only held-out endpoints; even a reversed audit edge cannot be in train.
    rng = np.random.default_rng(seed)
    held = rng.random(len(lists.items)) < .25
    train = lists.valid & ~held[:, None] & ~held[lists.items]
    audit = lists.valid & held[:, None] & held[lists.items]
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15,
                learning_rate=.09, l2_regularization=2, early_stopping=False, random_state=seed)
    model.fit(lists.features[train], lists.teacher[train])
    score = np.full(lists.raw.shape, -np.inf, np.float32)
    score[lists.valid] = model.predict_proba(lists.features[lists.valid])[:, 1]
    kept = lists.valid & (score >= threshold)
    metrics = {'Обучающих пар': int(train.sum()), 'Контрольных пар': int(audit.sum()),
               'Average precision': average_precision_score(lists.teacher[audit], score[audit])}
    return score, kept, audit, metrics
