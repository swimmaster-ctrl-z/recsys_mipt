import re
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from catboost import CatBoostClassifier
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings('ignore', category=RuntimeWarning)

REL_FEATURE_NAMES = [
    'title_tfidf_cos',
    'char_tfidf_cos',
    'lsa_cos',
    'title_jaccard',
    'co_like_cos',
    'log_co_likes',
    'sym_ppr',
    'min_ppr',
    'max_ppr',
    'min_text_len',
    'max_text_len',
]


def _top_k_indices(scores, k):
    if k >= scores.shape[1]:
        return np.argsort(-scores, axis=1)
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    vals = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    return np.take_along_axis(idx, order, axis=1)


def encode_rubert(texts, model_name='cointegrated/rubert-tiny2', batch_size=256, max_length=128):
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=False)
    model = AutoModel.from_pretrained(model_name, token=False).to(device)
    model.eval()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors='pt'
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            mask = enc['attention_mask'].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.cpu().numpy().astype(np.float32))

    raw = np.vstack(chunks)
    # Вычитаем средний вектор, чтобы убрать анизотропию BERT-эмбеддингов перед косинусом
    centered = raw - raw.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return (centered / np.maximum(norms, 1e-9)).astype(np.float32)


def build_history_graph(users, n_items, degree=40, min_co_likes=2):
    l_rows, l_cols, v_rows, v_cols = [], [], [], []
    for u_idx, user in enumerate(users):
        for item, val in user.history.items():
            v_rows.append(u_idx)
            v_cols.append(item)
            if val == 1:
                l_rows.append(u_idx)
                l_cols.append(item)

    likes_mat = sparse.csr_matrix(
        (np.ones(len(l_rows), np.float32), (l_rows, l_cols)), shape=(len(users), n_items)
    )
    views_mat = sparse.csr_matrix(
        (np.ones(len(v_rows), np.float32), (v_rows, v_cols)), shape=(len(users), n_items)
    )
    views = np.asarray(views_mat.sum(axis=0)).ravel().astype(np.float32)
    likes = np.asarray(likes_mat.sum(axis=0)).ravel().astype(np.float32)

    co_likes = (likes_mat.T @ likes_mat).tocsr()
    co_likes.setdiag(0)
    co_likes.eliminate_zeros()

    coo = co_likes.tocoo()
    keep = coo.data >= min_co_likes
    r, c, d = coo.row[keep], coo.col[keep], coo.data[keep]
    weights = (d / np.sqrt(likes[r] * likes[c])) * (d / (d + 5.0))
    sim_mat = sparse.csr_matrix((weights.astype(np.float32), (r, c)), shape=(n_items, n_items))

    tr_rows, tr_cols, tr_vals = [], [], []
    for i in range(n_items):
        s, e = sim_mat.indptr[i], sim_mat.indptr[i + 1]
        if s == e:
            tr_rows.append(i)
            tr_cols.append(i)
            tr_vals.append(1.0)
            continue
        cols_i = sim_mat.indices[s:e]
        vals_i = sim_mat.data[s:e]
        if len(vals_i) > degree:
            top = np.argpartition(-vals_i, degree)[:degree]
            cols_i = cols_i[top]
            vals_i = vals_i[top]
        tr_rows.extend([i] * len(cols_i))
        tr_cols.extend(cols_i)
        tr_vals.extend(vals_i)

    transition = normalize(
        sparse.csr_matrix((np.array(tr_vals, np.float32), (tr_rows, tr_cols)), shape=(n_items, n_items)),
        norm='l1',
        axis=1,
    )
    return likes_mat, views_mat, co_likes, sim_mat, transition, views, likes


@dataclass
class CandidateLists:
    items: np.ndarray
    valid: np.ndarray
    rrf: np.ndarray
    sem_cos: np.ndarray
    lex_cos: np.ndarray
    rel_features: np.ndarray
    attr_extra: np.ndarray
    teacher: np.ndarray
    views: np.ndarray
    likes: np.ndarray
    ctr: np.ndarray
    embeddings: np.ndarray
    sim_mat: sparse.csr_matrix


def build_i2i_lists(
    users,
    meta,
    seed=42,
    k_graph=50,
    k_dense=35,
    k_lex=25,
    degree=40,
    alpha=0.7,
    steps=3,
    sem_thresh=0.35,
    lex_thresh=0.04,
    sem_strong=0.50,
):
    n_items = len(meta)
    likes_mat, views_mat, co_likes, sim_mat, transition, views, likes = build_history_graph(
        users, n_items, degree=degree
    )
    global_ctr = float(likes.sum() / max(1.0, views.sum()))
    ctr = ((likes + 15.0 * global_ctr) / (views + 15.0)).astype(np.float32)

    titles = meta['title'].tolist()
    leads = meta['lead'].tolist()
    full_texts = meta['text'].tolist()

    embeddings = encode_rubert(full_texts)

    word_vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=60000, dtype=np.float32)
    x_word = word_vec.fit_transform(full_texts)

    title_vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32)
    x_title = title_vec.fit_transform(titles)

    char_vec = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True, dtype=np.float32
    )
    x_char = char_vec.fit_transform([f'{t} {l[:200]}' for t, l in zip(titles, leads)])

    svd = TruncatedSVD(n_components=100, random_state=seed)
    x_lsa = normalize(svd.fit_transform(x_word).astype(np.float32))

    title_tokens = [set(re.findall(r'\w{3,}', t.lower())) for t in titles]
    text_lens = np.log1p(np.array([len(x) for x in full_texts], dtype=np.float32))

    max_width = k_graph + k_dense + k_lex
    items = np.zeros((n_items, max_width), np.int32)
    valid = np.zeros((n_items, max_width), bool)
    rrf_scores = np.zeros((n_items, max_width), np.float32)
    sem_cos = np.zeros((n_items, max_width), np.float32)
    lex_cos = np.zeros((n_items, max_width), np.float32)
    rel_features = np.zeros((n_items, max_width, len(REL_FEATURE_NAMES)), np.float32)
    attr_extra = np.zeros((n_items, max_width, 10), np.float32)
    ppr_fwd_arr = np.zeros((n_items, max_width), np.float32)

    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    emb_t = torch.from_numpy(embeddings).to(device)
    likes_T = likes_mat.T.tocsr()
    trans_T = transition.T.tocsr()

    ppr_rows, ppr_cols, ppr_vals = [], [], []
    chunk_size = 256

    for start in range(0, n_items, chunk_size):
        end = min(start + chunk_size, n_items)
        bs = end - start
        seeds = np.arange(start, end)

        eye = np.zeros((bs, n_items), np.float32)
        eye[np.arange(bs), seeds] = 1.0
        prob = eye
        for _ in range(steps):
            prob = (1.0 - alpha) * eye + alpha * (trans_T @ prob.T).T

        prob_top = prob.copy()
        prob_top[np.arange(bs), seeds] = -np.inf
        g_top = _top_k_indices(prob_top, k_graph)

        dense_sim = (emb_t[start:end] @ emb_t.T).cpu().numpy()
        dense_top = dense_sim.copy()
        dense_top[np.arange(bs), seeds] = -np.inf
        d_top = _top_k_indices(dense_top, k_dense)

        lex_sim = (x_word[start:end] @ x_word.T).toarray()
        lex_top = lex_sim.copy()
        lex_top[np.arange(bs), seeds] = -np.inf
        l_top = _top_k_indices(lex_top, k_lex)

        title_sim = (x_title[start:end] @ x_title.T).toarray()
        char_sim = (x_char[start:end] @ x_char.T).toarray()
        lsa_sim = x_lsa[start:end] @ x_lsa.T
        co_l_chunk = co_likes[start:end].toarray()
        co_cos_chunk = sim_mat[start:end].toarray()
        # Сколько пользователей, лайкнувших опору, вообще видели кандидата в history
        co_v_chunk = (likes_T[start:end] @ views_mat).toarray()

        for j, anchor in enumerate(seeds):
            g = g_top[j][prob[j, g_top[j]] > 0]
            d = d_top[j][dense_sim[j, d_top[j]] > 0]
            lx = l_top[j][lex_sim[j, l_top[j]] > 0]
            cands = np.unique(np.concatenate([g, d, lx]))
            if not len(cands):
                continue

            rrf = np.zeros(n_items, np.float32)
            for nb, w in ((g, 1.0), (d, 0.8), (lx, 0.6)):
                if len(nb):
                    rrf[nb] += w / (20.0 + np.arange(1, len(nb) + 1, dtype=np.float32))
            cands = cands[np.argsort(-rrf[cands], kind='stable')]

            m = len(cands)
            sl = slice(0, m)
            items[anchor, sl] = cands
            valid[anchor, sl] = True
            rrf_scores[anchor, sl] = rrf[cands]

            ppr_v = prob[j, cands]
            ppr_fwd_arr[anchor, sl] = ppr_v
            ppr_rows.append(np.full(m, anchor, np.int32))
            ppr_cols.append(cands.astype(np.int32))
            ppr_vals.append(ppr_v)

            sem_cos[anchor, sl] = dense_sim[j, cands]
            lex_cos[anchor, sl] = lex_sim[j, cands]

            tok_a = title_tokens[anchor]
            jacc = np.array(
                [len(tok_a & title_tokens[c]) / max(1, len(tok_a | title_tokens[c])) for c in cands],
                dtype=np.float32,
            )
            cl = co_l_chunk[j, cands]
            cv = co_v_chunk[j, cands]
            cond_ctr = (cl + 8.0 * ctr[cands]) / (cv + 8.0)
            cond_lift = np.log((cond_ctr + 1e-4) / (ctr[cands] + 1e-4))

            len_a, len_c = text_lens[anchor], text_lens[cands]
            rel_features[anchor, sl, 0] = title_sim[j, cands]
            rel_features[anchor, sl, 1] = char_sim[j, cands]
            rel_features[anchor, sl, 2] = lsa_sim[j, cands]
            rel_features[anchor, sl, 3] = jacc
            rel_features[anchor, sl, 4] = co_cos_chunk[j, cands]
            rel_features[anchor, sl, 5] = np.log1p(cl)
            rel_features[anchor, sl, 9] = np.minimum(len_a, len_c)
            rel_features[anchor, sl, 10] = np.maximum(len_a, len_c)

            attr_extra[anchor, sl, 0] = cond_ctr
            attr_extra[anchor, sl, 1] = cond_lift
            attr_extra[anchor, sl, 2] = np.log1p(cv)
            attr_extra[anchor, sl, 3] = np.log1p(1000.0 * ppr_v)
            attr_extra[anchor, sl, 5] = ctr[cands]
            attr_extra[anchor, sl, 6] = np.log1p(likes[cands])
            attr_extra[anchor, sl, 7] = np.log1p(views[cands])
            attr_extra[anchor, sl, 8] = ctr[anchor]
            attr_extra[anchor, sl, 9] = ctr[cands] - ctr[anchor]

    # Дозаполняем обратный PPR для симметричных признаков релевантности и направленных признаков аттрактивности
    ppr_sp = sparse.csr_matrix(
        (np.concatenate(ppr_vals), (np.concatenate(ppr_rows), np.concatenate(ppr_cols))),
        shape=(n_items, n_items),
    )
    a_idx, pos_idx = np.nonzero(valid)
    c_idx = items[a_idx, pos_idx]
    ppr_fwd = ppr_fwd_arr[a_idx, pos_idx]
    ppr_bwd = np.asarray(ppr_sp[c_idx, a_idx]).ravel().astype(np.float32)

    rel_features[a_idx, pos_idx, 6] = np.log1p(500.0 * (ppr_fwd + ppr_bwd))
    rel_features[a_idx, pos_idx, 7] = np.log1p(1000.0 * np.minimum(ppr_fwd, ppr_bwd))
    rel_features[a_idx, pos_idx, 8] = np.log1p(1000.0 * np.maximum(ppr_fwd, ppr_bwd))
    attr_extra[a_idx, pos_idx, 4] = np.log1p(1000.0 * ppr_bwd)

    teacher = valid & (((sem_cos >= sem_thresh) & (lex_cos >= lex_thresh)) | (sem_cos >= sem_strong))

    return CandidateLists(
        items=items,
        valid=valid,
        rrf=rrf_scores,
        sem_cos=sem_cos,
        lex_cos=lex_cos,
        rel_features=rel_features,
        attr_extra=attr_extra,
        teacher=teacher,
        views=views,
        likes=likes,
        ctr=ctr,
        embeddings=embeddings,
        sim_mat=sim_mat,
    )


def fit_relevance_oof(lists, seed=42, n_folds=4):
    """Обучаем 4-фолдовую OOF-модель релевантности по вершинам графа (без утечки обратных пар)."""
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, n_folds, size=len(lists.items))
    rel_score = np.full(lists.items.shape, -np.inf, np.float32)

    # Для строгого аудита берём пары, где обе статьи попали в нулевой фолд
    audit_mask = lists.valid & (folds[:, None] == 0) & (folds[lists.items] == 0)
    train_pairs_fold0 = 0

    for f_id in range(n_folds):
        tr_mask = lists.valid & (folds[:, None] != f_id) & (folds[lists.items] != f_id)
        if f_id == 0:
            train_pairs_fold0 = int(tr_mask.sum())
        clf = CatBoostClassifier(
            iterations=250,
            learning_rate=0.08,
            depth=5,
            l2_leaf_reg=3.0,
            random_seed=seed + f_id,
            thread_count=-1,
            verbose=False,
        )
        clf.fit(lists.rel_features[tr_mask], lists.teacher[tr_mask].astype(np.int8))
        pred_mask = lists.valid & (folds[:, None] == f_id)
        rel_score[pred_mask] = clf.predict_proba(lists.rel_features[pred_mask])[:, 1].astype(np.float32)

    stats = {
        'Обучающих пар (фолд 0)': train_pairs_fold0,
        'Контрольных пар (аудит)': int(audit_mask.sum()),
        'Доля позитивов в разметке': float(lists.teacher[lists.valid].mean()),
        'Average Precision (аудит)': float(average_precision_score(lists.teacher[audit_mask], rel_score[audit_mask])),
        'ROC-AUC (аудит)': float(roc_auc_score(lists.teacher[audit_mask], rel_score[audit_mask])),
    }
    return rel_score, audit_mask, stats
