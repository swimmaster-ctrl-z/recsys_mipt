import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool as CBPool

ATTR_FEATURE_NAMES = [
    'cond_ctr',
    'cond_lift',
    'log_co_views',
    'ppr_fwd',
    'ppr_bwd',
    'ctr_cand',
    'log_likes_cand',
    'log_views_cand',
    'ctr_anchor',
    'ctr_diff',
    'rel_score',
    'sem_cos',
    'lex_cos',
    'co_like_cos',
    'log_co_likes',
]

PERSONAL_FEATURE_NAMES = [
    'sum_attr_prob',
    'max_attr_score',
    'mean_attr_prob',
    'sum_rel',
    'max_rel',
    'sum_ppr',
    'max_ppr',
    'sum_sem',
    'max_sem',
    'max_cond_ctr',
    'mean_cond_ctr',
    'sum_co_views',
    'n_anchors',
    'frac_anchors',
    'user_pos_sem',
    'user_neg_sem',
    'user_sem_margin',
    'user_pos_cf',
    'user_neg_cf',
    'user_cf_margin',
    'ctr_cand',
    'log_likes_cand',
    'log_views_cand',
    'sum_rrf',
]


def select_anchors(known, likes, limit=40):
    pos = np.array(sorted(k for k, v in known.items() if v == 1), dtype=np.int32)
    if len(pos) <= limit:
        return pos
    # Берём наиболее специфичные (менее массовые) лайки пользователя
    order = np.argsort(likes[pos], kind='stable')[:limit]
    return np.sort(pos[order])


def labels_array(part, n_items):
    arr = np.full(n_items, -1, np.int8)
    if part:
        arr[list(part.keys())] = list(part.values())
    return arr


def build_attr_features(lists, rel_score):
    return np.concatenate(
        [
            lists.attr_extra,
            rel_score[:, :, None],
            lists.sem_cos[:, :, None],
            lists.lex_cos[:, :, None],
            lists.rel_features[:, :, 4:6],
        ],
        axis=2,
    )


def fit_attractiveness(users, lists, rel_score, kept, anchor_limit=40, seed=42):
    n_items = len(lists.items)
    pair_x = build_attr_features(lists, rel_score)

    chunks_x, chunks_y, chunks_g = [], [], []
    gid = 0
    for user in users:
        seeds = select_anchors(user.history, lists.likes, anchor_limit)
        lbl_arr = labels_array(user.attraction, n_items)
        for anc in seeds:
            ids = lists.items[anc]
            lbl = lbl_arr[ids]
            obs = kept[anc] & (lbl >= 0)
            if obs.sum() >= 2 and (lbl[obs] == 1).any() and (lbl[obs] == 0).any():
                chunks_x.append(pair_x[anc][obs])
                chunks_y.append(lbl[obs])
                chunks_g.append(np.full(int(obs.sum()), gid, dtype=np.int32))
                gid += 1

    x_tr = np.concatenate(chunks_x)
    y_tr = np.concatenate(chunks_y).astype(np.float32)
    g_tr = np.concatenate(chunks_g)

    model = CatBoostRanker(
        loss_function='QuerySoftMax',
        iterations=250,
        learning_rate=0.06,
        depth=4,
        l2_leaf_reg=10.0,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    model.fit(CBPool(x_tr, label=y_tr, group_id=g_tr))

    attr_score = np.full(lists.items.shape, -np.inf, np.float32)
    attr_score[kept] = model.predict(pair_x[kept]).astype(np.float32)

    attr_prob = np.zeros(lists.items.shape, np.float32)
    attr_prob[kept] = 1.0 / (1.0 + np.exp(-np.clip(attr_score[kept], -10.0, 10.0)))

    stats = {
        'Групп (пользователь - опора)': gid,
        'Оценка 0': int((y_tr == 0).sum()),
        'Оценка 1': int((y_tr == 1).sum()),
    }
    return attr_score, attr_prob, model, stats


def build_user_pool(lists, rel_score, attr_score, attr_prob, mask, known, seeds, limit=200):
    """Собирает до limit уникальных непросмотренных кандидатов по опорам (по sum RRF) и считает признаки."""
    n_items = len(lists.items)
    ids = lists.items[seeds]
    seen = np.zeros(n_items, bool)
    if known:
        seen[list(known.keys())] = True

    use = mask[seeds] & ~seen[ids]
    cands, inv = np.unique(ids[use], return_inverse=True)
    if not len(cands):
        return cands, np.zeros((0, len(PERSONAL_FEATURE_NAMES)), np.float32)

    n_c = len(cands)
    a_p = attr_prob[seeds][use]
    a_s = attr_score[seeds][use]
    r_s = rel_score[seeds][use]
    p_s = lists.attr_extra[seeds, :, 3][use]
    s_s = lists.sem_cos[seeds][use]
    cc_s = lists.attr_extra[seeds, :, 0][use]
    cv_s = lists.attr_extra[seeds, :, 2][use]
    rrf_s = lists.rrf[seeds][use]

    sum_ap = np.bincount(inv, weights=a_p, minlength=n_c)
    sum_rrf = np.bincount(inv, weights=rrf_s, minlength=n_c)
    top = np.argsort(-sum_rrf, kind='stable')[:limit]

    def _agg_max(vals):
        out = np.full(n_c, -np.inf, np.float32)
        np.maximum.at(out, inv, vals)
        return out

    counts = np.bincount(inv, minlength=n_c).astype(np.float32)
    sum_rel = np.bincount(inv, weights=r_s, minlength=n_c)
    sum_ppr = np.bincount(inv, weights=p_s, minlength=n_c)
    sum_sem = np.bincount(inv, weights=s_s, minlength=n_c)
    sum_cc = np.bincount(inv, weights=cc_s, minlength=n_c)
    sum_cv = np.bincount(inv, weights=cv_s, minlength=n_c)

    max_as = _agg_max(a_s)
    max_rel = _agg_max(r_s)
    max_ppr = _agg_max(p_s)
    max_sem = _agg_max(s_s)
    max_cc = _agg_max(cc_s)

    c_sel = cands[top]
    cnt_sel = counts[top]

    # Профиль пользователя по всей известной истории (и лайки, и дизлайки)
    pos_all = [k for k, v in known.items() if v == 1]
    neg_all = [k for k, v in known.items() if v == 0]

    if pos_all:
        u_pos = lists.embeddings[pos_all].mean(axis=0)
        u_pos /= max(1e-9, float(np.linalg.norm(u_pos)))
        pos_sem = lists.embeddings[c_sel] @ u_pos
        u_pos_vec = np.zeros(n_items, np.float32)
        u_pos_vec[pos_all] = 1.0
        pos_cf = (lists.sim_mat[c_sel] @ u_pos_vec) / np.sqrt(len(pos_all))
    else:
        pos_sem = np.zeros(len(c_sel), np.float32)
        pos_cf = np.zeros(len(c_sel), np.float32)

    if neg_all:
        u_neg = lists.embeddings[neg_all].mean(axis=0)
        u_neg /= max(1e-9, float(np.linalg.norm(u_neg)))
        neg_sem = lists.embeddings[c_sel] @ u_neg
        u_neg_vec = np.zeros(n_items, np.float32)
        u_neg_vec[neg_all] = 1.0
        neg_cf = (lists.sim_mat[c_sel] @ u_neg_vec) / np.sqrt(len(neg_all))
    else:
        neg_sem = np.zeros(len(c_sel), np.float32)
        neg_cf = np.zeros(len(c_sel), np.float32)

    features = np.column_stack(
        [
            sum_ap[top],
            max_as[top],
            sum_ap[top] / cnt_sel,
            sum_rel[top],
            max_rel[top],
            sum_ppr[top],
            max_ppr[top],
            sum_sem[top],
            max_sem[top],
            max_cc[top],
            sum_cc[top] / cnt_sel,
            sum_cv[top],
            cnt_sel,
            cnt_sel / max(1, len(seeds)),
            pos_sem,
            neg_sem,
            pos_sem - neg_sem,
            pos_cf,
            neg_cf,
            pos_cf - neg_cf,
            lists.ctr[c_sel],
            np.log1p(lists.likes[c_sel]),
            np.log1p(lists.views[c_sel]),
            sum_rrf[top],
        ]
    ).astype(np.float32)
    return c_sel, features


def _collect_personal_groups(users, lists, rel_score, attr_score, attr_prob, kept, stage, anchor_limit, limit, max_unobs, seed):
    xs, ys, gs = [], [], []
    gid = 0
    rng = np.random.default_rng(seed)

    for user in users:
        known = user.known_before(stage)
        target_part = getattr(user, stage)
        seeds = select_anchors(known, lists.likes, anchor_limit)
        if not len(seeds):
            continue
        cands, x = build_user_pool(lists, rel_score, attr_score, attr_prob, kept, known, seeds, limit=limit)
        if not len(cands):
            continue

        pos_set = {k for k, v in target_part.items() if v == 1}
        neg_set = {k for k, v in target_part.items() if v == 0}
        y = np.array([1.0 if c in pos_set else 0.0 for c in cands], dtype=np.float32)
        if y.sum() == 0:
            continue

        pos_idx = np.flatnonzero(y == 1.0)
        exp_neg_idx = np.flatnonzero([c in neg_set for c in cands])
        unobs_idx = np.flatnonzero([(c not in pos_set and c not in neg_set) for c in cands])

        # Обучаем ранжировщик на полном пуле: лайки против явных 0 и сэмплированных кандидатов пула
        if len(unobs_idx) > max_unobs:
            hard = unobs_idx[: max_unobs // 2]
            rest = rng.choice(unobs_idx[max_unobs // 2 :], size=max_unobs - len(hard), replace=False)
            unobs_sel = np.concatenate([hard, rest])
        else:
            unobs_sel = unobs_idx

        sel = np.sort(np.concatenate([pos_idx, exp_neg_idx, unobs_sel]))
        xs.append(x[sel])
        ys.append(y[sel])
        gs.append(np.full(len(sel), gid, dtype=np.int32))
        gid += 1

    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), gid


def fit_personal_ranker(users, lists, rel_score, attr_score, attr_prob, kept, anchor_limit=40, limit=200, seed=42):
    x_tr, y_tr, g_tr, n_tr_groups = _collect_personal_groups(
        users, lists, rel_score, attr_score, attr_prob, kept, 'ranking', anchor_limit, limit, max_unobs=60, seed=seed + 1
    )
    x_va, y_va, g_va, n_va_groups = _collect_personal_groups(
        users, lists, rel_score, attr_score, attr_prob, kept, 'validation', anchor_limit, limit, max_unobs=100, seed=seed + 2
    )

    tr_pool = CBPool(x_tr, label=y_tr, group_id=g_tr)
    va_pool = CBPool(x_va, label=y_va, group_id=g_va)

    model = CatBoostRanker(
        loss_function='YetiRank',
        eval_metric='NDCG:top=10',
        iterations=600,
        learning_rate=0.05,
        depth=5,
        l2_leaf_reg=10.0,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=50, use_best_model=True)

    importances = model.get_feature_importance(va_pool)
    imp_df = (
        pd.DataFrame({'Признак': PERSONAL_FEATURE_NAMES, 'Важность (val)': importances})
        .sort_values('Важность (val)', ascending=False)
        .reset_index(drop=True)
    )
    stats = {
        'Групп (обучение)': n_tr_groups,
        'Групп (валидация)': n_va_groups,
        'Строк (обучение)': len(y_tr),
        'Позитивов (обучение)': int(y_tr.sum()),
        'Лучшая итерация': int(model.get_best_iteration()),
    }
    return model, imp_df, stats
