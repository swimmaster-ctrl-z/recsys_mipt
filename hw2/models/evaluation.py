from collections import Counter

import numpy as np
import pandas as pd

from .ranking import build_user_pool, labels_array, select_anchors

DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))

METHODS = [
    'Популярность',
    'i2i (релевантность до фильтра)',
    'i2i (релевантность после фильтра)',
    'i2i (аттрактивность, max)',
    'i2i (аттрактивность, sum)',
    'Финальный CatBoostRanker',
]


def top_k_ids(ids, scores, k=10):
    if not len(ids):
        return np.array([], dtype=np.int32)
    order = np.argsort(-scores, kind='stable')[:k]
    return ids[order]


def ndcg_recall_at_10(top, truth):
    if not len(top) or not truth:
        return np.array([0.0, 0.0])
    hits = np.fromiter((i in truth for i in top), dtype=float, count=len(top))
    ideal = DISCOUNTS[: min(len(truth), 10)].sum()
    return np.array([float(hits @ DISCOUNTS[: len(top)] / ideal), float(hits.sum() / len(truth))])


def sweep_relevance_thresholds(users, lists, rel_score, audit_mask, thresholds, anchor_limit=40, limit=200):
    n_items = len(lists.items)
    val_cases = []
    for user in users:
        known = user.known_before('validation')
        seeds = select_anchors(known, lists.likes, anchor_limit)
        truth = {k for k, v in user.validation.items() if v == 1 and k not in known}
        if len(seeds) and truth:
            val_cases.append((known, seeds, truth))

    rows = []
    for th in thresholds:
        mask = lists.valid & (rel_score >= th)
        aud = mask & audit_mask
        share_rel = float(lists.teacher[aud].mean()) if aud.any() else np.nan
        avg_len = float(mask.sum(axis=1).mean())

        rec_sum = 0.0
        full10 = 0
        for known, seeds, truth in val_cases:
            ids = lists.items[seeds]
            seen = np.zeros(n_items, bool)
            seen[list(known.keys())] = True
            use = mask[seeds] & ~seen[ids]
            cands, inv = np.unique(ids[use], return_inverse=True)
            if len(cands):
                agg = np.bincount(inv, weights=lists.rrf[seeds][use], minlength=len(cands))
                top = cands[np.argsort(-agg, kind='stable')[:limit]]
                rec_sum += len(truth.intersection(top)) / len(truth)
                full10 += int(len(cands) >= 10)

        rows.append(
            {
                'Порог': th,
                'Средняя длина списка': avg_len,
                'Контрольных пар': int(aud.sum()),
                'Доля связанных (аудит)': share_rel,
                f'Recall@{limit} (вал.)': rec_sum / max(1, len(val_cases)),
                'Доля с >=10 кандидатами': full10 / max(1, len(val_cases)),
            }
        )
    return pd.DataFrame(rows).set_index('Порог')


def relevance_before_after(sweep_df, threshold, limit=200):
    rec_col = f'Recall@{limit} (вал.)'
    sub = sweep_df.loc[[0.0, threshold], ['Контрольных пар', 'Доля связанных (аудит)', 'Средняя длина списка', rec_col]].copy()
    sub.index = ['До фильтра', 'После фильтра']
    sub.index.name = 'Вариант'
    return sub.rename(columns={'Доля связанных (аудит)': 'Доля связанных', rec_col: f'Recall@{limit}'})


def grouped_ndcg_validation(users, lists, rel_score, attr_score, kept, anchor_limit=40, seed=42):
    n_items = len(lists.items)
    rng = np.random.default_rng(seed)

    sums_all = np.zeros(4)
    sums_mixed = np.zeros(4)
    n_total = n_obs = n_like = n_mixed = n_pairs = 0

    for user in users:
        known = user.known_before('validation')
        seeds = select_anchors(known, lists.likes, anchor_limit)
        lbl_arr = labels_array(user.validation, n_items)
        for anc in seeds:
            n_total += 1
            ids = lists.items[anc]
            lbl = lbl_arr[ids]
            obs = kept[anc] & (lbl >= 0)
            if obs.any():
                n_obs += 1
            truth = set(ids[obs & (lbl == 1)])
            if not truth:
                continue

            n_like += 1
            n_pairs += int(obs.sum())
            c_obs = ids[obs]
            orderings = [
                rng.random(len(c_obs)),
                rel_score[anc, obs],
                lists.ctr[c_obs],
                attr_score[anc, obs],
            ]
            scores = np.array([ndcg_recall_at_10(top_k_ids(c_obs, sc, 10), truth)[0] for sc in orderings])
            sums_all += scores
            if (lbl[obs] == 0).any():
                n_mixed += 1
                sums_mixed += scores

    table = pd.DataFrame(
        {
            'Все группы с лайком': sums_all / max(1, n_like),
            'Группы с оценками 0 и 1': sums_mixed / max(1, n_mixed),
        },
        index=['Случайный порядок', 'По релевантности', 'По глобальному CTR', 'По аттрактивности'],
    )
    counts = {
        'Всего групп': n_total,
        'Групп с оценками': n_obs,
        'Групп с лайком': n_like,
        'Смешанных групп (0 и 1)': n_mixed,
        'Оценённых пар в группах с лайком': n_pairs,
    }
    return table, counts


def evaluate_stage(raw_users, users, lists, rel_score, attr_score, attr_prob, kept, ranker, stage, anchor_limit=40, limit=200):
    sums = np.zeros((len(METHODS), 2))
    recall_m = np.zeros(2)
    counts = Counter()
    pop_order = np.argsort(-lists.likes, kind='stable')

    per_user_attr_sum = []
    per_user_ranker = []

    for raw_u, u in zip(raw_users, users):
        known = u.known_before(stage)
        seeds = select_anchors(known, lists.likes, anchor_limit)

        raw_target_likes = sum(v == 1 for v in getattr(raw_u, stage).values())
        cat_target_likes = {k for k, v in getattr(u, stage).items() if v == 1}
        truth = cat_target_likes.difference(known)

        counts['Пользователи подвыборки'] += 1
        counts['Исходные целевые лайки'] += raw_target_likes
        counts['Цели вне каталога'] += raw_target_likes - len(cat_target_likes)
        counts['Цели уже в истории'] += len(cat_target_likes) - len(truth)

        if not len(seeds):
            counts['Исключены пользователи без опоры'] += 1
            counts['Цели пользователей без опоры'] += len(truth)
            continue
        if not truth:
            counts['Исключены пользователи без допустимой цели'] += 1
            continue

        counts['Пользователи в оценке'] += 1
        counts['Допустимые целевые лайки'] += len(truth)

        c_pre, x_pre = build_user_pool(
            lists, rel_score, attr_score, attr_prob, lists.valid, known, seeds, limit=limit
        )
        c_post, x_post = build_user_pool(
            lists, rel_score, attr_score, attr_prob, kept, known, seeds, limit=limit
        )

        recall_m[0] += len(truth.intersection(c_pre)) / len(truth)
        recall_m[1] += len(truth.intersection(c_post)) / len(truth)
        counts['Целей вне пула после фильтра'] += len(truth.difference(c_post))
        counts['Получили полный top-10 после фильтра'] += int(len(c_post) >= 10)

        pop_top = []
        for idx in pop_order:
            if idx not in known:
                pop_top.append(idx)
                if len(pop_top) == 10:
                    break

        ranker_scores = ranker.predict(x_post) if len(c_post) else np.array([])
        tops = [
            pop_top,
            top_k_ids(c_pre, x_pre[:, 3], 10),       # sum_rel до фильтра
            top_k_ids(c_post, x_post[:, 3], 10),     # sum_rel после фильтра
            top_k_ids(c_post, x_post[:, 1], 10),     # max_attr
            top_k_ids(c_post, x_post[:, 0], 10),     # sum_attr_prob
            top_k_ids(c_post, ranker_scores, 10),    # CatBoostRanker
        ]

        for j, top in enumerate(tops):
            m = ndcg_recall_at_10(top, truth)
            sums[j] += m
            if j == 4:
                per_user_attr_sum.append(m)
            elif j == 5:
                per_user_ranker.append(m)

    n_eval = counts['Пользователи в оценке']
    counts['Исключено пользователей всего'] = len(users) - n_eval
    counts['Исключено целевых лайков всего'] = counts['Исходные целевые лайки'] - counts['Допустимые целевые лайки']

    table = pd.DataFrame(sums / n_eval, index=METHODS, columns=['NDCG@10', 'Recall@10'])
    rec_series = pd.Series(recall_m / n_eval, index=['До фильтра', 'После фильтра'], name=f'Recall@{limit}')

    diff = np.array(per_user_ranker) - np.array(per_user_attr_sum)
    ci95 = 1.96 * diff.std(axis=0) / np.sqrt(len(diff))
    sig = {
        'dNDCG@10': float(diff[:, 0].mean()),
        'ci_ndcg': float(ci95[0]),
        'dRecall@10': float(diff[:, 1].mean()),
        'ci_recall': float(ci95[1]),
    }
    return table, rec_series, pd.Series(counts), sig


def find_rerank_example(users, lists, rel_score, attr_score, kept, titles, anchor_limit=40):
    """Ищем наглядную смешанную группу валидации, где аттрактивность меняет лидера."""
    n_items = len(lists.items)
    for user in users:
        known = user.known_before('validation')
        seeds = select_anchors(known, lists.likes, anchor_limit)
        lbl_arr = labels_array(user.validation, n_items)
        for anc in seeds:
            ids = lists.items[anc]
            obs = kept[anc] & (lbl_arr[ids] >= 0)
            grp = ids[obs]
            if len(grp) < 4 or len(set(lbl_arr[grp])) != 2:
                continue
            by_rel = top_k_ids(grp, rel_score[anc, obs], len(grp))
            by_attr = top_k_ids(grp, attr_score[anc, obs], len(grp))
            if by_rel[0] == by_attr[0]:
                continue
            # Берём показательный случай, где на 1-е место поднялся лайк (или поменялся топ)
            if lbl_arr[by_attr[0]] == 1 and lbl_arr[by_rel[0]] == 0:
                rel_rank = {item: r for r, item in enumerate(by_rel, 1)}
                rows = [
                    {
                        'Кандидат': str(titles[item])[:85],
                        'Оценка': int(lbl_arr[item]),
                        'Место по релевантности': rel_rank[item],
                        'Место по аттрактивности': rank,
                    }
                    for rank, item in enumerate(by_attr[:10], 1)
                ]
                return user.uid, titles[anc], pd.DataFrame(rows)
    return None
