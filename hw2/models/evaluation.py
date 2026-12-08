"""Validation diagnostics and macro-averaged top-k metrics."""
from collections import Counter

import numpy as np
import pandas as pd

from .ranking import anchors_for, labels_for, user_pool

DISCOUNTS = 1 / np.log2(np.arange(2, 12))
METHODS = ['Популярность', 'i2i · релевантность до фильтра',
           'i2i · релевантность после фильтра', 'i2i · аттрактивность', 'i2i · финальный бустинг']


def top_order(ids, scores, k=10):
    return ids[np.lexsort((ids, -scores))[:k]]


def metrics(top, truth):
    hits = np.fromiter((i in truth for i in top), dtype=float, count=len(top))
    ideal = DISCOUNTS[:min(len(truth), 10)].sum()
    return np.array([hits @ DISCOUNTS[:len(top)] / ideal, hits.sum() / len(truth)])


def pair_audit(lists, kept, audit):
    rows = []
    for name, mask in [('До фильтра', lists.valid), ('После фильтра', kept)]:
        check = mask & audit
        rows.append([name, int(check.sum()), lists.teacher[check].mean() if check.any() else np.nan,
                     mask.sum(axis=1).mean()])
    return pd.DataFrame(rows, columns=['Вариант', 'Контрольные пары', 'Доля связанных',
                                      'Средняя длина списка']).set_index('Вариант')


def grouped_ndcg(users, lists, rel, attr, kept, anchor_limit, seed):
    sums = np.zeros(2)
    all_groups = observed_groups = groups = total_pairs = mixed = 0
    mixed_sums = np.zeros(2)
    for u in users:
        seeds = anchors_for(u, u.known('validation'), anchor_limit, seed)
        lookup = labels_for(u.validation, len(lists.items))
        for anchor in seeds:
            all_groups += 1
            ids = lists.items[anchor]
            labels = lookup[ids]
            observed = kept[anchor] & (labels >= 0)
            observed_groups += int(observed.any())
            truth = set(ids[observed & (labels == 1)])
            if not truth:
                continue
            groups += 1
            total_pairs += int(observed.sum())
            scores = [metrics(top_order(ids[observed], score[anchor, observed]), truth)[0]
                      for score in (rel, attr)]
            sums += scores
            if (labels[observed] == 0).any():
                mixed += 1
                mixed_sums += scores
    table = pd.DataFrame({'Все группы с лайком': sums / max(1, groups),
                          'Группы с обеими оценками': mixed_sums / mixed if mixed else np.nan},
                         index=['Релевантность', 'Аттрактивность'])
    counts = {'Всего групп': all_groups, 'Есть оценка': observed_groups, 'Есть лайк': groups,
              'Есть обе оценки': mixed, 'Оценённых пар в группах с лайком': total_pairs}
    return table, counts


def evaluate(raw_users, users, lists, rel, attr, kept, model, stage, anchor_limit, limit, seed):
    """Test labels enter exclusively here, after the recommendation rules are frozen."""
    sums = np.zeros((len(METHODS), 2))
    rec = np.zeros(2)
    counts = Counter()
    popularity = np.lexsort((np.arange(len(lists.items)), -lists.likes))
    # Batch personal-model inference over the whole cohort for efficiency.
    pending = []

    def flush():
        nonlocal pending
        sizes = [len(pool.ids) for pool, truth in pending]
        if sum(sizes):
            x = np.concatenate([pool.x for pool, truth in pending])
            scores = iter(np.split(model.predict_proba(x)[:, 1], np.cumsum(sizes)[:-1]))
        else:
            scores = iter([np.array([])] * len(pending))
        for (pool, truth), values in zip(pending, scores):
            sums[4] += metrics(top_order(pool.ids, values), truth)
        pending = []

    for raw, user in zip(raw_users, users):
        known = user.known(stage)
        seeds = anchors_for(user, known, anchor_limit, seed)
        target_all = sum(v == 1 for v in getattr(raw, stage).values())
        target_catalog = {k for k, v in getattr(user, stage).items() if v == 1}
        truth = target_catalog.difference(known)
        counts['Пользователи подвыборки'] += 1
        counts['Исходные целевые пары'] += target_all
        counts['Цели вне каталога'] += target_all - len(target_catalog)
        counts['Цели уже в истории'] += len(target_catalog) - len(truth)
        if not len(seeds):
            counts['Исключены пользователи без опоры'] += 1
            counts['Цели пользователей без опоры'] += len(truth)
            continue
        if not truth:
            counts['Исключены пользователи без допустимой цели'] += 1
            continue
        counts['Пользователи в оценке'] += 1
        counts['Допустимые целевые пары'] += len(truth)
        pool = user_pool(lists, rel, attr, kept, known, seeds, limit)
        pre = user_pool(lists, rel, lists.raw, lists.valid, known, seeds, limit)
        for j, p in enumerate((pre, pool)):
            rec[j] += len(truth.intersection(p.ids)) / len(truth)
        counts['Целей вне кандидатов после фильтра'] += len(truth.difference(pool.ids))
        pop_top = []
        for i in popularity:
            if i not in known:
                pop_top.append(i)
                if len(pop_top) == 10:
                    break
        for j, top in enumerate((pop_top, top_order(pre.ids, pre.x[:, 0]),
                                 top_order(pool.ids, pool.x[:, 0]),
                                 top_order(pool.ids, pool.x[:, 1]))):
            sums[j] += metrics(top, truth)
        counts['Получили полный i2i top-10 после фильтра'] += int(len(pool.ids) >= 10)
        pending.append((pool, truth))
        if len(pending) >= 128:
            flush()
    if pending:
        flush()
    n = counts['Пользователи в оценке']
    if not n:
        raise ValueError(f'Нет допустимых пользователей для {stage}')
    counts['Исключено пользователей всего'] = len(users) - n
    counts['Исключено целевых пар всего'] = counts['Исходные целевые пары'] - counts['Допустимые целевые пары']
    table = pd.DataFrame(sums / n, index=METHODS, columns=['NDCG@10', 'Recall@10'])
    retrieval = pd.Series(rec / n, index=['До фильтра', 'После фильтра'], name=f'Recall@{limit}')
    return table, retrieval, pd.Series(counts)


def list_example(users, lists, rel, attr, kept, names, anchor_limit, seed):
    """First validation group with both labels and a changed top position."""
    for user in users:
        seeds = anchors_for(user, user.known('validation'), anchor_limit, seed)
        lookup = labels_for(user.validation, len(lists.items))
        for a in seeds:
            ids = lists.items[a]
            observed = kept[a] & (lookup[ids] >= 0)
            group = ids[observed]
            if len(group) < 3 or len(set(lookup[group])) != 2:
                continue
            by_rel = top_order(group, rel[a, observed], len(group))
            by_attr = top_order(group, attr[a, observed], len(group))
            if by_rel[0] == by_attr[0]:
                continue
            positions = {item: rank for rank, item in enumerate(by_rel, 1)}
            rows = [(str(names[item])[:85], int(lookup[item]), positions[item], rank)
                    for rank, item in enumerate(by_attr[:10], 1)]
            return user.uid, names[a], pd.DataFrame(rows, columns=[
                'Кандидат', 'Оценка', 'Место по релевантности', 'Место по аттрактивности'])
    return None


def choose_filter(users, lists, rel, strict, audit, anchor_limit, limit, seed):
    """Choose the smallest per-anchor floor retaining 90% of raw validation Recall@M."""
    order = np.argsort(-rel, axis=1, kind='stable')
    rank = np.argsort(order, axis=1)
    floors = [0, 10, 20, 40, 60, 80, 100, lists.items.shape[1]]
    floors = sorted(set(f for f in floors if f <= lists.items.shape[1]))
    masks = [strict | (lists.valid & (rank < f)) for f in floors]
    totals = np.zeros(len(masks))
    n = 0
    catalog = len(lists.items)
    for user in users:
        known = user.known('validation')
        seeds = anchors_for(user, known, anchor_limit, seed)
        truth = {k for k, v in user.validation.items() if v == 1 and k not in known}
        if not len(seeds) or not truth:
            continue
        n += 1
        ids = lists.items[seeds]
        seen = np.zeros(catalog, bool)
        seen[list(known)] = True
        fresh = ~seen[ids]
        raw = lists.raw[seeds]
        for j, mask in enumerate(masks):
            use = fresh & mask[seeds]
            candidates, inverse = np.unique(ids[use], return_inverse=True)
            best = np.full(len(candidates), -np.inf)
            np.maximum.at(best, inverse, raw[use])
            top = top_order(candidates, best, limit)
            totals[j] += len(truth.intersection(top)) / len(truth)
    recall = totals / n
    # The largest floor is the full raw union, so the constraint is feasible.
    selected = int(np.flatnonzero(recall >= .90 * recall[-1])[0])
    rows = []
    for floor, mask, score in zip(floors, masks, recall):
        pairs = mask & audit
        rows.append((floor, mask.sum(axis=1).mean(), lists.teacher[pairs].mean(), score))
    report = pd.DataFrame(rows, columns=['Минимум на опору', 'Средняя длина',
                          'Доля связанных на контроле', f'Recall@{limit}']).set_index('Минимум на опору')
    return masks[selected], floors[selected], report
