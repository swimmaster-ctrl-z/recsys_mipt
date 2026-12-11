import csv
import gzip
import json
import sys
import tarfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
csv.field_size_limit(sys.maxsize)


def ensure_unpacked(data_dir):
    data_dir = Path(data_dir)
    needed = {'user_ratings.gz', 'item_meta.gz'}
    missing = {name for name in needed if not (data_dir / name).is_file()}
    if not missing:
        return

    archive_path = data_dir / 'zen_dataset.tar.gz'
    if not archive_path.is_file():
        raise FileNotFoundError(f'Не найден архив {archive_path}. Скачайте его по инструкции из DATA.md.')

    with tarfile.open(archive_path, 'r:gz') as tar:
        for member in tar:
            fname = Path(member.name).name
            if fname in missing and member.isfile():
                src = tar.extractfile(member)
                with open(data_dir / fname, 'wb') as dst:
                    dst.write(src.read())
                missing.remove(fname)


def _parse_ratings(raw_str):
    # В файле словари записаны в стиле Python с одинарными кавычками
    return json.loads(raw_str.replace("'", '"'))


def _user_rng(uid, seed):
    s = zlib.crc32(f'{seed}:{uid}'.encode()) & 0xFFFFFFFF
    return np.random.default_rng(s)


def make_stats_row(stage_name, n_users, n_items, n_train, n_test):
    return {
        'Этап': stage_name,
        'Пользователи': n_users,
        'Объекты': n_items,
        'Train': n_train,
        'Test': n_test,
        'Всего взаимодействий': n_train + n_test,
    }


def load_sample(data_dir, n_users=6000, min_train=30, min_likes=4, seed=SEED):
    ensure_unpacked(data_dir)
    eligible = []
    all_items = set()
    n_all = n_train_all = n_test_all = 0

    with gzip.open(Path(data_dir) / 'user_ratings.gz', 'rt', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            tr = _parse_ratings(row['trainRatings'])
            te = _parse_ratings(row['testRatings'])
            n_all += 1
            n_train_all += len(tr)
            n_test_all += len(te)
            all_items.update(tr.keys())
            all_items.update(te.keys())

            if len(tr) >= min_train and sum(tr.values()) >= min_likes:
                eligible.append((row['userId'], tr, te))

    eligible.sort(key=lambda x: x[0])
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(eligible), size=min(n_users, len(eligible)), replace=False))
    sample = [eligible[i] for i in idx]

    sample_items = set()
    for _, tr, te in sample:
        sample_items.update(tr.keys())
        sample_items.update(te.keys())

    stats = [
        make_stats_row('Исходные данные', n_all, len(all_items), n_train_all, n_test_all),
        make_stats_row(
            'Подвыборка пользователей',
            len(sample),
            len(sample_items),
            sum(len(tr) for _, tr, _ in sample),
            sum(len(te) for _, _, te in sample),
        ),
    ]
    return sample, stats, len(eligible)


@dataclass
class UserSplit:
    uid: str
    history: dict
    attraction: dict
    ranking: dict
    validation: dict
    test: dict

    def known_before(self, stage):
        parts = [self.history, self.attraction, self.ranking, self.validation]
        limit = {'attraction': 1, 'ranking': 2, 'validation': 3, 'test': 4}[stage]
        merged = {}
        for part in parts[:limit]:
            merged.update(part)
        return merged


def split_interactions(sample, seed=SEED):
    users = []
    for uid, tr, te in sample:
        keys = sorted(tr.keys())
        _user_rng(uid, seed).shuffle(keys)
        n = len(keys)
        b1, b2, b3 = int(0.55 * n), int(0.75 * n), int(0.90 * n)
        users.append(
            UserSplit(
                uid=uid,
                history={k: tr[k] for k in keys[:b1]},
                attraction={k: tr[k] for k in keys[b1:b2]},
                ranking={k: tr[k] for k in keys[b2:b3]},
                validation={k: tr[k] for k in keys[b3:]},
                test=te,
            )
        )
    return users


def build_catalog(data_dir, raw_users, min_history_likes=3):
    hist_likes = Counter()
    for u in raw_users:
        hist_likes.update(k for k, v in u.history.items() if v == 1)

    wanted = {item_id for item_id, cnt in hist_likes.items() if cnt >= min_history_likes}
    records = {}
    with gzip.open(Path(data_dir) / 'item_meta.gz', 'rt', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            iid = row['itemId']
            if iid not in wanted or iid in records:
                continue
            title = ' '.join(row['title'].split())
            lead = ' '.join(row['content'][:1600].split())[:800]
            if title:
                records[iid] = (title, lead)

    # Сортируем по itemId, чтобы индекс никак не зависел от популярности
    ordered_ids = sorted(records.keys())
    rows = [(records[k][0], records[k][1], f'{records[k][0]}. {records[k][1]}'.strip()) for k in ordered_ids]
    meta = pd.DataFrame(rows, index=pd.Index(ordered_ids, name='itemId'), columns=['title', 'lead', 'text'])
    return meta


def encode_users(raw_users, item_ids):
    item_to_idx = {iid: i for i, iid in enumerate(item_ids)}

    def _encode(d):
        return {item_to_idx[k]: v for k, v in d.items() if k in item_to_idx}

    return [
        UserSplit(
            uid=u.uid,
            history=_encode(u.history),
            attraction=_encode(u.attraction),
            ranking=_encode(u.ranking),
            validation=_encode(u.validation),
            test=_encode(u.test),
        )
        for u in raw_users
    ]


def stage_rating_table(users):
    stages = ['history', 'attraction', 'ranking', 'validation']
    rows = []
    for st in stages:
        cnt = Counter(v for u in users for v in getattr(u, st).values())
        rows.append((st, int(cnt[0]), int(cnt[1]), cnt[1] / max(1, cnt[0] + cnt[1])))
    return pd.DataFrame(rows, columns=['Этап', 'Оценка 0', 'Оценка 1', 'Доля лайков']).set_index('Этап')
