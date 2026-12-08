"""Reading the original Dzen archive and making per-user holdouts."""
import csv
import gzip
import hashlib
import heapq
import json
import shutil
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
csv.field_size_limit(sys.maxsize)


def unpack(directory):
    directory = Path(directory)
    required = {'user_ratings.gz', 'item_meta.gz'}
    missing = {name for name in required if not (directory / name).is_file()}
    if not missing:
        return
    with tarfile.open(directory / 'zen_dataset.tar.gz', 'r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if name in missing and member.isfile():
                destination = directory / name
                partial = destination.with_suffix('.part')
                with archive.extractfile(member) as source, partial.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                partial.replace(destination)
                missing.remove(name)
    if missing:
        raise ValueError(f'В архиве отсутствуют {missing}')


def user_seed(uid, seed):
    data = f'{seed}/{uid}'.encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), 'big')


def ratings(text):
    # The source contains Python dictionaries with quoted integer IDs.
    values = json.loads(text.replace("'", '"'))
    if any(v not in (0, 1) for v in values.values()):
        raise ValueError('Неизвестная оценка')
    return values


def inventory(row_name, users, items, train_n, test_n):
    return {'Этап': row_name, 'Пользователи': users, 'Объекты': items,
            'Train': train_n, 'Test': test_n, 'Взаимодействия': train_n + test_n}


def read_sample(directory, n_users, seed=SEED):
    """Hash reservoir selected exclusively from train. Test is opaque to selection."""
    unpack(directory)
    heap = []
    objects = set()
    n_train = n_test = n_all = n_eligible = 0
    with gzip.open(Path(directory) / 'user_ratings.gz', 'rt', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            uid = row['userId']
            train = ratings(row['trainRatings'])
            # Full-data counts are descriptive only. No test-derived feature is returned.
            test = ratings(row['testRatings'])
            n_all += 1
            objects.update(train)
            objects.update(test)
            n_train += len(train)
            n_test += len(test)
            if len(train) < 30 or sum(train.values()) < 4:
                continue
            n_eligible += 1
            priority = user_seed(uid, seed)
            if len(heap) < n_users or priority < -heap[0][0]:
                entry = (-priority, uid, row['trainRatings'], row['testRatings'])
                if len(heap) < n_users:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heapreplace(heap, entry)
    sample = [(uid, ratings(a), ratings(b)) for _, uid, a, b in sorted(heap, reverse=True)]
    sampled_items = set()
    for _, a, b in sample:
        sampled_items.update(a)
        sampled_items.update(b)
    rows = [inventory('Исходные данные', n_all, len(objects), n_train, n_test),
            inventory('Подвыборка', len(sample), len(sampled_items),
                      sum(len(a) for _, a, _ in sample), sum(len(b) for _, _, b in sample))]
    return sample, rows, n_eligible


@dataclass
class User:
    uid: str
    history: dict
    attraction: dict
    ranking: dict
    validation: dict
    test: dict

    def known(self, stage):
        stages = [self.history, self.attraction, self.ranking, self.validation]
        count = {'attraction': 1, 'ranking': 2, 'validation': 3, 'test': 4}[stage]
        return {key: value for part in stages[:count] for key, value in part.items()}


def split_users(sample, seed=SEED):
    users = []
    for uid, train, test in sample:
        keys = sorted(train)
        rng = np.random.default_rng(user_seed(uid, seed + 1))
        rng.shuffle(keys)
        n = len(keys)
        boundaries = (0, int(.55*n), int(.75*n), int(.90*n), n)
        parts = [{k: train[k] for k in keys[a:b]} for a, b in zip(boundaries, boundaries[1:])]
        users.append(User(uid, *parts, test))
    return users


def candidate_catalog(users, limit):
    exposures, likes = Counter(), Counter()
    for user in users:
        exposures.update(user.history.keys())
        likes.update(k for k, v in user.history.items() if v == 1)
    return sorted(likes, key=lambda k: (-exposures[k], k))[:limit]


def encode_users(users, ids):
    index = {item: i for i, item in enumerate(ids)}
    def encode(part):
        return {index[k]: v for k, v in part.items() if k in index}
    return [User(u.uid, *(encode(part) for part in
                 [u.history, u.attraction, u.ranking, u.validation, u.test])) for u in users]


def rating_frame(users):
    stages = ['history', 'attraction', 'ranking', 'validation']
    counts = {stage: Counter(v for u in users for v in getattr(u, stage).values())
              for stage in stages}
    return pd.DataFrame(counts).T.rename(columns={0: 'Оценка 0', 1: 'Оценка 1'}).fillna(0)


def load_meta(directory, shortlist):
    """Keep title and a bounded article lead for history-selected item IDs."""
    wanted = set(shortlist)
    records = {}
    with gzip.open(Path(directory) / 'item_meta.gz', 'rt', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            item = row['itemId']
            if item not in wanted or item in records:
                continue
            title = ' '.join(row['title'].split())
            lead = ' '.join(row['content'][:1600].split())[:650]
            text = ' '.join([title, title, lead]).strip()
            if text and any(ch.isalpha() for ch in text):
                records[item] = (title or lead[:100], text)
    order = [k for k in shortlist if k in records]
    return pd.DataFrame([records[k] for k in order], index=pd.Index(order, name='itemId'),
                        columns=['title', 'text'])
