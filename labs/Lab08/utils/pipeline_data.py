"""Load published segments and replay individual basic-interface votes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_segments(path='data/segments.jsonl'):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError('Prepare the dataset first: python labs/Lab08/prepare_data.py (from the repository root).')
    with path.open(encoding='utf-8') as source:
        return pd.DataFrame(json.loads(line) for line in source)


def sample_ballots(items, k, seed):
    """Sample actual worker/label pairs; prefixes are identical for different k."""
    if not isinstance(k, int) or k < 1:
        raise ValueError('The number of votes must be a positive integer.')
    result = []
    for row in items.itertuples(index=False):
        workers = sorted(row.crowd)
        key = f'{seed}:{row.item_id}'.encode('utf-8')
        item_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
        order = np.random.default_rng(item_seed).permutation(len(workers))[:k]
        result.append([(workers[i], row.crowd[workers[i]]) for i in order])
    return result


def sample_votes(items, k, seed):
    return [[label for _, label in ballot] for ballot in sample_ballots(items, k, seed)]
