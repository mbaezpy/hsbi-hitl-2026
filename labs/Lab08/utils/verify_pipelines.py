"""Developer check: python -m utils.verify_pipelines (from labs/Lab08)."""
from collections import Counter
import json
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .pipeline_data import load_segments, sample_ballots
from .pipelines import TIE_ORDER, aggregate, calibrate_workers, prepare_splits, simulate, summarize, winner


def main():
    data = load_segments()
    rows = {row.item_id: row for row in data.itertuples(index=False)}
    with ZipFile('data/source.zip') as archive:
        paths = [name for name in archive.namelist() if '/data/annotated-data/' in name and name.endswith('.json')]
        count = 0
        for path in paths:
            doc = json.loads(archive.read(path))
            for segment_id, segment in doc['sentence_segment'].items():
                row = rows[f"{doc['paper_id']}:{segment_id}"]
                assert row.paper_id == doc['paper_id'] and row.cord_uid == doc['cord_uid']
                assert row.text == segment['segment'] and row.reference == segment['label']['bio-expert']
                assert row.crowd == segment['label']['basic']
                assert set(row.crowd.values()) <= set(TIE_ORDER) and row.reference in TIE_ORDER
                count += 1
    assert count == len(data) == 3177 and len(paths) == data.paper_id.nunique() == 200
    assert data.crowd.map(len).eq(20).all()
    predictions, ties = [], 0
    for row in data.itertuples(index=False):
        counts = Counter(row.crowd.values())
        ties += sum(n == max(counts.values()) for n in counts.values()) > 1
        scores, _ = aggregate(list(row.crowd.items()), {}, 'majority')
        predictions.append(winner(scores))
    accuracy = np.mean(np.array(predictions) == data.reference.to_numpy())
    assert round(accuracy, 3) == .477
    print(f'Original 20-vote basic-interface benchmark: {accuracy:.6f}; paper Table 2: .477; tied items: {ties}.')
    train, validation, test = prepare_splits()
    assert not set(train.paper_id) & set(validation.paper_id) and not set(train.paper_id) & set(test.paper_id)
    assert not set(validation.paper_id) & set(test.paper_id)
    reliability = calibrate_workers(train)
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    model.fit(train.text, train.reference)
    print('Calibrated workers:', len(reliability), '; training crowd judgments:', train.crowd.map(len).sum())
    print('Validation worker IDs present in calibration:', len(set(w for votes in validation.crowd for w in votes) & set(reliability.index)),
          'of', len(set(w for votes in validation.crowd for w in votes)))
    assert sample_ballots(test, 3, 42) == sample_ballots(test, 3, 42)
    assert all(a == b[:3] for a, b in zip(sample_ballots(test, 3, 42), sample_ballots(test, 5, 42)))
    outcomes = []
    for seed in range(5):
        d = simulate(test, model, reliability, n_votes=3, seed=seed, mode='crowd')
        outcomes.append(summarize('crowd', d)['Accuracy'])
    print('Held-out 3-vote majority accuracy, seeds 0–4:', ', '.join(f'{x:.3f}' for x in outcomes))
    for method in ('majority', 'filtered', 'weighted'):
        d = simulate(test, model, reliability, n_votes=3, aggregation=method)
        assert d.votes_requested.sum() == 3*d.reviewed.sum()
        assert (d.votes_used <= d.votes_requested).all()
        print(method, 'requested', d.votes_requested.sum(), 'used', d.votes_used.sum(), 'fallbacks', d.fallback.sum())
    assert winner(aggregate([('A', 'background'), ('B', 'finding')], {}, 'majority')[0]) == 'finding'
    assert aggregate([('unknown', 'finding')], {}, 'weighted')[0] is None
    for method in ('majority', 'filtered', 'weighted'):
        small = test.head(30).copy()
        before = simulate(small, model, reliability, aggregation=method)
        small['reference'] = 'other'
        after = simulate(small, model, reliability, aggregation=method)
        assert before['final'].equals(after['final'])
        assert before['votes'].equals(after['votes'])
    no_workers = test.head(1).copy()
    no_workers.at[0, 'crowd'] = {}
    missing = simulate(no_workers, model, reliability, threshold=1.01, n_votes=3)
    assert missing.fallback.iloc[0] and missing.insufficient_votes.iloc[0]
    assert missing.votes_requested.iloc[0] == 0 and missing.final.iloc[0] == missing.model.iloc[0]
    print('Source alignment, split, tie rule, missing votes, reference independence and budget checks passed.')


if __name__ == '__main__':
    main()
