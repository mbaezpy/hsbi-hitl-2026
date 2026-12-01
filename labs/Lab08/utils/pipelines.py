"""Small helpers for the Lab 08 annotation-pipeline demonstration."""
from collections import defaultdict
from numbers import Integral, Real

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from .pipeline_data import load_segments, sample_ballots

# He et al., Section 3.6.3: CODA-19's tie-breaking priority.
TIE_ORDER = ('finding', 'method', 'purpose', 'background', 'other')

_CONFIGURATION = {
    'min_calibration_judgments': 10,
    'filter_min_accuracy': 0.30,
    'weighting_method': 'accuracy',
}


def set_configuration(*, min_calibration_judgments=None, filter_min_accuracy=None,
                      weighting_method=None):
    """Update supplied settings; recalibrate workers after changing the minimum."""
    updates = {}
    if min_calibration_judgments is not None:
        if isinstance(min_calibration_judgments, bool) or not isinstance(min_calibration_judgments, Integral) or min_calibration_judgments < 1:
            raise ValueError('min_calibration_judgments must be a positive integer.')
        updates['min_calibration_judgments'] = int(min_calibration_judgments)
    if filter_min_accuracy is not None:
        if isinstance(filter_min_accuracy, bool) or not isinstance(filter_min_accuracy, Real) or not np.isfinite(filter_min_accuracy) or not 0 <= filter_min_accuracy <= 1:
            raise ValueError('filter_min_accuracy must be between 0 and 1.')
        updates['filter_min_accuracy'] = float(filter_min_accuracy)
    if weighting_method is not None:
        if weighting_method != 'accuracy':
            raise ValueError("weighting_method must be 'accuracy'.")
        updates['weighting_method'] = weighting_method
    _CONFIGURATION.update(updates)


def get_configuration():
    """Return a copy of the active settings."""
    return _CONFIGURATION.copy()


def prepare_splits(seed=42):
    data = load_segments()
    train_idx, rest_idx = next(GroupShuffleSplit(n_splits=1, train_size=.2, random_state=seed).split(data, groups=data.paper_id))
    train = data.iloc[train_idx].reset_index(drop=True)
    rest = data.iloc[rest_idx].reset_index(drop=True)
    val_idx, test_idx = next(GroupShuffleSplit(n_splits=1, train_size=.5, random_state=seed).split(rest, groups=rest.paper_id))
    return train, rest.iloc[val_idx].reset_index(drop=True), rest.iloc[test_idx].reset_index(drop=True)


def calibrate_workers(train, min_examples=None):
    """Calculate worker accuracy using training references and the configured minimum."""
    if min_examples is None:
        min_examples = _CONFIGURATION['min_calibration_judgments']
    scores = defaultdict(list)
    for row in train.itertuples(index=False):
        for worker, vote in row.crowd.items():
            scores[worker].append(vote == row.reference)
    result = pd.Series({worker: sum(values) / len(values) for worker, values in scores.items() if len(values) >= min_examples}, dtype=float)
    result.attrs['min_calibration_judgments'] = min_examples
    return result


def _check_reliability(aggregation, reliability):
    if aggregation not in ('majority', 'filtered', 'weighted'):
        raise ValueError('Choose majority, filtered, or weighted.')
    if aggregation != 'majority':
        if reliability is None or not isinstance(reliability, pd.Series) or 'min_calibration_judgments' not in reliability.attrs:
            raise ValueError('Filtered and weighted voting require reliability = calibrate_workers(train), using training data.')
        if reliability.attrs['min_calibration_judgments'] != _CONFIGURATION['min_calibration_judgments']:
            raise ValueError('Calibration settings changed; rerun reliability = calibrate_workers(train).')


def aggregate(ballots, reliability, strategy='majority', minimum_accuracy=None):
    """Return class proportions and retained votes; None if no usable vote.

    All requested ballots count as effort, even if excluded. Unknown workers
    are not assigned a fabricated reliability score. Filtered uses equally
    weighted workers meeting the threshold; weighted uses calibrated accuracy
    as weight. Ties use the source paper's fixed priority order.
    """
    if strategy not in ('majority', 'filtered', 'weighted'):
        raise ValueError('Choose majority, filtered, or weighted.')
    if minimum_accuracy is None:
        minimum_accuracy = _CONFIGURATION['filter_min_accuracy']
    scores = {label: 0.0 for label in TIE_ORDER}
    used = []
    for worker, label in ballots:
        if strategy != 'majority' and worker not in reliability:
            continue
        if strategy == 'filtered' and reliability[worker] < minimum_accuracy:
            continue
        if strategy == 'weighted' and _CONFIGURATION['weighting_method'] == 'accuracy':
            weight = reliability[worker]
        else:
            weight = 1.0
        if weight > 0:
            scores[label] += weight
            used.append((worker, label))
    total = sum(scores.values())
    return ({label: scores[label] / total for label in TIE_ORDER} if total else None), used


def winner(scores):
    return max(TIE_ORDER, key=lambda label: scores[label])


def simulate(items, model, reliability, threshold=.55, n_votes=3, aggregation='majority', seed=42, mode='routing', model_weight=0):
    """Replay a pipeline; no evaluation reference affects any decision."""
    if mode not in ('model', 'crowd', 'routing') or not 0 <= model_weight <= 1:
        raise ValueError('Invalid pipeline mode or model weight.')
    _check_reliability(aggregation, reliability)
    probs = model.predict_proba(items.text)
    classes = model.classes_
    ballots = sample_ballots(items, n_votes, seed)
    rows = []
    for i, item in enumerate(items.itertuples(index=False)):
        prediction = classes[probs[i].argmax()]
        confidence = float(probs[i].max())
        review = mode == 'crowd' or (mode == 'routing' and confidence < threshold)
        requested = ballots[i] if review else []
        scores, used = aggregate(requested, reliability, aggregation) if review else (None, [])
        undecided = mode == 'crowd' and scores is None
        fallback = mode == 'routing' and review and scores is None
        if scores is not None:
            combined = {label: (1-model_weight)*scores[label] + model_weight*probs[i, list(classes).index(label)] for label in TIE_ORDER}
            final = winner(combined)
        else:
            final = None if undecided else prediction
        rows.append({'item_id': item.item_id, 'text': item.text, 'reference': item.reference,
                     'model': prediction, 'confidence': confidence, 'reviewed': review,
                     'votes': [f'{worker}: {label}' for worker, label in requested],
                     'used_votes': [f'{worker}: {label}' for worker, label in used],
                     'votes_requested': len(requested), 'votes_used': len(used),
                     'insufficient_votes': review and len(requested) < n_votes,
                     'fallback': fallback, 'undecided': undecided, 'final': final})
    return pd.DataFrame(rows)


def summarize(name, decisions):
    decided = decisions[decisions.final.notna()]
    return {'Pipeline': name,
            'Accuracy': float(accuracy_score(decided.reference, decided.final)) if len(decided) else np.nan,
            'Macro-F1': float(f1_score(decided.reference, decided.final, labels=TIE_ORDER, average='macro', zero_division=0)) if len(decided) else np.nan,
            'Coverage (%)': 100.0 * len(decided) / len(decisions) if len(decisions) else np.nan,
            'Undecided': len(decisions) - len(decided),
            'Crowd judgments': int(decisions.votes_requested.sum()),
            'Votes used': int(decisions.votes_used.sum()),
            'Automated (%)': float(100 * (~decisions.reviewed).mean()),
            'No usable votes': int(decisions.fallback.sum()),
            'Partially used items': int(((decisions.votes_used > 0) & (decisions.votes_used < decisions.votes_requested)).sum()),
            'Too few available': int(decisions.insufficient_votes.sum())}


def compare_pipelines(items, model, reliability, threshold, n_votes, seed=42):
    rows = []
    for name, mode, method in [('Model-only', 'model', 'majority'), ('Crowd-only', 'crowd', 'majority'),
                               ('Confidence routing + majority', 'routing', 'majority'),
                               ('Confidence routing + filtered', 'routing', 'filtered'),
                               ('Confidence routing + weighted', 'routing', 'weighted')]:
        decisions = simulate(items, model, reliability, threshold, n_votes, method, seed, mode)
        rows.append(summarize(name, decisions))
    return pd.DataFrame(rows).set_index('Pipeline')


def vote_comparison(items, model, reliability, seed=42):
    return pd.DataFrame([summarize(f'{k} votes', simulate(items, model, reliability, n_votes=k, seed=seed, mode='crowd'))
                         for k in (1, 3, 5)]).set_index('Pipeline')


def plot_tradeoff(items, model, reliability, n_votes, aggregation, seed=42, thresholds = [.35, .45, .55, .65, .75, .85]):
    rows = [summarize(f'{t:.2f}', simulate(items, model, reliability, t, n_votes, aggregation, seed)) for t in thresholds]
    points = pd.DataFrame(rows)
    model_only = summarize('model', simulate(items, model, reliability, n_votes=n_votes, seed=seed, mode='model'))
    crowd_only = summarize('crowd', simulate(items, model, reliability, n_votes=n_votes, seed=seed, mode='crowd'))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(points['Crowd judgments'], points.Accuracy, 'o-', label=f'Routing + {aggregation}')
    for t, x, y in zip(thresholds, points['Crowd judgments'], points.Accuracy):
        ax.annotate(f'{t:.2f}', (x, y), xytext=(4, 5), textcoords='offset points', fontsize=8)
    ax.scatter(model_only['Crowd judgments'], model_only['Accuracy'], marker='s', label='Model-only')
    ax.scatter(crowd_only['Crowd judgments'], crowd_only['Accuracy'], marker='^', label='Crowd-only (majority)')
    ax.set(xlabel='Crowd judgments requested', ylabel='Accuracy against expert reference', title='Validation: quality and effort')
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    return fig


def examples(decisions):
    corrected = decisions[decisions.reviewed & (decisions.model != decisions.reference) & (decisions.final == decisions.reference)]
    harmed = decisions[decisions.reviewed & (decisions.model == decisions.reference) & (decisions.final != decisions.reference)]
    confident = decisions[(decisions.model != decisions.reference)].sort_values('confidence', ascending=False)
    rows = []
    for label, frame in [('Review corrected the model', corrected), ('Review changed a correct model answer', harmed), ('Confident model mistake', confident)]:
        if len(frame):
            row = frame.iloc[0].copy()
            row['case'] = label
            rows.append(row)
        else:
            rows.append(pd.Series({'case': label + ' — none in this configuration'}))
    columns = ['case', 'text', 'model', 'confidence', 'votes', 'used_votes', 'final', 'reference', 'fallback']
    return pd.DataFrame(rows, columns=columns)


def first_example(items, model, reliability, seed=42):
    """Show both alternative labels for one validation segment."""
    decision = simulate(items.head(1), model, reliability, threshold=1.01, n_votes=3, seed=seed).iloc[0]
    return pd.DataFrame([{'Segment': decision.text, 'Model prediction': decision.model,
                          'Confidence': decision.confidence, 'Three crowd votes': decision.votes,
                          'Crowd majority': decision.final,
                          'Hybrid (threshold .55)': decision.model if decision.confidence >= .55 else decision.final,
                          'Expert reference': decision.reference}])


def test_comparison(items, model, reliability, threshold, n_votes, aggregation, seed=42):
    """Evaluate baselines and the validation-selected routing strategy once."""
    rows = []
    for name, mode, method in [('Model-only', 'model', 'majority'),
                               ('Crowd-only', 'crowd', 'majority'),
                               (f'Confidence routing + {aggregation}', 'routing', aggregation)]:
        decisions = simulate(items, model, reliability, threshold, n_votes, method, seed, mode)
        rows.append(summarize(name, decisions))
    return pd.DataFrame(rows).set_index('Pipeline')


def show_example(items, model, item_index=1, threshold=.55, n_votes=3, seed=42,
                 aggregation='majority', reliability=None):
    """Display one real item and the decisions made by the same simulation."""
    from IPython.display import display

    item = items.iloc[[item_index]]
    crowd = simulate(item, model, reliability, threshold, n_votes, aggregation, seed=seed, mode='crowd').iloc[0]
    hybrid = simulate(item, model, reliability, threshold, n_votes, aggregation, seed=seed).iloc[0]
    with pd.option_context('display.max_colwidth', None):
        display(pd.Series({'Text segment': crowd.text, 'Model prediction': crowd.model,
                       'Model confidence': f'{100 * crowd.confidence:.1f}%',
                       'Crowd votes': ', '.join(crowd.votes),
                       'Crowd decision': crowd.final if crowd.final is not None else 'Undecided (no usable votes)',
                       'Hybrid decision': hybrid.final,
                       'Expert reference': crowd.reference}, name='Decision').to_frame())


def compare_baselines(items, model, vote_counts=(1, 3, 5), seed=42,
                      aggregation='majority', reliability=None):
    """Crowd accuracy and macro-F1 use decided items; coverage is explicit."""
    _check_reliability(aggregation, reliability)
    rows = [summarize('Model-only', simulate(items, model, None, seed=seed, mode='model'))]
    for count in vote_counts:
        rows.append(summarize(f'Crowd-only ({count} vote{"s" if count != 1 else ""})',
                              simulate(items, model, reliability, n_votes=count, aggregation=aggregation, seed=seed, mode='crowd')))
    result = pd.DataFrame(rows).set_index('Pipeline')
    result['Accuracy (%)' if aggregation == 'majority' else 'Accuracy on decided (%)'] = result['Accuracy'] * 100
    accuracy = 'Accuracy (%)' if aggregation == 'majority' else 'Accuracy on decided (%)'
    return result[[accuracy, 'Macro-F1', 'Crowd judgments', 'Coverage (%)', 'Undecided']].round(3)


def run_routing(items, model, threshold=.55, n_votes=3, seed=42,
                aggregation='majority', reliability=None):
    return simulate(items, model, reliability, threshold, n_votes, aggregation, seed)


def routing_summary(decisions):
    stats = summarize('Routing', decisions)
    automatic = int((~decisions.reviewed).sum())
    return pd.Series({'Automatically labeled': f"{automatic:,} ({stats['Automated (%)']:.1f}%)",
                      'Sent to the crowd': int(decisions.reviewed.sum()),
                      'Crowd judgments requested': stats['Crowd judgments'],
                      'Model fallbacks': stats['No usable votes'],
                      'Accuracy (%)': round(stats['Accuracy'] * 100, 2),
                      'Macro-F1': round(stats['Macro-F1'], 3)}, name='Validation routing').to_frame()


def compare_aggregations(items, model, reliability, threshold=.55, n_votes=3, seed=42):
    rows = []
    for method in ('majority', 'filtered', 'weighted'):
        decisions = simulate(items, model, reliability, threshold, n_votes, method, seed)
        stats = summarize(method, decisions)
        rows.append({'Aggregation': method, 'Accuracy (%)': 100 * stats['Accuracy'],
                     'Macro-F1': stats['Macro-F1'], 'Votes requested': stats['Crowd judgments'],
                     'Votes used': stats['Votes used'], 'Model fallbacks': stats['No usable votes']})
    return pd.DataFrame(rows).set_index('Aggregation').round(3)


def plot_tradeoffs(items, model, reliability, n_votes=3,
                   aggregations=('majority', 'filtered', 'weighted'), seed=42,
                   thresholds=(.35, .45, .55, .65, .75, .85)):
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, offset in zip(aggregations, (8, -13, 0)):
        results = [summarize(str(t), simulate(items, model, reliability, t, n_votes, method, seed))
                   for t in thresholds]
        x = [r['Crowd judgments'] for r in results]
        y = [100 * r['Accuracy'] for r in results]
        line, = ax.plot(x, y, 'o-', label=f'Routing + {method}')
        for t, xi, yi in zip(thresholds, x, y):
            ax.annotate(f'{t:.2f}', (xi, yi), xytext=(4, offset), textcoords='offset points',
                        fontsize=8, color=line.get_color())
    baseline = compare_baselines(items, model, vote_counts=[n_votes], seed=seed)
    ax.scatter(0, baseline.iloc[0]['Accuracy (%)'], color='black', marker='s', s=55, label='Model-only')
    ax.scatter(int(baseline.iloc[1]['Crowd judgments']), baseline.iloc[1]['Accuracy (%)'],
               color='black', marker='^', s=65, label='Crowd-only (majority)')
    ax.set(xlabel='Crowd judgments requested', ylabel='Accuracy against expert reference (%)',
           title='Validation: quality and human effort')
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    return fig


def show_review_cases(items, model, reliability, threshold=.55, n_votes=3,
                      aggregation='majority', seed=42):
    from IPython.display import Markdown, display

    results = simulate(items, model, reliability, threshold, n_votes, aggregation, seed)
    cases = [
        ('Helpful review', results[results.reviewed & (results.model != results.reference) & (results.final == results.reference)]),
        ('Harmful review', results[results.reviewed & (results.model == results.reference) & (results.final != results.reference)]),
        ('Missed error', results[~results.reviewed & (results.model != results.reference)].sort_values('confidence', ascending=False)),
    ]
    for title, matches in cases:
        display(Markdown(f'**{title}**'))
        if matches.empty:
            print('No example available for this configuration.')
            continue
        row = matches.iloc[0]
        with pd.option_context('display.max_colwidth', None):
            display(pd.Series({'Text segment': row.text, 'Model prediction': row.model,
                           'Model confidence': f'{100 * row.confidence:.1f}%',
                           'Requested votes': ', '.join(row.votes) or 'No human review',
                           'Retained votes': ', '.join(row.used_votes) or 'None',
                           'Final label': row.final, 'Expert reference': row.reference,
                           'Model fallback': 'Yes' if row.fallback else 'No'}, name='Decision').to_frame())


def final_comparison(items, model, reliability, threshold=.55, n_votes=3,
                     aggregation='majority', seed=42):
    result = test_comparison(items, model, reliability, threshold, n_votes, aggregation, seed).copy()
    result['Accuracy (%)'] = result['Accuracy'] * 100
    return result[['Accuracy (%)', 'Macro-F1', 'Crowd judgments', 'Automated (%)']].round(3)
