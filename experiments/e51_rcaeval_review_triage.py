"""Evaluate fixed-budget review triage on delayed-metrics RCAEval RE2."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments import e41_rcaeval_multisource as re2
from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import fingerprint, read_json, run_lock
from experiments.e36_conditional_provenance import chain_evidence, fitted_context
from experiments.e37_eaai_suite import suite, trajectory_arrays
from experiments.e38_rcaeval import put_frozen
from experiments.e43_rcaeval_shortlist_rerank import DESTINATION, MODE

OUTPUT = Path('results/rcaeval/re2-incomplete/review-triage')
TELEMETRY = ('metrics_strength', 'metrics_relative_gap', 'logs_anchor_rank', 'traces_anchor_rank')
VOTES = tuple(f'round{r}_{feature}' for r in range(3)
              for feature in ('anchor_votes', 'largest_rival_votes', 'valid_votes', 'disagreeing_pairs'))
PROVENANCE = ('pier_anchor_path', 'pier_top_rival_path')
MODELS = {
    'telemetry': TELEMETRY,
    'telemetry_disagreement': TELEMETRY + VOTES,
    'telemetry_disagreement_pier': TELEMETRY + VOTES + PROVENANCE,
}
INFERENCE_FIELDS = ('model', 'settings', 'window_seconds')
PRIMARY = 'telemetry_disagreement_pier'
BASELINES = ('metrics_margin', 'telemetry', 'telemetry_disagreement')
PROTOCOL = {
    'version': 1,
    'condition': 'delayed-metrics',
    'stage': 'debate',
    'candidate_pool': 'frozen metrics Top-3',
    'automatic_decision': 'first service in frozen metrics ordering',
    'review_budget': [1, 5],
    'review_count': 'floor(n / 5)',
    'tie_breaker': 'ascending opaque case ID',
    'fit_split': 'dev',
    'eval_split': 'eval',
    'fit': {'estimator': 'standardized L2 logistic regression', 'C': 1.0},
    'pier_features': 'conditional path log-likelihood ratio trained on the seven-benchmark archive',
    'unobserved_path': 'neutral log-likelihood ratio (zero)',
    'primary_metric': 'unreviewed wrong diagnoses divided by all incidents',
    'primary_comparator': 'telemetry_disagreement',
    'bootstrap': {'unit': 'fault-service group', 'stratified_by': 'system', 'draws': 4000, 'seed': 51},
}


def load_split(directory, split):
    plan = read_json(directory / f'{split}-plan.json')
    refs = read_json(directory / f'{split}-labels.json')
    if (plan.get('split'), plan.get('condition'), plan.get('mode')) != (split, PROTOCOL['condition'], MODE):
        raise ValueError('Use the frozen delayed-metrics Top-3 plan for the selected split.')
    if refs['plan_sha256'] != fingerprint(plan):
        raise ValueError('Plan and incident records must match.')
    return plan, refs['cases']


def load_study(directory):
    design = read_json(directory / 'design.json')
    if design.get('mode') != MODE or design.get('shortlist_size') != 3:
        raise ValueError('Provide the frozen e43 Top-3 design.')
    return fingerprint(design)


def cases(directory, split, plan, refs):
    study = load_study(directory)
    if plan['design_sha256'] != study:
        raise ValueError('The shortlist plan must match the frozen e43 design.')
    outputs = dict(re2.load_outputs(directory, split, PROTOCOL['stage'], plan))
    if len(outputs) != len(plan['cases']) or set(outputs) != set(refs):
        raise ValueError('Plan, labels and completed debate cases must contain the same unique IDs.')
    rows = []
    for case in sorted(plan['cases'], key=lambda item: item['id']):
        cid = case['id']
        ref = refs[cid]
        pool = tuple(ref['metrics_shortlist'])
        metrics = ref['signals']['metrics']
        expected = tuple(sorted(metrics, key=lambda alias: (-metrics[alias], alias))[:3])
        if not pool or pool != expected or len(pool) != len(set(pool)) or sorted(pool) != case['candidate_pool']:
            raise ValueError(f'{cid}: metrics ordering and frozen shortlist do not match.')
        saved = outputs[cid]
        buckets = [{slot: turn[slot]['answer'] for slot in re2.SLOTS} for turn in saved]
        if any(answer is not None and answer not in pool for turn in buckets for answer in turn.values()):
            raise ValueError(f'{cid}: response is outside the frozen candidate pool.')
        rows.append({'id': cid, 'group': ref['group'], 'system': ref['system'], 'pool': pool,
                     'signals': ref['signals'], 'buckets': buckets,
                     'calls': sum(map(len, saved))})
    return rows


def archive_paths(archive, incidents):
    # RE2 correctness labels are never used in the transferred VORSA path score.
    targets = [
        {'config': 'RE2-single-backbone', 'bench': 'rcaeval-re2', 'agents': re2.SLOTS,
         'buckets': row['buckets'], 'labels': [dict.fromkeys(re2.SLOTS, False) for _ in row['buckets']]}
        for row in incidents
    ]
    combined = archive + targets
    candidates = candidate_rows(combined)
    paths, features, labels, row_debate = trajectory_arrays(combined, candidates)
    train = np.flatnonzero(row_debate < len(archive))
    test = np.flatnonzero(row_debate >= len(archive))
    output = [{} for _ in incidents]
    if not len(test):
        return output
    weights, _, _, _ = fitted_context(combined, row_debate, paths, features, train)
    conditional, _, _ = chain_evidence(paths, weights, train, test, labels, features[:, 0])
    for i, value in zip(test, conditional, strict=True):
        output[row_debate[i] - len(archive)][candidates[i]['hypothesis']] = float(value)
    return output


def features(row, path_scores):
    anchor, *rivals = row['pool']
    metrics = row['signals']['metrics']
    first = metrics[anchor]
    second = metrics[rivals[0]] if rivals else 0.
    gap = (first - second) / max(abs(first), abs(second), 1e-9)
    values = [np.log1p(abs(first)), gap]
    for source in ('logs', 'traces'):
        signal = row['signals'][source]
        values.append((1 + sum(value > signal[anchor] for value in signal.values())) ** -1
                      if anchor in signal else 0.)
    for turn in row['buckets']:
        votes = Counter(answer for answer in turn.values() if answer is not None)
        valid = votes.total()
        disagreement = (valid**2 - sum(n**2 for n in votes.values())) // 2
        values.extend([votes[anchor], max((votes[rival] for rival in rivals), default=0), valid, disagreement])
    values.extend([path_scores.get(anchor, 0.),
                   max((path_scores.get(rival, 0.) for rival in rivals), default=0.)])
    return values


def matrices(archive, rows):
    paths = archive_paths(archive, rows)
    matrix = np.array([features(row, path) for row, path in zip(rows, paths, strict=True)])
    if not np.isfinite(matrix).all():
        raise ValueError('The features must be finite.')
    return matrix


def targets(rows, refs):
    return np.array([row['pool'][0] != refs[row['id']]['gold'] for row in rows], dtype=int)


def fit_models(matrix, wrong):
    if len(set(wrong)) != 2:
        raise ValueError('Development needs both correct and wrong metrics decisions.')
    fits = {}
    for name, columns in MODELS.items():
        values = matrix[:, :len(columns)]
        scale = StandardScaler().fit(values)
        model = LogisticRegression(C=PROTOCOL['fit']['C'], max_iter=1000).fit(scale.transform(values), wrong)
        fits[name] = {'features': list(columns), 'center': scale.mean_.tolist(), 'scale': scale.scale_.tolist(),
                      'weights': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0])}
    return fits


def risk_scores(matrix, fits):
    results = {'metrics_margin': -matrix[:, TELEMETRY.index('metrics_relative_gap')]}
    for name, cols in MODELS.items():
        fit = fits[name]
        if fit['features'] != list(cols):
            raise ValueError(f'{name}: frozen features do not match the implementation.')
        values = matrix[:, :len(cols)]
        results[name] = ((values - fit['center']) / fit['scale']) @ fit['weights'] + fit['intercept']
    return results


def reviewed(scores, ids, selection):
    """Assign the same integer review budget within every paired resample."""
    slots = len(selection) * PROTOCOL['review_budget'][0] // PROTOCOL['review_budget'][1]
    order = np.lexsort((ids[selection], -scores[selection]))
    return selection[order[:slots]]


def assess(rows, wrong, scores, draws):
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError('All triage scores must be finite.')
    ids = np.array([row['id'] for row in rows])
    sample = np.arange(len(rows))
    alerts = {name: reviewed(values, ids, sample) for name, values in scores.items()}
    results = {}
    for name, selected in alerts.items():
        flagged_wrong = int(wrong[selected].sum())
        left = int(wrong.sum()) - flagged_wrong
        results[name] = {'reviewed': len(selected), 'wrong_sent_to_review': flagged_wrong,
                         'correct_sent_to_review': len(selected) - flagged_wrong,
                         'wrong_left_unreviewed': left,
                         'wrong_left_per_100_incidents': 100 * left / len(rows),
                         'error_rate_among_automated': left / (len(rows) - len(selected))}

    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        groups[row['system']][row['group']].append(i)
    unique_groups = {row['group'] for row in rows}
    if len(unique_groups) != sum(map(len, groups.values())):
        raise ValueError('Each fault-service group must belong to one system.')
    if len(unique_groups) < 2:
        raise ValueError('Paired intervals require at least two incident groups.')
    strata = [list(blocks.values()) for _, blocks in sorted(groups.items())]
    rng = np.random.default_rng(PROTOCOL['bootstrap']['seed'])
    distribution = {name: np.empty(draws) for name in BASELINES}
    for draw in range(draws):
        repeated = np.concatenate([blocks[g] for blocks in strata
                                   for g in rng.integers(len(blocks), size=len(blocks))])
        caught = {name: wrong[reviewed(values, ids, repeated)].sum() for name, values in scores.items()}
        for name in BASELINES:
            distribution[name][draw] = 100 * (caught[PRIMARY] - caught[name]) / len(repeated)
    paired = {}
    for name in BASELINES:
        count = results[name]['wrong_left_unreviewed'] - results[PRIMARY]['wrong_left_unreviewed']
        paired[name] = {'fewer_wrong_left_unreviewed': count,
                        'fewer_per_100_incidents': 100 * count / len(rows),
                        'ci95_per_100_incidents': np.quantile(distribution[name], [.025, .975]).tolist()}
    return results, paired, alerts


def digest_observations(rows):
    return fingerprint([{key: row[key] for key in ('id', 'group', 'system', 'pool', 'signals', 'buckets')}
                        for row in rows])


def fit(args):
    study = load_study(args.directory)
    plan, refs = load_split(args.directory, 'dev')
    rows = cases(args.directory, 'dev', plan, refs)
    archive = suite()
    matrix = matrices(archive, rows)
    wrong = targets(rows, refs)
    state = {'protocol': PROTOCOL, 'study_sha256': study, 'archive_sha256': fingerprint(archive),
             'development_plan_sha256': fingerprint(plan), 'development_observations': digest_observations(rows),
             'development_labels_sha256': fingerprint(refs),
             'inference_settings': {key: plan[key] for key in INFERENCE_FIELDS},
             'development_ids': [row['id'] for row in rows],
             'development_groups': sorted({row['group'] for row in rows}),
             'models': fit_models(matrix, wrong)}
    with run_lock(args.out):
        put_frozen(args.out / 'frozen.json', state)
    print(f'Frozen triage fits on {len(rows)} development incidents: {args.out / "frozen.json"}')


def evaluate(args):
    state = read_json(args.out / 'frozen.json')
    study = load_study(args.directory)
    if state['protocol'] != PROTOCOL or state['study_sha256'] != study:
        raise ValueError('Use the frozen protocol and shortlist design from development.')
    plan, refs = load_split(args.directory, 'eval')
    if {key: plan[key] for key in INFERENCE_FIELDS} != state['inference_settings']:
        raise ValueError('Holdout inference settings must match the frozen development settings.')
    rows = cases(args.directory, 'eval', plan, refs)
    if set(state['development_ids']) & {row['id'] for row in rows} or (
        set(state['development_groups']) & {row['group'] for row in rows}
    ):
        raise ValueError('Holdout cases and fault-service groups must be disjoint from development.')
    archive = suite()
    if fingerprint(archive) != state['archive_sha256']:
        raise ValueError('The seven-benchmark archive differs from the one used to freeze the models.')
    scores = risk_scores(matrices(archive, rows), state['models'])
    wrong = targets(rows, refs)
    results, paired, alerts = assess(rows, wrong, scores, PROTOCOL['bootstrap']['draws'])
    selected = {name: set(indices) for name, indices in alerts.items()}
    n = len(rows)
    calls = sum(row['calls'] for row in rows)
    covered = sum(refs[row['id']]['gold'] in row['pool'] for row in rows)
    report = {
        'protocol': PROTOCOL, 'frozen_sha256': fingerprint(state), 'eval_plan_sha256': fingerprint(plan),
        'eval_labels_sha256': fingerprint(refs), 'eval_observations': digest_observations(rows),
        'incidents': n, 'groups': len({row['group'] for row in rows}),
        'system_counts': dict(Counter(row['system'] for row in rows)),
        'metrics_top1_correct': n - int(wrong.sum()),
        'shortlist_contains_gold': covered, 'shortlist_recall': covered / n,
        'debate_calls_per_incident': calls / n,
        'baseline_and_provenance': results, 'paired_reductions': paired,
        'primary_ci_excludes_zero_in_favor_of_pier': paired[PROTOCOL['primary_comparator']]['ci95_per_100_incidents'][0] > 0,
        'all_baseline_intervals_favor_pier': all(v['ci95_per_100_incidents'][0] > 0 for v in paired.values()),
        'per_incident': [
            {'id': row['id'], 'group': row['group'], 'system': row['system'], 'metrics_top1': row['pool'][0],
             'metrics_top1_wrong': bool(wrong[i]), 'shortlist_contains_gold': refs[row['id']]['gold'] in row['pool'],
             'scores': {name: float(values[i]) for name, values in scores.items()},
             'reviewed': {name: i in indices for name, indices in selected.items()}}
            for i, row in enumerate(rows)
        ],
    }
    path = args.out / 'eval-report.json'
    with run_lock(args.out):
        put_frozen(path, report)
    for name, values in results.items():
        print(f"{name}: reviewed {values['reviewed']}/{n}; wrong left {values['wrong_left_unreviewed']}")
    comparison = paired[PROTOCOL['primary_comparator']]
    lo, hi = comparison['ci95_per_100_incidents']
    print(f"Primary VORSA contrast: {comparison['fewer_wrong_left_unreviewed']:+d} unreviewed errors prevented "
          f"(95% CI per 100 incidents: [{lo:+.2f}, {hi:+.2f}]). Report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, operation in [('fit', fit), ('evaluate', evaluate)]:
        command = commands.add_parser(name)
        command.add_argument('--directory', type=Path, default=DESTINATION)
        command.add_argument('--out', type=Path, default=OUTPUT)
        command.set_defaults(operation=operation)
    args = parser.parse_args()
    args.operation(args)


if __name__ == '__main__':
    main()
