"""Offline checks of provenance on the seven-benchmark archive and strict parser."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.e33_provenance_audit import bootstrap_coefficients, candidate_rows
from experiments.e34_collective_reliability import write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import (
    fit_chain, fitted_context, forward_distribution, next_states, score,
)
from experiments.e37_eaai_suite import suite, trajectory_arrays

MODELS = ('pier_timing', 'competence_weighted_trajectory', 'competence_plus_retention',
          'trajectory_logistic', 'trajectory_boost', 'pier')


def categorical_support(debates, features, labels, mapping, draws):
    support, origin = features[:, :2].T
    totals = np.unique(support)
    # The intercept absorbs the smallest support level.
    design = np.column_stack((origin, support[:, None] == totals[1:]))
    return {'levels': totals.tolist(), **bootstrap_coefficients(
        design, labels, [debates[i]['group'] for i in mapping], draws)}


def retention_identity(debates, paths, features, labels, mapping):
    """Check all state transitions of fitted models at equal competence and no missing answers."""
    indices = np.arange(len(paths))
    weights, mean, _, _ = fitted_context(debates, mapping, paths, features, indices)
    models = fit_chain(paths, weights, labels, indices)
    checks, error = 0, 0.
    for n in (3, 5):
        mask = np.ones((3, n), dtype=bool)
        states = next_states(mask[0]).astype(int)
        counts = states.sum(axis=1)
        k = states @ states.T
        for model in models:
            _, transitions = forward_distribution(mask, np.full(n, mean), model)
            for matrix in transitions[1:]:
                for previous in range(n + 1):
                    for current in range(n + 1):
                        cells = (counts[:, None] == previous) & (counts[None, :] == current)
                        x, y = k[cells], matrix[cells]
                        if np.ptp(x):
                            low, high = x.argmin(), x.argmax()
                            slope = (y[high] - y[low]) / (x[high] - x[low])
                        else:
                            slope = 0.
                        error = max(error, float(np.max(np.abs(y - y[0] - slope * (x - x[0])))))
                        checks += len(y)
    if error > 1e-10:
        raise ValueError(f'Fitted transition matrices violate the retention identity: {error}')
    return {'transition_entries_checked': checks, 'maximum_residual': error,
            'scope': 'both class fits, 3 and 5 slots, complete 3-round histories, equal competence'}


def ranking_summary(debates, pairs, decisions, draws):
    pair_results = {}
    for name, selected in (
        ('all_equal_support', pairs),
        ('identical_round_counts', [r for r in pairs if r['identical_round_counts']]),
        ('different_round_counts', [r for r in pairs if not r['identical_round_counts']]),
    ):
        groups = [debates[row['di']]['group'] for row in selected]
        values = {model: np.array([row['scores'][model] for row in selected]) for model in MODELS}
        pair_results[name] = {
            'pairs': len(selected), 'questions': len(set(groups)),
            'concordance': {model: intervals(groups, values[model], draws) for model in MODELS},
            'pier_minus': {model: intervals(groups, values['pier'] - values[model], draws)
                           for model in MODELS if model != 'pier'},
            'net_points_over_round_counts': float((values['pier'] - values['pier_timing']).sum()),
        }
    total = pair_results['all_equal_support']['net_points_over_round_counts']
    same = pair_results['identical_round_counts']['net_points_over_round_counts']
    def contrast(ids):
        a = np.array([decisions[i]['pier'] for i in ids], dtype=int)
        b = np.array([decisions[i]['trajectory_boost'] for i in ids], dtype=int)
        return {'debates': len(ids), 'pier_correct': int(a.sum()), 'boosting_correct': int(b.sum()),
                'pier_only_correct': int(sum((a == 1) & (b == 0))),
                'boosting_only_correct': int(sum((a == 0) & (b == 1))),
                'pier_minus_boosting': intervals([debates[i]['group'] for i in ids], a - b, draws)}

    commonsense = [i for i, d in enumerate(debates) if d['bench'] == 'commonsenseqa']
    remaining = [i for i, d in enumerate(debates) if d['bench'] != 'commonsenseqa']
    openings = {}
    for i in commonsense:
        start = sum(debates[i]['labels'][0].values())
        openings.setdefault('none' if start == 0 else 'one' if start == 1 else 'two_or_more', []).append(i)
    cqa = {'commonsenseqa': contrast(commonsense), 'remaining_six_benchmarks': contrast(remaining),
           'commonsenseqa_by_correct_opening_votes': {key: contrast(ids) for key, ids in sorted(openings.items())}}
    return {'matched_pairs': pair_results, 'share_of_net_gain_from_identical': same / total if total else None,
            'top1_pier_vs_boosting': cqa}



def analyze(policy, draws, coefficient_draws):
    debates = suite(policy)
    rows = candidate_rows(debates)
    paths, features, labels, mapping = trajectory_arrays(debates, rows)
    pairs, decisions, logits = [], {}, {}

    def collect(di, positive, negative, identical, scores):
        pairs.append({'di': di, 'correct_candidate': positive, 'incorrect_candidate': negative,
                      'identical_round_counts': identical, 'scores': {model: scores[model] for model in MODELS}})

    categorical = categorical_support(debates, features, labels, mapping, coefficient_draws)
    identity = retention_identity(debates, paths, features, labels, mapping) if policy == 'archive' else None
    benchmark = score(debates, rows, paths, features, labels, mapping, 'leave_benchmark_out', draws,
                      retention_control=True, collect_pairs=collect, collect_decisions=decisions.__setitem__,
                      collect_logits=logits.__setitem__)
    assert len(decisions) == len(debates) and len(pairs) == benchmark['matched_pairs']
    summary = ranking_summary(debates, pairs, decisions, draws)
    identical = [row for row in pairs if row['identical_round_counts']]
    same_debates = {row['di'] for row in identical}
    ties_at_top = []
    for row in identical:
        di = row['di']
        scores = {key: value['pier_timing'] for key, value in logits[di].items()}
        best = max(scores.values())
        if all(np.isclose(scores[row[key]], best, rtol=0, atol=1e-12)
               for key in ('correct_candidate', 'incorrect_candidate')):
            ties_at_top.append(row)
    summary['identical_pair_structure'] = {
        'pairs': len(identical),
        'questions': len({debates[di]['group'] for di in same_debates}),
        'debates': len(same_debates),
        'pairs_by_roster_size': dict(Counter(len(debates[row['di']]['agents']) for row in identical)),
        'pairs_tied_at_highest_round_count_score': len(ties_at_top),
        'debates_with_pair_tied_at_highest_round_count_score': len({row['di'] for row in ties_at_top}),
    }
    for row in pairs:
        debate = debates[row.pop('di')]
        row.update({key: debate[key] for key in ('bench', 'config', 'qid', 'seed_file', 'group')})
    return categorical, identity, benchmark, summary, pairs, debates


def legacy_gsm8k_audit():
    """Join the two retired extinction analyses on the original seed and question."""
    from experiments.e2_mechanism_influence import extinction_event
    from experiments.e4a_extinction_anatomy import anatomy, read_jsonl

    by_rule = {'logged': {}, 'recovered_uncensored': {}}
    for seed_path in sorted(Path('data/debate_logs').glob('gsm8k_seed*.jsonl')):
        for row in read_jsonl(str(seed_path)):
            key = (seed_path.name, row['question_id'])
            logged = anatomy(row, 'gsm8k')
            recovered = extinction_event(row, 'gsm8k')
            if logged:
                by_rule['logged'][key] = logged['death_by_adoption']
            if recovered:
                by_rule['recovered_uncensored'][key] = bool(recovered['label'])
    logged, recovered = by_rule.values()
    if not logged or not recovered:
        raise ValueError('Expected original GSM8K debate seeds with extinction records.')
    matches = {rule: {key for key, label in values.items() if label} for rule, values in by_rule.items()}
    return {
        'events': {rule: len(values) for rule, values in by_rule.items()},
        'matched': {rule: len(keys) for rule, keys in matches.items()},
        'shared_events': len(logged.keys() & recovered.keys()),
        'shared_matches': len(matches['logged'] & matches['recovered_uncensored']),
        'recovered_only_matches': sorted(matches['recovered_uncensored'] - matches['logged']),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--policy', choices=('archive', 'strict-options'))
    mode.add_argument('--legacy-gsm8k', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=4000)
    parser.add_argument('--coefficient-draws', type=int, default=1000)
    args = parser.parse_args()
    if args.legacy_gsm8k:
        write_json(args.out, legacy_gsm8k_audit())
        return
    if min(args.draws, args.coefficient_draws) < 1:
        parser.error('Draw counts must be positive.')
    categorical, identity, benchmark, summary, pairs, debates = analyze(
        args.policy, args.draws, args.coefficient_draws)
    write_json(args.out, {'policy': args.policy, 'paired_draws': args.draws,
                         'coefficient_draws': args.coefficient_draws, 'debates': len(debates),
                         'by_benchmark_counts': dict(Counter(d['bench'] for d in debates)),
                         'categorical_support': categorical, 'retention_identity': identity,
                         'leave_benchmark_out': benchmark, **summary, 'pairs': pairs})
    print(f'{args.policy}: wrote {len(pairs)} scored pairs to {args.out}')


if __name__ == '__main__':
    main()
