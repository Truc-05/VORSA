"""Question-grouped replay of matched-budget calibration to an unseen roster."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import random

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import (
    chain_evidence, fitted_context, logistic, trajectory_design, weighted_round_design,
)
from experiments.e37_eaai_suite import suite, trajectory_arrays

BUDGETS = (0, 8, 32)
N_FOLDS = 3
SEED = 2026
MODELS = ('pier', 'round_counts', 'trajectory_logistic', 'trajectory_boost', 'competence_weighted')


def balanced_groups(debates):
    inventory = defaultdict(set)
    for d in debates:
        inventory[d['bench']].add(d['group'])
    rng = random.Random(SEED)
    fold = {}
    for groups in inventory.values():
        shuffled = sorted(groups)
        rng.shuffle(shuffled)
        fold.update((key, i % N_FOLDS) for i, key in enumerate(shuffled))
    return fold


def calibration_order(debates, eligible, roster, fold):
    by_benchmark = defaultdict(set)
    for i in eligible:
        d = debates[i]
        by_benchmark[d['bench']].add(d['group'])
    rng = random.Random(f'{SEED}|{roster}|{fold}')
    pools = [sorted(groups) for _, groups in sorted(by_benchmark.items())]
    for pool in pools:
        rng.shuffle(pool)
    return [pool[i] for i in range(max(map(len, pools))) for pool in pools if i < len(pool)]


def fit_fold(debates, rows, paths, features, labels, owner, train, test):
    weights, _, context, baseline_x = fitted_context(debates, owner, paths, features, train)
    base = logistic().fit(baseline_x[train], labels[train]).decision_function(baseline_x[test])
    path, _, timing = chain_evidence(paths, weights, train, test, labels, features[:, 0])
    design = trajectory_design(paths, weights, features, context)
    weighted = weighted_round_design(paths, weights, features, context)
    boost = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=2, random_state=42)
    scores = [base + path, base + timing,
              logistic().fit(design[train], labels[train]).decision_function(design[test]),
              boost.fit(design[train], labels[train]).decision_function(design[test]),
              logistic().fit(weighted[train], labels[train]).decision_function(weighted[test])]
    return dict(zip(MODELS, scores, strict=True))


def outcomes(rows, paths, features, labels, owner, test, scores):
    local = defaultdict(list)
    for j, i in enumerate(test):
        local[owner[i]].append(j)
    top1, pairs = {}, {}
    for debate, entries in local.items():
        ranks = {name: max(entries, key=lambda j: (values[j], features[test[j], 0], str(rows[test[j]]['hypothesis'])))
                 for name, values in scores.items()}
        top1[debate] = {name: int(labels[test[j]]) for name, j in ranks.items()}
        for a, b in combinations(entries, 2):
            ia, ib = test[a], test[b]
            if labels[ia] == labels[ib] or features[ia, 0] != features[ib, 0]:
                continue
            good, bad = (a, b) if labels[ia] else (b, a)
            same_counts = np.array_equal((paths[ia] == 1).sum(axis=1), (paths[ib] == 1).sum(axis=1))
            pairs[(debate, test[good], test[bad])] = (
                same_counts, {name: float((1 + np.sign(v[good] - v[bad])) / 2) for name, v in scores.items()}
            )
    return top1, pairs


def summarize(debates, top1, pairs, zero, draws):
    groups = [debates[i]['group'] for i in top1]
    result = {'debates': len(top1), 'questions': len(set(groups)),
              'top1': {name: intervals(groups, [v[name] for v in top1.values()], draws) for name in MODELS},
              'pier_top1_minus': {m: intervals(groups, [v['pier'] - v[m] for v in top1.values()], draws)
                                  for m in MODELS if m != 'pier'}}
    for name, subset in (('same_total', pairs), ('same_round_counts', {k: v for k, v in pairs.items() if v[0]})):
        if not subset:
            result[name] = {'pairs': 0, 'questions': 0, 'status': 'not estimable'}
            continue
        pair_groups = [debates[k[0]]['group'] for k in subset]
        result[name] = {'pairs': len(subset), 'questions': len(set(pair_groups)),
                        'concordance': {m: intervals(pair_groups, [v[1][m] for v in subset.values()], draws)
                                        for m in MODELS},
                        'pier_minus': {m: intervals(pair_groups, [v[1]['pier'] - v[1][m] for v in subset.values()], draws)
                                       for m in MODELS if m != 'pier'},
                        'change_from_zero_labels': {
                            m: intervals(pair_groups, [v[1][m] - zero[k][1][m] for k, v in subset.items()], draws)
                            for m in MODELS}}
    return result


def run(args):
    debates = suite()
    rows = candidate_rows(debates)
    paths, features, labels, owner = trajectory_arrays(debates, rows)
    groups = np.array([d['group'] for d in debates])
    rosters = np.array([d['config'] for d in debates])
    fold_map = balanced_groups(debates)
    ids = np.array([fold_map[g] for g in groups])
    report = {'scope': 'exploratory replay on existing archive', 'seed': SEED,
              'budget_unit': 'distinct target-roster questions, with all available transcripts',
              'question_folds': N_FOLDS, 'folds': [], 'budgets': {}}
    reference_pairs = None
    for budget in BUDGETS:
        top1, pairs = {}, {}
        for fold in range(N_FOLDS):
            for roster in sorted(set(rosters)):
                test = np.flatnonzero((ids == fold)[owner] & (rosters == roster)[owner])
                eligible = np.flatnonzero((ids != fold) & (rosters == roster))
                choices = calibration_order(debates, eligible, roster, fold)[:budget]
                included = (rosters != roster) | np.isin(groups, choices)
                train = np.flatnonzero(((ids != fold) & included)[owner])
                if set(groups[owner[train]]) & set(groups[owner[test]]) or len(choices) != budget:
                    raise ValueError('Question split or calibration budget is invalid')
                scores = fit_fold(debates, rows, paths, features, labels, owner, train, test)
                observed, matched = outcomes(rows, paths, features, labels, owner, test, scores)
                top1.update(observed)
                pairs.update(matched)
                report['folds'].append({'budget': budget, 'roster': roster, 'fold': fold,
                                        'calibration_questions': choices,
                                        'test_debates': len(observed)})
            print(f'Budget {budget}: fold {fold+1}/{N_FOLDS} complete', flush=True)
        if len(top1) != len(debates):
            raise ValueError('Test folds do not cover the full archive')
        if reference_pairs is None:
            reference_pairs = pairs
        if pairs.keys() != reference_pairs.keys():
            raise ValueError('Calibration budget changed the matched evaluation population')
        report['budgets'][str(budget)] = summarize(debates, top1, pairs, reference_pairs, args.draws)
        write_json(args.out, report)
    print(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/tables/e49_roster_calibration.json'))
    parser.add_argument('--draws', type=int, default=4000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    with threadpool_limits(limits=1):
        run(args)


if __name__ == '__main__':
    main()
