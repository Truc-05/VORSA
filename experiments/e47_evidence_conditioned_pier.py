"""Evidence-conditioned trajectory likelihood on the frozen SWE file shortlists."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.e34_collective_reliability import fingerprint, read_json, write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import chain_evidence, context_weights, logistic, trajectory
from experiments.e45_swe_shortlist_pier import OUTPUT
from experiments.e46_evidence_conditioned_probe import load_replay

BASE = 'evidence_support_logistic'
ABLATION = 'evidence_support_plus_unconditioned_path'
CONDITIONED = 'evidence_conditioned_pier'
FEATURES = ('symbols', 'bm25', 'imports')


def load_split(directory, split, retrieval_path):
    plan = read_json(directory / f'{split}-plan.json')
    retrieval = read_json(retrieval_path)
    if plan['retrieval_sha256'] != fingerprint(retrieval) or retrieval['split'] != split:
        raise ValueError('Use the exact retrieval report from preparation for this split')
    digest, cases, debates = load_replay(directory, split)
    available = {c['id']: c['files'] for c in plan['cases']}
    prior = {r['issue']: r for r in retrieval['cases']}
    records = []
    for issue_idx, (case, debate) in enumerate(zip(cases, debates, strict=True)):
        retrieved = prior[case['issue']]['top5']
        aliases = available[case['case']]
        if [aliases[a] for a in case['pool']] != retrieved['symbols']:
            raise ValueError(f'Retrieval positions differ from the frozen shortlist for {case["issue"]}')
        ranks = {key: {name: 1 / position for position, name in enumerate(retrieved[key], 1)}
                 for key in FEATURES}
        for candidate in case['pool']:
            name = aliases[candidate]
            records.append({
                'issue_idx': issue_idx,
                'id': case['case'],
                'repo': case['repo'],
                'candidate': candidate,
                'evidence': [ranks[key].get(name, 0.) for key in FEATURES],
                'trajectory': trajectory(debate, candidate),
                'correct': int(candidate in case['gold']),
            })
    return {'plan_sha256': digest, 'protocol_sha256': plan['protocol_sha256'], 'cases': cases,
            'debates': debates, 'records': records}


def materialize(development, evaluation=None):
    records = development['records']
    cases = development['cases']
    debates = development['debates']
    offset = len(records)
    if evaluation is not None:
        if development['protocol_sha256'] != evaluation['protocol_sha256']:
            raise ValueError('Train and test must share the same frozen debate and retrieval settings')
        if {r['repo'] for r in cases} & {r['repo'] for r in evaluation['cases']}:
            raise ValueError('Training and evaluation repositories must be disjoint')
        if {r['issue'] for r in cases} & {r['issue'] for r in evaluation['cases']}:
            raise ValueError('Training and evaluation issues must be disjoint')
        records = records + [{**r, 'issue_idx': len(cases) + r['issue_idx']} for r in evaluation['records']]
        cases = cases + evaluation['cases']
        debates = debates + evaluation['debates']
        folds = [('separate_repository_holdout', np.arange(offset), np.arange(offset, len(records)))]
    else:
        repos = np.array([r['repo'] for r in records])
        if len(set(repos)) < 2:
            raise ValueError('Development replay needs at least two repositories')
        folds = [(repo, np.flatnonzero(repos != repo), np.flatnonzero(repos == repo))
                 for repo in sorted(set(repos))]
    return records, cases, debates, folds


def score_folds(records, debates, folds):
    paths = np.stack([r['trajectory'] for r in records])
    y = np.array([r['correct'] for r in records])
    evidence = np.array([r['evidence'] for r in records])
    support = (paths == 1).sum(axis=(1, 2))
    mask = (paths >= 0).reshape(len(y), -1)
    saturated = (support == 0) | (support == mask.sum(axis=1))
    issue = np.array([r['issue_idx'] for r in records])
    base_x = np.column_stack((evidence, support, mask))
    boost_x = np.column_stack((base_x, paths.reshape(len(y), -1)))
    names = ('evidence_logistic', BASE, 'evidence_trajectory_boost', ABLATION, CONDITIONED)
    fitted, diagnostics = {}, []
    for setting, train, test in folds:
        if set(y[train]) != {0, 1} or set(issue[train]) & set(issue[test]):
            raise ValueError(f'Fold {setting} needs both training labels and disjoint issues')
        by_slot, mean = (
            context_weights(debates, np.unique(issue[train]))
            if (paths[train, 0, :] >= 0).any() else ({}, .5)
        )
        weights = [np.array([by_slot.get((debates[i]['config'], slot), mean) for slot in debates[i]['agents']])
                   for i in issue]
        base = logistic().fit(base_x[train], y[train]).decision_function(base_x[test])
        engineering = logistic().fit(evidence[train], y[train]).decision_function(evidence[test])
        boost = HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=3, min_samples_leaf=5,
                                               l2_regularization=1., early_stopping=False, random_state=2026)
        boosting = boost.fit(boost_x[train], y[train]).decision_function(boost_x[test])
        unconditioned, _, _ = chain_evidence(paths, weights, train, test, y, support)
        conditioned, _, _ = chain_evidence(paths, weights, train, test, y, support, evidence=evidence)
        # A fixed observation mask has only one path at either extreme of support.
        for residual in (unconditioned, conditioned):
            residual[saturated[test]] = 0.
        for i, a, b, c, d, e in zip(test, engineering, base, boosting, unconditioned, conditioned, strict=True):
            row = records[i]
            fitted[(row['id'], row['candidate'])] = {
                'scores': {key: float(value) for key, value in zip(names, (a, b, c, b+d, b+e), strict=True)},
                'unconditioned_path_llr': float(d), 'conditioned_path_llr': float(e),
            }
        diagnostics.append({
            'fold': str(setting), 'training_issues': len(set(issue[train])),
            'test_issues': len(set(issue[test])), 'training_positive_candidates': int(y[train].sum()),
            'training_positive_informative_paths': int((~saturated[train] & (y[train] == 1)).sum()),
            'test_varying_paths': int(np.count_nonzero(~saturated[test])),
        })
    return fitted, diagnostics


def evaluate(fitted, cases, records, draws):
    by_key = {(r['id'], r['candidate']): r for r in records}
    ranked = []
    pair_groups, same_support = [], {BASE: [], CONDITIONED: []}
    for case in cases:
        cid, pool = case['case'], case['pool']
        if (cid, pool[0]) not in fitted:
            continue
        gold = set(case['gold'])
        candidates = {a: fitted[(cid, a)] for a in pool}
        priorities = {a: i for i, a in enumerate(pool)}
        rankings = dict(case['rankings'])
        for method in candidates[pool[0]]['scores']:
            rankings[method] = sorted(pool, key=lambda a: (-candidates[a]['scores'][method], priorities[a]))
        for positive in sorted(gold):
            for negative in sorted(set(pool) - gold):
                p, n = by_key[(cid, positive)], by_key[(cid, negative)]
                if int((p['trajectory'] == 1).sum()) != int((n['trajectory'] == 1).sum()):
                    continue
                pair_groups.append(cid)
                for method, concordance in same_support.items():
                    delta = candidates[positive]['scores'][method] - candidates[negative]['scores'][method]
                    concordance.append(float((1 + np.sign(delta)) / 2))
        ranked.append({'issue': case['issue'], 'repo': case['repo'], 'case': cid, 'gold': case['gold'],
                       'rankings': rankings, 'candidates': candidates})
    if not ranked:
        raise ValueError('No held-out issues were scored')
    groups = [r['case'] for r in ranked]

    def hits(method, depth):
        return [bool(set(r['gold']).intersection(r['rankings'][method][:depth])) for r in ranked]

    results, comparisons = {}, {}
    for method in ranked[0]['rankings']:
        scores = {f'hit_at_{k}': sum(hits(method, k)) for k in (1, 3, 5)}
        if method in next(iter(ranked[0]['candidates'].values()))['scores']:
            pairs = [(r['candidates'][alias]['scores'][method], int(alias in r['gold']))
                     for r in ranked for alias in r['candidates']]
            logits, y = np.asarray(pairs).T
            scores['candidate_log_loss'] = float(np.mean(np.logaddexp(0., logits) - y*logits))
            scores['candidate_brier'] = float(np.mean((expit(logits)-y)**2))
        results[method] = scores
        if method != CONDITIONED:
            deltas = [int(a) - int(b) for a, b in zip(hits(CONDITIONED, 1), hits(method, 1), strict=True)]
            comparisons[method] = {**intervals(groups, deltas, draws), 'rescued': deltas.count(1),
                                   'harmed': deltas.count(-1)}
    return {'issues': len(ranked), 'metrics': results, 'paired_top1_minus_control': comparisons,
            'matched_support': {'pairs': len(pair_groups), 'issues': len(set(pair_groups)),
                                'concordance': {method: intervals(pair_groups, values, draws)
                                                for method, values in same_support.items()} if pair_groups else {}},
            'cases': ranked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=OUTPUT / 'pilot')
    parser.add_argument('--evaluation', choices=('dev-folds', 'eval'), default='dev-folds')
    parser.add_argument('--dev-retrieval', type=Path, default=Path('results/tables/e44_swe_lite_dev.json'))
    parser.add_argument('--eval-retrieval', type=Path, default=Path('results/tables/e44_swe_lite_eval.json'))
    parser.add_argument('--draws', type=int, default=4000)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    development = load_split(args.directory, 'dev', args.dev_retrieval)
    evaluation = load_split(args.directory, 'eval', args.eval_retrieval) if args.evaluation == 'eval' else None
    records, cases, debates, folds = materialize(development, evaluation)
    fitted, training = score_folds(records, debates, folds)
    outcome = evaluate(fitted, cases, records, args.draws)
    outcome.update({'evaluation': args.evaluation, 'engineering_features': list(FEATURES), 'folds': training,
                    'dev_plan_sha256': development['plan_sha256'],
                    'eval_plan_sha256': evaluation['plan_sha256'] if evaluation else None,
                    'retrieval_value': 'reciprocal rank among the original Top-5; zero if absent',
                    'conditioning': 'evidence, exact total support, observed ballot mask, training-fold slot reliability'})
    path = args.out or args.directory / f'{args.evaluation}-evidence-conditioned-pier.json'
    write_json(path, outcome)
    print(f'Scored {outcome["issues"]} issues without new Ollama calls. Report: {path}')


if __name__ == '__main__':
    main()
