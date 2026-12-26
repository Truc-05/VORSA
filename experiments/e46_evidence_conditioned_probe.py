"""Audit fixed SWE shortlists and probe transferred provenance with no new model calls."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.e34_collective_reliability import fingerprint, read_json, write_json
from experiments.e36_conditional_provenance import logistic
from experiments.e38_rcaeval import SLOTS
from experiments.e41_rcaeval_multisource import load_outputs, pier_scores
from experiments.e45_swe_shortlist_pier import OUTPUT

BASE = 'retrieval_support_logistic'
PROBE = 'retrieval_support_plus_frozen_path'
RIDGE = 1.


def load_replay(directory, split):
    plan = read_json(directory / f'{split}-plan.json')
    labels = read_json(directory / f'{split}-labels.json')
    legacy = read_json(directory / f'{split}-debate-report.json')
    digest = fingerprint(plan)
    if labels['plan_sha256'] != digest or legacy['plan_sha256'] != digest:
        raise ValueError('The labels, debate report and run must match the frozen shortlist plan')
    previous = {row['case']: row for row in legacy['cases']}
    cases, target = [], []
    for case, (cid, rounds) in zip(plan['cases'], load_outputs(directory, split, 'debate', plan), strict=True):
        ref = labels['cases'][cid]
        if case['id'] != cid:
            raise ValueError('Plan case order changed')
        pool = ref['retrieval']
        gold = set(ref['gold'])
        if len(pool) != len(set(pool)) or set(pool) != set(case['services']) or not gold <= set(pool):
            raise ValueError(f'Inconsistent shortlist for {cid}')
        buckets = [{slot: replies[slot]['answer'] for slot in SLOTS} for replies in rounds]
        counts = Counter(v for b in buckets for v in b.values() if v is not None)
        if set(counts) - set(pool):
            raise ValueError(f'Votes outside the shortlist at {cid}')
        history = sorted(counts, key=lambda alias: (-counts[alias], alias))
        completed = history + [a for a in pool if a not in counts]
        saved = previous[cid]
        if saved['rankings']['history_voting'] != completed or saved['counts'] != dict(counts):
            raise ValueError(f'History ranking does not match the saved report at {cid}')
        rankings = {key: saved['rankings'][key] for key in
                    ('retrieval', 'history_voting', 'pier', 'trajectory_logistic', 'trajectory_boost')}
        for comparison in ('centralized_once', 'centralized', 'independent'):
            if comparison in saved['rankings']:
                rankings[comparison] = saved['rankings'][comparison]
        if any(len(order) != len(pool) or set(order) != set(pool) for order in rankings.values()):
            raise ValueError(f'Saved rankings use different file sets at {cid}')
        row = {
            'case': cid, 'repo': ref['repo'], 'issue': ref['issue'], 'gold': ref['gold'],
            'pool': pool, 'observed': history, 'rankings': rankings,
            'history_top3_nominated_hit': bool(gold.intersection(history[:3])),
            'history_top3_fallback_hit': bool(gold.intersection(completed[:3]) - set(history)),
        }
        cases.append(row)
        target.append({
            'arm': ref['repo'], 'config': 'SWE-single-backbone', 'bench': 'swe-file-localization',
            'group': ref['group'], 'agents': SLOTS, 'buckets': buckets,
            'labels': [{slot: vote in gold for slot, vote in b.items()} for b in buckets],
        })
    return digest, cases, target


def audit(cases):
    nominated = sum(bool(set(c['gold']).intersection(c['observed'])) for c in cases)
    candidates = sum(len(c['pool']) for c in cases)
    observed = sum(len(c['observed']) for c in cases)
    has_gold = sum(bool(c['gold']) for c in cases)
    retrieval = sum(bool(set(c['gold']).intersection(c['pool'][:1])) for c in cases)
    path_hit = sum(c['history_top3_nominated_hit'] for c in cases)
    fallback_only = sum(c['history_top3_fallback_hit'] and not c['history_top3_nominated_hit'] for c in cases)
    return {
        'issues': len(cases), 'repositories': len({c['repo'] for c in cases}), 'shortlist_candidates': candidates,
        'observed_candidates': observed, 'unvoted_candidates': candidates - observed,
        'shortlist_hits': has_gold, 'retrieval_hit_at_1': retrieval,
        'oracle_maximum_additional_hit_at_1': has_gold - retrieval,
        'gold_ever_nominated': nominated, 'history_only_hit_at_3': path_hit,
        'history_plus_retrieval_fill_hit_at_3': path_hit + fallback_only,
        'history_hit_at_3_from_retrieval_fill_only': fallback_only,
        'retrieval_fill_only_issues': [c['issue'] for c in cases
                                       if c['history_top3_fallback_hit'] and not c['history_top3_nominated_hit']],
    }


def candidate_table(cases, target, path_scores):
    records = []
    for i, (case, debate) in enumerate(zip(cases, target, strict=True)):
        observed = set(case['observed'])
        scores = path_scores.get(i, {})
        if scores.keys() != observed:
            raise ValueError(f'Frozen VORSA candidates do not match the transcript at {case["case"]}')
        rounds = debate['buckets']
        available = sum(v is not None for r in rounds for v in r.values())
        gold = set(case['gold'])
        for rank, candidate in enumerate(case['pool'], 1):
            cells = [float(v == candidate) if v is not None else -1.
                     for r in rounds for v in (r[slot] for slot in SLOTS)]
            support = cells.count(1.)
            # With S=0 and a fixed missingness mask there is only one possible path.
            frozen_path = scores[candidate]['pier'] - scores[candidate]['context_support'] if support else 0.
            records.append({'case': case['case'], 'repo': case['repo'], 'candidate': candidate,
                            'rank': rank, 'support': support, 'available': available, 'gold': int(candidate in gold),
                            'trajectory': cells, 'frozen_path': frozen_path})
    return records


def probe(records, cases):
    repos = np.array([r['repo'] for r in records])
    if len(set(repos)) < 2:
        raise ValueError('The pilot probe requires at least two repositories')
    # Ranking position is the engineering evidence available in the frozen retrieval report.
    b = np.array([[1/r['rank'], r['support'], r['available']] for r in records])
    z = np.array([r['frozen_path'] for r in records])
    trajectory = np.column_stack((b, np.array([r['trajectory'] for r in records])))
    y = np.array([r['gold'] for r in records])
    names = ('retrieval_logistic', BASE, 'retrieval_trajectory_boost', PROBE)
    predictions = {name: np.empty(len(records)) for name in names}
    folds = []
    for held in sorted(set(repos)):
        train, test = repos != held, repos == held
        if set(y[train]) != {0, 1}:
            raise ValueError(f'Both label classes are needed outside held-out {held}')
        baseline = logistic().fit(b[train], y[train])
        base_train = baseline.decision_function(b[train])
        base_test = baseline.decision_function(b[test])
        # Freeze the already-fitted B+S+C model. Estimate one residual coefficient only on train.
        # RMS scaling preserves zero, so unvoted candidates retain exactly the base score.
        training_rms = float(np.sqrt(np.mean(z[train]**2)))
        scale = max(training_rms, 1e-12)
        normalized = z[train] / scale

        def loss(alpha):
            scores = base_train + alpha * normalized
            return float(np.sum(np.logaddexp(0., scores) - y[train]*scores) + .5*RIDGE*alpha**2)

        alpha = 0.
        if training_rms > 1e-12:
            fit = minimize_scalar(loss, method='bounded', bounds=(-8., 8.), options={'xatol': 1e-10})
            if not fit.success:
                raise ValueError(f'Cannot fit the one-coefficient probe outside {held}')
            alpha = float(fit.x)
        boost = HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=3, min_samples_leaf=5,
                                               l2_regularization=1., early_stopping=False, random_state=2026)
        predictions['retrieval_logistic'][test] = logistic().fit(
            b[train, :1], y[train]).decision_function(b[test, :1])
        predictions[BASE][test] = base_test
        predictions['retrieval_trajectory_boost'][test] = boost.fit(
            trajectory[train], y[train]).decision_function(trajectory[test])
        predictions[PROBE][test] = base_test + alpha * (z[test] / scale)
        folds.append({'held_out_repository': str(held), 'training_issues': len({r['case'] for r, t in
                      zip(records, train, strict=True) if t}), 'training_positive_candidates': int(y[train].sum()),
                      'test_issues': len({r['case'] for r, t in zip(records, test, strict=True) if t}),
                      'normalized_path_coefficient': alpha, 'path_scale': scale})
    position = {(r['case'], r['candidate']): i for i, r in enumerate(records)}
    rankings = {}
    for case in cases:
        pool = case['pool']
        original = {name: rank for rank, name in enumerate(pool)}
        rankings[case['case']] = {**case['rankings'], **{
            name: sorted(pool, key=lambda a: (-scores[position[case['case'], a]], original[a]))
            for name, scores in predictions.items()
        }}
    for fold in folds:
        fold['hit_at_1'] = {method: sum(
            rankings[c['case']][method][0] in c['gold'] for c in cases
            if c['repo'] == fold['held_out_repository']
        ) for method in ('retrieval', BASE, PROBE)}
    results = {}
    for name in rankings[cases[0]['case']]:
        hit = {k: [bool(set(c['gold']).intersection(rankings[c['case']][name][:k])) for c in cases]
               for k in (1, 3, 5)}
        result = {f'hit_at_{k}': int(sum(values)) for k, values in hit.items()}
        if name in predictions:
            logits = predictions[name]
            result.update(candidate_log_loss=float(np.mean(np.logaddexp(0., logits) - y*logits)),
                          candidate_brier=float(np.mean((expit(logits)-y)**2)))
        results[name] = result
    paired = {}
    for comparison in (BASE, 'retrieval', 'history_voting', 'pier', 'retrieval_trajectory_boost'):
        differences = []
        for case in cases:
            ranked = rankings[case['case']]
            gold = set(case['gold'])
            differences.append(int(ranked[PROBE][0] in gold) - int(ranked[comparison][0] in gold))
        paired[comparison] = {'delta_hits_at_1': sum(differences), 'rescued': differences.count(1),
                              'harmed': differences.count(-1)}
    return {'folds': folds, 'metrics': results, 'paired_probe_minus_control': paired, 'case_rankings': rankings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=OUTPUT / 'pilot')
    parser.add_argument('--split', choices=('dev', 'eval'), default='dev')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    digest, cases, target = load_replay(args.directory, args.split)
    tally = audit(cases)
    report = {'split': args.split, 'plan_sha256': digest, 'audit': tally, 'full_conditioned_model_fit': False}
    if not args.audit_only:
        scores = pier_scores(target, 32)
        records = candidate_table(cases, target, scores)
        nonzero = [row for row in records if abs(row['frozen_path']) > 1e-9]
        report.update(probe=probe(records, cases), candidates=records,
                      nonzero_path_candidates=len(nonzero),
                      issues_with_nonzero_path=len({row['case'] for row in nonzero}),
                      probe_kind='repository-held-out, fixed base logits, one transferred path coefficient',
                      engineering_feature='reciprocal retrieval rank',
                      provenance_feature='archive VORSA minus archive context support (conditioned on S,C only)')
    output = args.out or args.directory / f'{args.split}-evidence-probe.json'
    write_json(output, report)
    print(f'Audited {tally["issues"]} issues. Report: {output}')


if __name__ == '__main__':
    main()
