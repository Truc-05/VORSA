"""Reanalyze the seven-benchmark archive without generating any model replies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from experiments.e33_provenance_audit import bootstrap_coefficients, candidate_rows, load_debates
from experiments.e34_collective_reliability import write_json
from experiments.e35_reviewer_audit import evaluate
from experiments.e36_conditional_provenance import score, trajectory
from experiments.e3_router import prep_log
from src.utils.answer_extract import robust_answer

BENCHMARKS = ('gsm8k', 'aqua', 'strategyqa', 'commonsenseqa', 'bbh', 'mmlu', 'arc')
OPTIONS = frozenset(BENCHMARKS) - {'gsm8k', 'strategyqa'}
DESIGNS = ('leave_benchmark_out', 'suite_question_folds', 'leave_ensemble_and_question_out')
LABEL = re.compile(r'(?:\(([A-Z])\)|([A-Z])(?:[.)])?)', re.I)
CHOICE = re.compile(r'(?:^|,|\n)[ \t]*(?:\(([A-Z])\)|([A-Z])\))[ \t]*')
LABELED_TEXT = re.compile(r'(?:\(([A-Z])\)|([A-Z])[.)])\s+(.+)', re.I)


def normalize_choice(text):
    return ' '.join(text.strip().strip('.*').strip().casefold().split())


def recover_option(text, choices):
    label = option_label(text)
    if label in choices:
        return label
    match = LABELED_TEXT.fullmatch((text or '').strip().strip('*').strip())
    if match:
        label = (match[1] or match[2]).upper()
        if label in choices and choices[label] and normalize_choice(match[3]) == choices[label]:
            return label
    return None


def option_label(text):
    match = LABEL.fullmatch((text or '').strip().strip('*').strip())
    return (match[1] or match[2]).upper() if match else None


def strict_options(log, benchmark):
    prepared = prep_log(log, benchmark)
    if benchmark not in OPTIONS:
        return prepared
    question = re.split(r'\n(?:Choices|Options):', log['question'], maxsplit=1, flags=re.I)[-1]
    markers = list(CHOICE.finditer(question))
    edges = [marker.start() for marker in markers[1:]] + [len(question)] if markers else []
    choices = {(marker[1] or marker[2]): normalize_choice(question[marker.end():end])
               for marker, end in zip(markers, edges, strict=True)}
    gold = option_label(log['ground_truth'])
    if len(choices) < 2 or gold not in choices:
        raise ValueError(f"Invalid option inventory in {log['question_id']}: {sorted(choices)}")
    for round_record, buckets, labels in zip(log['rounds'], prepared['B'], prepared['C'], strict=True):
        for agent, entry in round_record['answers'].items():
            recovered = robust_answer(entry['answer'], entry['reasoning'], benchmark)
            buckets[agent] = recover_option(recovered, choices)
            labels[agent] = buckets[agent] == gold
    return prepared


def suite(policy='archive'):
    debates = load_debates({}, BENCHMARKS, strict_options if policy == 'strict-options' else prep_log)
    counts = (len(debates), len({d['group'] for d in debates}), len({d['cell'] for d in debates}))
    if counts != (8420, 700, 35):
        raise ValueError(f'Archive size mismatch: expected (8420, 700, 35), found {counts}')
    return debates


def trajectory_arrays(debates, candidates):
    return (
        [trajectory(debates[r['di']], r['hypothesis']) for r in candidates],
        np.array([[r[k] for k in ('n_support', 'n_independent', 'persistence', 'first')] for r in candidates]),
        np.array([r['correct'] for r in candidates]),
        np.array([r['di'] for r in candidates]),
    )


def question_fixed_effects(x, y, groups):
    """Profile out question intercepts and use a question-cluster sandwich interval."""
    _, ids = np.unique(groups, return_inverse=True)
    n = np.bincount(ids)
    successes = np.bincount(ids, y)
    keep = (successes[ids] > 0) & (successes[ids] < n[ids])
    x, y = x[keep], y[keep]
    _, ids = np.unique(ids[keep], return_inverse=True)
    successes = np.bincount(ids, y)

    def fitted(beta):
        z = x @ beta
        lo = np.full(len(successes), -40. - abs(z).max())
        hi = -lo
        for _ in range(38):
            mid = (lo + hi) / 2
            below = np.bincount(ids, expit(z + mid[ids])) < successes
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        eta = z + ((lo + hi) / 2)[ids]
        return eta, expit(eta)

    def objective(beta):
        eta, p = fitted(beta)
        return np.sum(np.logaddexp(0, eta) - y * eta), x.T @ (p - y)

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='BFGS', options={'gtol': 1e-5})
    if not fit.success and np.linalg.norm(fit.jac) > 1e-3:
        raise RuntimeError(f'Question fixed effects: {fit.message}')
    _, p = fitted(fit.x)
    variance = p * (1 - p)
    center = np.column_stack([np.bincount(ids, variance * col) for col in x.T])
    residual = x - (center / np.bincount(ids, variance)[:, None])[ids]
    bread = np.linalg.inv(residual.T @ (variance[:, None] * residual))
    cluster_score = np.column_stack([np.bincount(ids, col * (y-p)) for col in residual.T])
    se = np.sqrt((bread @ cluster_score.T @ cluster_score @ bread)[0, 0]
                 * len(successes) / (len(successes) - 1))
    beta = float(fit.x[0])
    return {'estimate': [beta], 'ci': [[beta - 1.96 * se, beta + 1.96 * se]],
            'questions': len(successes), 'candidates': len(y), 'uncertainty': 'question-cluster sandwich'}


def regressions(debates, rows, draws):
    meta = [debates[r['di']] for r in rows]
    groups, benches, rosters = (np.array([d[k] for d in meta]) for k in ('group', 'bench', 'config'))
    y, o, s, adoption, persistence = (np.array([r[k] for r in rows])
                                    for k in ('correct', 'n_independent', 'n_support', 'adoption', 'persistence'))
    basic = np.column_stack((o, s))
    horizon = np.array([len(d['buckets']) for d in meta])
    final = np.array([sum(h == r['hypothesis'] for h in d['buckets'][-1].values())
                      for r, d in zip(rows, meta, strict=True)])
    fixed = np.column_stack([basic, *[values == name for values in (benches, rosters)
                                      for name in sorted(set(values))[1:]]])
    slots = []
    for roster in sorted(set(rosters)):
        agents = next(d['agents'] for d in debates if d['config'] == roster)
        for agent in agents[:-1]:
            slots.append([(int(agent in r['origins']) - int(agents[-1] in r['origins'])) if cfg == roster else 0
                          for cfg, r in zip(rosters, rows, strict=True)])
    designs = {
        'matched': basic, 'benchmark_and_roster_fixed_effects': fixed,
        'agent_slot_adjusted': np.column_stack((fixed, *slots)),
        'realized_horizon': np.column_stack((fixed, horizon)),
        'matched_final_support': np.column_stack((fixed, final)),
        'origin_adoption_persistence': np.column_stack((o, adoption, persistence)),
    }
    models = {name: bootstrap_coefficients(x, y, groups, draws, name == 'origin_adoption_persistence')
              for name, x in designs.items()}
    subset = o > 0
    models['present_round_zero_only'] = bootstrap_coefficients(basic[subset], y[subset], groups[subset], draws)
    models['within_question_fixed_effects'] = question_fixed_effects(basic, y, groups)
    by_roster = {r: bootstrap_coefficients(basic[rosters == r], y[rosters == r], groups[rosters == r], draws)
                 for r in sorted(set(rosters))}
    strata = defaultdict(list)
    for support, origins, correct in zip(s, o, y, strict=True):
        strata[support, origins].append(correct)
    cells = [{'support': int(support), 'origins': int(origins), 'n': len(values),
              'correct': int(sum(values)), 'rate': float(np.mean(values))}
             for (support, origins), values in sorted(strata.items())]
    auc = roc_auc_score(y, LogisticRegression(C=1e6).fit(basic, y).decision_function(basic))
    return {'models': models, 'origin_by_roster': by_roster, 'matched_support_table': cells,
            'in_sample_auc': {'support': roc_auc_score(y, s), 'support_and_origin': auc},
            'two_feature_vif': float(1 / (1 - np.corrcoef(o, s)[0, 1] ** 2))}


def benchmark_origin(debates, rows, draws):
    """Estimate origin coefficients and marginal AUC with benchmark-item resampling."""
    by_benchmark = defaultdict(list)
    for row in rows:
        by_benchmark[debates[row['di']]['bench']].append(row)

    results = {}
    for bench, candidates in by_benchmark.items():
        features = np.array([[r['n_independent'], r['n_support']] for r in candidates])
        labels = np.array([r['correct'] for r in candidates])
        groups = [debates[r['di']]['group'] for r in candidates]
        questions, group_ids = np.unique(groups, return_inverse=True)
        origin = features[:, 0]
        coefficient = bootstrap_coefficients(features, labels, groups, draws)
        rng = np.random.default_rng(42)
        weights = rng.multinomial(len(questions), np.full(len(questions), 1 / len(questions)), size=draws)
        auc_draws = [
            roc_auc_score(labels, origin, sample_weight=weight[group_ids])
            for weight in weights
            if np.all(np.bincount(labels, weights=weight[group_ids], minlength=2) > 0)
        ]
        results[bench] = {
            'questions': len(questions), 'candidates': len(candidates),
            'origin_coefficient': {'estimate': float(coefficient['estimate'][0]), 'ci95': coefficient['ci'][0]},
            'origin_auc': {'estimate': float(roc_auc_score(labels, origin)),
                           'ci95': np.quantile(auc_draws, [.025, .975]).tolist(),
                           'valid_draws': len(auc_draws)},
        }
    return results


def cell_multiplicity(choices, draws, comparator='support_history'):
    """Two-sided cluster sign-flip tests of paired top-1 differences, followed by BH."""
    differences = defaultdict(Counter)
    for row in choices:
        differences[row['cell']][row['group']] += int(row['provenance_history']) - int(row[comparator])
    rng = np.random.default_rng(42)
    p = {}
    for name, by_group in sorted(differences.items()):
        x = np.array(list(by_group.values()))
        permuted = (2 * rng.integers(0, 2, (draws, len(x)), dtype=np.int8) - 1) @ x
        p[name] = (1 + np.count_nonzero(abs(permuted) >= abs(x.sum()))) / (1 + draws)
    ordered = sorted(p, key=p.get)
    adjusted = np.minimum.accumulate([min(1., p[k] * len(p) / (i + 1))
                                     for i, k in enumerate(ordered)][::-1])[::-1]
    return {k: {'p': p[k], 'bh_q': float(q)} for k, q in zip(ordered, adjusted, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--policy', choices=('archive', 'strict-options'), default='archive')
    parser.add_argument('--draws', type=int, default=4000)
    parser.add_argument('--coefficient-draws', type=int, default=1000)
    parser.add_argument('--scheme', choices=(*DESIGNS, 'all', 'diagnostics', 'benchmark-origin'), default='all')
    args = parser.parse_args()
    if min(args.draws, args.coefficient_draws) < 1:
        parser.error('Draw counts must be positive')
    debates = suite(args.policy)
    rows = candidate_rows(debates)
    report = {'policy': args.policy, 'debates': len(debates), 'candidates': len(rows),
              'cell_sizes': dict(Counter(d['cell'] for d in debates)),
              'coefficient_draws': args.coefficient_draws, 'paired_draws': args.draws}
    if args.scheme == 'benchmark-origin':
        report['resampling_unit'] = 'benchmark-question across ensembles and seeds'
        report['origin_by_benchmark'] = benchmark_origin(debates, rows, args.coefficient_draws)
        write_json(args.out, report)
        return
    if args.scheme in ('all', 'diagnostics'):
        replay, choices = evaluate(debates, rows, DESIGNS[0], args.draws, return_choices=True)
        report['paired_replay'] = replay
        report['cell_multiplicity'] = {
            'vs_history_support': cell_multiplicity(choices, args.draws),
            'vs_final_plurality': cell_multiplicity(choices, args.draws, 'final_plurality'),
        }
        write_json(args.out, report)
        report['associations'] = regressions(debates, rows, args.coefficient_draws)
        write_json(args.out, report)
    paths, features, labels, row_debate = trajectory_arrays(debates, rows)
    schemes = DESIGNS if args.scheme == 'all' else () if args.scheme == 'diagnostics' else (args.scheme,)
    for scheme in schemes:
        report[scheme] = score(debates, rows, paths, features, labels, row_debate, scheme, args.draws)
        write_json(args.out, report)


if __name__ == '__main__':
    main()
