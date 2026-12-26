"""Replay selective debate at a fixed human-review budget using E51 scores."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.e34_collective_reliability import fingerprint, read_json, seed_for, write_json

ROOT = Path('results/rcaeval/re2-incomplete/review-triage')
INPUT = ROOT / 'eval-report.json'
OUTPUT = ROOT / 'selective-replay.json'

TELEMETRY = 'telemetry'
FULL_VOTES = 'telemetry_disagreement'
FULL_PIER = 'telemetry_disagreement_pier'
SELECTIVE_VOTES = 'selective_votes'
SELECTIVE_PIER = 'selective_pier'
RANDOM_PIER = 'matched_budget_random_pier'
PROTOCOL = {
    'version': 1,
    'review_budget': [1, 5],
    'debate_budget': [1, 3],
    'gate': 'closest telemetry ranks to the review cutoff',
    'score': 'use the frozen E51 debate score inside the gate and E51 telemetry score elsewhere',
    'tie_break': 'ascending opaque incident ID',
    'matched_budget_control': 'one fixed pseudorandom gate',
    'random_gate_seed': 52,
    'bootstrap': {'draws': 4000, 'seed': 2026, 'unit': 'fault-service group within system'},
    'status': 'exploratory replay of already observed E51 outcomes',
}


def budget(size, fraction):
    return size * fraction[0] // fraction[1]


def ranked(scores, ids):
    return np.lexsort((ids, -scores))


def rank_and_route(telemetry, full_votes, full_pier, random_priority, ids, *, review_budget=None):
    n = len(ids)
    n_review = budget(n, PROTOCOL['review_budget'] if review_budget is None else review_budget)
    n_debate = budget(n, PROTOCOL['debate_budget'])
    order = ranked(telemetry, ids)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    # Integer distance to the boundary between ranks n_review-1 and n_review.
    distance = abs(2 * ranks + 1 - 2 * n_review)
    selected = np.lexsort((ids, distance))[:n_debate]
    random_selected = np.lexsort((ids, random_priority))[:n_debate]
    gate = np.zeros(n, dtype=bool)
    gate[selected] = True
    random_gate = np.zeros(n, dtype=bool)
    random_gate[random_selected] = True

    scores = {
        TELEMETRY: telemetry, FULL_VOTES: full_votes, FULL_PIER: full_pier,
        SELECTIVE_VOTES: np.where(gate, full_votes, telemetry),
        SELECTIVE_PIER: np.where(gate, full_pier, telemetry),
        RANDOM_PIER: np.where(random_gate, full_pier, telemetry),
    }
    review = {name: ranked(value, ids)[:n_review] for name, value in scores.items()}
    return review, gate, random_gate


def bootstrap_groups(rows):
    strata = defaultdict(lambda: defaultdict(list))
    group_system = {}
    for i, row in enumerate(rows):
        group, system = row['group'], row['system']
        if group_system.setdefault(group, system) != system:
            raise ValueError('A fault-service group cannot span multiple systems.')
        strata[system][group].append(i)
    if len(group_system) < 2:
        raise ValueError('Paired intervals need at least two fault-service groups.')
    return [list(groups.values()) for _, groups in sorted(strata.items())]


def replay(source):
    if (source['protocol']['review_budget'] != PROTOCOL['review_budget']
            or source['protocol']['stage'] != 'debate' or source['debate_calls_per_incident'] != 9):
        raise ValueError('Use an E51 report with the 20% review budget and nine calls per full debate.')
    rows = sorted(source['per_incident'], key=lambda row: row['id'])
    ids = np.array([row['id'] for row in rows])
    n = len(ids)
    if n != source['incidents'] or len(set(ids)) != n:
        raise ValueError('E51 incident totals or IDs do not match the report.')
    wrong = np.array([row['metrics_top1_wrong'] for row in rows], dtype=int)
    if n - int(wrong.sum()) != source['metrics_top1_correct']:
        raise ValueError('E51 label counts do not match the report.')
    inputs = [np.array([row['scores'][name] for row in rows], dtype=float)
              for name in (TELEMETRY, FULL_VOTES, FULL_PIER)]
    if not all(np.isfinite(values).all() for values in inputs):
        raise ValueError('E51 scores must all be finite.')
    random_priority = np.array([seed_for(PROTOCOL['random_gate_seed'], str(cid)) for cid in ids])
    review, gate, random_gate = rank_and_route(*inputs, random_priority, ids)
    for name in (TELEMETRY, FULL_VOTES, FULL_PIER):
        if set(review[name]) != {i for i, row in enumerate(rows) if row['reviewed'][name]}:
            raise ValueError(f'{name}: the replay must reproduce the frozen E51 review queue.')

    routed = {
        TELEMETRY: np.zeros(n, dtype=bool), FULL_VOTES: np.ones(n, dtype=bool),
        FULL_PIER: np.ones(n, dtype=bool), SELECTIVE_VOTES: gate,
        SELECTIVE_PIER: gate, RANDOM_PIER: random_gate,
    }
    results = {}
    for name, selected in review.items():
        caught = int(wrong[selected].sum())
        debated = int(routed[name].sum())
        remaining = int(wrong.sum()) - caught
        results[name] = {
            'reviewed': len(selected), 'wrong_sent_to_review': caught,
            'wrong_left_unreviewed': remaining,
            'wrong_left_per_100_incidents': 100 * remaining / n,
            'debated': debated, 'simulated_model_calls': 9 * debated,
            'simulated_calls_per_incident': 9 * debated / n,
        }

    comparisons = (TELEMETRY, SELECTIVE_VOTES, RANDOM_PIER, FULL_VOTES, FULL_PIER)
    strata = bootstrap_groups(rows)
    spec = PROTOCOL['bootstrap']
    rng = np.random.default_rng(spec['seed'])
    contrasts = np.empty((spec['draws'], len(comparisons)))
    for draw in range(spec['draws']):
        indices = np.concatenate([groups[j] for groups in strata
                                  for j in rng.integers(len(groups), size=len(groups))])
        sample, _, _ = rank_and_route(*(v[indices] for v in inputs), random_priority[indices], ids[indices])
        caught = {name: wrong[indices[positions]].sum() for name, positions in sample.items()}
        contrasts[draw] = [100 * (caught[SELECTIVE_PIER] - caught[name]) / len(indices) for name in comparisons]

    paired = {}
    active = results[SELECTIVE_PIER]
    for i, name in enumerate(comparisons):
        other = results[name]
        fewer = other['wrong_left_unreviewed'] - active['wrong_left_unreviewed']
        paired[name] = {
            'fewer_wrong_left_unreviewed': fewer,
            'fewer_per_100_incidents': 100 * fewer / n,
            'ci95_per_100_incidents': np.quantile(contrasts[:, i], [.025, .975]).tolist(),
            'fewer_simulated_model_calls': other['simulated_model_calls'] - active['simulated_model_calls'],
        }
    return {
        'protocol': PROTOCOL, 'source_report_sha256': fingerprint(source),
        'frozen_e51_sha256': source['frozen_sha256'], 'incidents': n,
        'groups': len({row['group'] for row in rows}), 'metrics_top1_wrong': int(wrong.sum()),
        'results': results, 'selective_pier_minus_comparator': paired,
        'debate_ids': {name: ids[mask].tolist() for name, mask in routed.items()},
        'review_ids': {name: ids[indices].tolist() for name, indices in review.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT, help='Frozen E51 evaluation report.')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        parser.error('Choose a different output path from the E51 source report.')
    report = replay(read_json(args.input))
    write_json(args.out, report)
    print('Exploratory replay. Calls below are simulated from archived debates.')
    for name, row in report['results'].items():
        print(f"{name}: {row['wrong_left_unreviewed']} wrong left, "
              f"{row['reviewed']} reviewed, {row['simulated_model_calls']} model calls")
    for name, row in report['selective_pier_minus_comparator'].items():
        lo, hi = row['ci95_per_100_incidents']
        print(f"Selective VORSA vs {name}: {row['fewer_wrong_left_unreviewed']:+d} fewer unreviewed errors "
              f"(95% CI per 100 incidents: [{lo:+.2f}, {hi:+.2f}])")
    print(f'Report: {args.out}')


if __name__ == '__main__':
    main()
