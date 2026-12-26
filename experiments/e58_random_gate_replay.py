"""Compare cutoff routing with uniform routing using frozen RCAEval scores."""
from pathlib import Path

import numpy as np

from experiments import e52_rcaeval_selective_debate as selective
from experiments.e34_collective_reliability import fingerprint, read_json, write_json

RE3 = Path('results/rcaeval/re3-external/transfer')
OUTPUT = Path('results/tables/e58_random_gate_replay.json')
DRAWS = 10_000
SEED = 58


def compare(source, reference, rng):
    if fingerprint(source) != reference['source_report_sha256']:
        raise ValueError('The frozen evaluation report does not match the selective replay.')

    rows = sorted(source['per_incident'], key=lambda row: row['id'])
    ids = np.array([row['id'] for row in rows])
    wrong = np.array([row['metrics_top1_wrong'] for row in rows], dtype=bool)
    telemetry, full_votes, full_vorsa = (
        np.array([row['scores'][name] for row in rows])
        for name in (selective.TELEMETRY, selective.FULL_VOTES, selective.FULL_PIER)
    )
    active = reference['results'][selective.SELECTIVE_PIER]
    review, gate, _ = selective.rank_and_route(
        telemetry, full_votes, full_vorsa, np.zeros(len(ids)), ids
    )
    selected = review[selective.SELECTIVE_PIER]
    if (ids[selected].tolist() != reference['review_ids'][selective.SELECTIVE_PIER]
            or gate.sum() != active['debated']):
        raise ValueError('The cutoff routing must reproduce the frozen selective queue.')

    caught = int(wrong[selected].sum())
    counts = np.empty(DRAWS, dtype=int)
    for i in range(DRAWS):
        random_gate = rng.choice(len(ids), active['debated'], replace=False)
        scores = telemetry.copy()
        scores[random_gate] = full_vorsa[random_gate]
        queue = selective.ranked(scores, ids)[:active['reviewed']]
        counts[i] = wrong[queue].sum()

    return {
        'source_report_sha256': fingerprint(source),
        'incidents': len(ids),
        'errors': int(wrong.sum()),
        'shortlist_misses_among_errors': sum(
            bool(row['metrics_top1_wrong'] and not row['shortlist_contains_gold']) for row in rows
        ),
        'reviewed': active['reviewed'],
        'debated': active['debated'],
        'scheduled_calls_in_replay': active['simulated_model_calls'],
        'cutoff_errors_captured': caught,
        'random_errors_captured_mean': float(counts.mean()),
        'random_errors_captured_central_95_range': np.quantile(
            counts, [.025, .975], method='inverted_cdf'
        ).tolist(),
        'cutoff_captures_more_fraction': float(np.mean(caught > counts)),
        'cutoff_captures_same_fraction': float(np.mean(caught == counts)),
        'cutoff_captures_fewer_fraction': float(np.mean(caught < counts)),
    }


def main():
    rng = np.random.default_rng(SEED)
    report = {
        'draws_per_cohort': DRAWS,
        'seed': SEED,
        'randomization': 'Uniform fixed-size subsets on each fixed cohort, without replacement within a draw.',
        'cohorts': {
            'RE2': compare(read_json(selective.INPUT), read_json(selective.OUTPUT), rng),
            'RE3': compare(read_json(RE3 / 'eval-report.json'),
                           read_json(RE3 / 'selective-external.json'), rng),
        },
    }
    write_json(OUTPUT, report)
    for name, outcome in report['cohorts'].items():
        print(name, outcome)


if __name__ == '__main__':
    main()
