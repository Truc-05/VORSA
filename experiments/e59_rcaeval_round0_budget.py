"""Exploratory replay of early votes for all incidents at the selective-debate budget."""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import e51_rcaeval_review_triage as review
from experiments import e52_rcaeval_selective_debate as selective
from experiments.e34_collective_reliability import fingerprint, read_json, write_json

RE3 = Path('results/rcaeval/re3-external')
OUTPUT = Path('results/tables/e59_rcaeval_round0_budget.json')


def observations(directory, split):
    plan, refs = review.load_split(directory, split)
    rows = review.cases(directory, split, plan, refs)
    # Reuse the review features with the archived first round only, excluding path terms.
    width = len(review.TELEMETRY) + len(review.VOTES) // 3
    matrix = np.array([
        review.features({**row, 'buckets': row['buckets'][:1]}, {})[:width] for row in rows
    ])
    return rows, matrix, review.targets(rows, refs)


def compare(model, directory, report_dir, replay_file):
    rows, matrix, wrong = observations(directory, 'eval')
    source = read_json(report_dir / 'eval-report.json')
    reference = read_json(report_dir / replay_file)
    if reference['source_report_sha256'] != fingerprint(source):
        raise ValueError('The selective replay must match its frozen evaluation report.')
    saved = sorted(source['per_incident'], key=lambda row: row['id'])
    for row, frozen, target in zip(rows, saved, wrong, strict=True):
        if (row['id'], row['group'], row['system'], int(target)) != (
                frozen['id'], frozen['group'], frozen['system'], frozen['metrics_top1_wrong']):
            raise ValueError('The round-zero replay must use the same incident cohort and labels.')

    ids = np.array([row['id'] for row in rows])
    scores = model.decision_function(matrix)
    prior_scores = [np.array([row['scores'][name] for row in saved])
                    for name in (selective.TELEMETRY, selective.FULL_VOTES, selective.FULL_PIER)]

    def queue_pair(sample):
        queues, _, _ = selective.rank_and_route(
            *(values[sample] for values in prior_scores), np.zeros(len(sample)), ids[sample]
        )
        selective_queue = sample[queues[selective.SELECTIVE_PIER]]
        first_round_queue = review.reviewed(scores, ids, sample)
        return selective_queue, first_round_queue

    selected, round0 = queue_pair(np.arange(len(ids)))
    if ids[selected].tolist() != reference['review_ids'][selective.SELECTIVE_PIER]:
        raise ValueError('The cutoff queue must reproduce the reported selective VORSA queue.')
    calls = 3 * len(ids)
    if calls != reference['results'][selective.SELECTIVE_PIER]['simulated_model_calls']:
        raise ValueError('The two policies must use the same scheduled call budget.')

    strata = selective.bootstrap_groups(saved)
    spec = selective.PROTOCOL['bootstrap']
    rng = np.random.default_rng(spec['seed'])
    contrasts = np.empty(spec['draws'])
    for i in range(spec['draws']):
        sample = np.concatenate([groups[j] for groups in strata
                                 for j in rng.integers(len(groups), size=len(groups))])
        full_queue, first_queue = queue_pair(sample)
        contrasts[i] = 100 * (wrong[full_queue].sum() - wrong[first_queue].sum()) / len(sample)

    caught_selective, caught_round0 = int(wrong[selected].sum()), int(wrong[round0].sum())
    return {
        'source_report_sha256': fingerprint(source),
        'incidents': len(ids),
        'errors': int(wrong.sum()),
        'review_slots': len(round0),
        'scheduled_model_calls_each': calls,
        'round0_errors_captured': caught_round0,
        'selective_vorsa_errors_captured': caught_selective,
        'selective_vorsa_minus_round0_errors_captured': caught_selective - caught_round0,
        'selective_vorsa_minus_round0_per_100_incidents': 100 * (caught_selective - caught_round0) / len(ids),
        'paired_ci95_per_100_incidents': np.quantile(contrasts, [.025, .975]).tolist(),
    }


def main():
    dev, matrix, wrong = observations(review.DESTINATION, 'dev')
    frozen = read_json(review.OUTPUT / 'frozen.json')
    if ([row['id'] for row in dev] != frozen['development_ids']
            or review.digest_observations(dev) != frozen['development_observations']):
        raise ValueError('The round-zero model must use the original development transcripts.')
    model = make_pipeline(StandardScaler(), LogisticRegression(C=review.PROTOCOL['fit']['C'], max_iter=1000))
    model.fit(matrix, wrong)
    report = {
        'status': 'Exploratory replay, specified after observing the cohort results.',
        'development_incidents': len(dev),
        'development_observations_sha256': review.digest_observations(dev),
        'features': list(review.TELEMETRY + review.VOTES[:len(review.VOTES) // 3]),
        'bootstrap': selective.PROTOCOL['bootstrap'],
        'cohorts': {
            'RE2': compare(model, review.DESTINATION, review.OUTPUT, 'selective-replay.json'),
            'RE3': compare(model, RE3 / 'top3', RE3 / 'transfer', 'selective-external.json'),
        },
    }
    write_json(OUTPUT, report)
    for cohort, result in report['cohorts'].items():
        print(cohort, result)


if __name__ == '__main__':
    main()
