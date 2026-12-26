"""Compare assignment-aware and count-only scoring at equal slot competence."""
import argparse
from pathlib import Path

import numpy as np

from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import read_json, write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import chain_evidence, fitted_context, splits
from experiments.e37_eaai_suite import suite, trajectory_arrays


def evaluate(reference, draws):
    debates = suite('archive')
    rows = candidate_rows(debates)
    paths, features, labels, mapping = trajectory_arrays(debates, rows)
    debate_index = {
        (d['bench'], d['config'], d['qid'], d['seed_file']): i for i, d in enumerate(debates)
    }
    candidate_index = {(r['di'], r['hypothesis']): i for i, r in enumerate(rows)}
    pairs = []
    for row in reference['pairs']:
        if not row['identical_round_counts']:
            continue
        di = debate_index[tuple(row[key] for key in ('bench', 'config', 'qid', 'seed_file'))]
        good, bad = (candidate_index[di, row[key]] for key in ('correct_candidate', 'incorrect_candidate'))
        if not labels[good] or labels[bad] or not np.array_equal(
                (paths[good] == 1).sum(axis=1), (paths[bad] == 1).sum(axis=1)):
            raise ValueError('Reference pair does not match the archived trajectories.')
        archived, archived_count = (row['scores'][key] for key in ('pier', 'pier_timing'))
        if row['group'] != debates[di]['group'] or archived not in (0., .5, 1.) or archived_count != .5:
            raise ValueError('Archived ranking outcomes do not match an identical-count pair.')
        pairs.append((di, good, bad, archived))
    if len(pairs) != reference['identical_pair_structure']['pairs'] or not pairs:
        raise ValueError('Expected the same nonempty identical-count pair set as the archived analysis.')

    all_values, complete_values = [], []
    for benchmark, train, test_debates in splits(debates, mapping, 'leave_benchmark_out'):
        members = set(test_debates)
        held_out = [(di, good, bad, archived) for di, good, bad, archived in pairs if di in members]
        if not held_out:
            continue
        test = np.array(sorted({index for _, good, bad, _ in held_out for index in (good, bad)}))
        weights, mean, _, _ = fitted_context(debates, mapping, paths, features, train)
        pooled_weights = [np.full(len(w), mean) for w in weights]
        full, _, count = chain_evidence(paths, pooled_weights, train, test, labels, features[:, 0])
        # The support term is identical within each pair: total, shape, and missing count agree.
        full_by_id, count_by_id = dict(zip(test, full, strict=True)), dict(zip(test, count, strict=True))
        for di, good, bad, archived in held_out:
            if not np.array_equal(paths[good] >= 0, paths[bad] >= 0):
                raise ValueError('The paired candidates must share the debate missingness mask.')
            values = []
            for score in (full_by_id, count_by_id):
                difference = score[good] - score[bad]
                values.append(.5 if abs(difference) < 1e-12 else float(difference > 0))
            result = (debates[di]['group'], *values, archived)
            all_values.append(result)
            if (paths[good] >= 0).all():
                complete_values.append(result)
        print(f'{benchmark}: {len(held_out)} pairs', flush=True)

    def summarize(results):
        groups, equal_fit, count, archived = zip(*results, strict=True)
        return {'pairs': len(results), 'questions': len(set(groups)),
                'assignment_aware': intervals(groups, equal_fit, draws),
                'archived_unequal_fit': intervals(groups, archived, draws),
                'round_counts': intervals(groups, count, draws),
                'paired_gain': intervals(groups, np.subtract(equal_fit, count), draws),
                'archived_minus_equal_fit': intervals(groups, np.subtract(archived, equal_fit), draws)}

    if len(all_values) != len(pairs):
        raise ValueError('Some reference pairs did not receive held-out scores.')
    return {'draws': draws, 'policy': 'archive', 'split': 'leave_benchmark_out',
            'identical_round_counts': summarize(all_values),
            'complete_responses': summarize(complete_values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path('results/tables/e53_archive.json'))
    parser.add_argument('--draws', type=int, default=4000)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    write_json(args.out, evaluate(read_json(args.reference), args.draws))


if __name__ == '__main__':
    main()
