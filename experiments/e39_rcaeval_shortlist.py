"""Compare fixed telemetry shortlists using stored RCAEval votes or frozen shortlist prompts."""
import argparse
from collections import Counter
from pathlib import Path

from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import fingerprint, read_json, run_lock, write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import score
from experiments.e37_eaai_suite import suite, trajectory_arrays
from experiments.e38_rcaeval import put_frozen, read_run, votes

DEPTH = 3
MODELS = ('pier', 'pier_timing', 'support', 'trajectory_logistic', 'trajectory_boost',
          'competence_weighted_trajectory')


def shortlist(reference):
    return reference['robust_shift_rank'][:DEPTH]


def rerank(pool, scores):
    """Only reorder slots backed by observed answers; keep the telemetry order on ties."""
    scored = [h for h in pool if h in scores]
    ordered = iter(sorted(scored, key=scores.__getitem__, reverse=True))
    return [next(ordered) if h in scores else h for h in pool]


def outcome(ranking, gold):
    rank = ranking.index(gold) + 1 if gold in ranking else None
    return bool(rank == 1), bool(rank and rank <= 2), 1 / rank if rank else 0.


def replay(args):
    plan, target, cases = read_run(args.plan, args.labels, args.run)
    archive = suite(args.source_policy)
    combined = archive + target
    rows = candidate_rows(combined)
    logits = {}
    if any(r['di'] >= len(archive) for r in rows):
        score(combined, rows, *trajectory_arrays(combined, rows), 'external', args.draws,
              collect_logits=logits.__setitem__)

    records = []
    for i, (group, reference, debate, independent) in enumerate(cases):
        pool = shortlist(reference)
        gold = reference['gold']
        paths = logits.get(len(archive) + i, {})
        history_counts = Counter(votes(debate))
        independent_counts = Counter(votes(independent))
        observed = [h for h in pool if h in paths]
        rankings = {
            'telemetry': pool,
            'history_vote_count': rerank(pool, {h: history_counts[h] for h in observed}),
            'independent_vote_count': rerank(pool, {h: independent_counts[h] for h in pool
                                                    if independent_counts[h]}),
        }
        rankings.update({model: rerank(pool, {h: paths[h][model] for h in observed}) for model in MODELS})
        records.append({
            'case': plan['cases'][i]['id'], 'group': group, 'gold': gold,
            'gold_eligible': gold in pool,
            'gold_and_anchor_seen': bool(observed and gold in observed and pool[0] in observed),
            'eligible_debate_candidates': len(observed),
            'rankings': rankings,
        })

    groups = [r['group'] for r in records]
    metrics = {}
    for method in records[0]['rankings']:
        values = [outcome(r['rankings'][method], r['gold']) for r in records]
        baseline = [outcome(r['rankings']['telemetry'], r['gold']) for r in records]
        metrics[method] = {
            'correct': sum(v[0] for v in values),
            'top1': intervals(groups, [v[0] for v in values], args.draws),
            'top2': intervals(groups, [v[1] for v in values], args.draws),
            'mrr': intervals(groups, [v[2] for v in values], args.draws),
            'vs_telemetry_top1': intervals(groups, [int(v[0]) - int(b[0]) for v, b in
                                                    zip(values, baseline, strict=True)], args.draws),
            'rescued_top1': sum(v[0] and not b[0] for v, b in zip(values, baseline, strict=True)),
            'harmed_top1': sum(b[0] and not v[0] for v, b in zip(values, baseline, strict=True)),
            'changed_top1': sum(r['rankings'][method][:1] != r['rankings']['telemetry'][:1]
                                for r in records),
        }
    eligible = sum(r['gold_eligible'] for r in records)
    oracle_gain = sum(r['gold_and_anchor_seen'] and r['gold'] != r['rankings']['telemetry'][0]
                      for r in records)
    write_json(args.out, {
        'split': plan['split'],
        'shortlist_in_prompt': plan.get('shortlist_in_prompt', False),
        'source_scoring_policy': args.source_policy, 'shortlist_depth': DEPTH,
        'plan_sha256': fingerprint(plan), 'cases': len(records), 'scenarios': len(set(groups)),
        'shortlist_correct_coverage': eligible,
        'oracle_additional_top1_from_observed_debate': oracle_gain,
        'eligible_debate_candidate_counts': dict(Counter(r['eligible_debate_candidates'] for r in records)),
        'metrics': metrics, 'case_results': records,
    })
    print(f"Evaluated {len(records)} cases. Report written to {args.out}")


def prepare(args):
    plan, references = read_json(args.plan), read_json(args.labels)
    digest = fingerprint(plan)
    if references['plan_sha256'] != digest or plan.get('shortlist_in_prompt'):
        raise ValueError('Provide the original plan and its matching labels')
    payloads = []
    for case in plan['cases']:
        options = shortlist(references['cases'][case['id']])
        if not options or not set(options) <= {row['service'] for row in case['telemetry']}:
            raise ValueError(f"No valid shortlist for {case['id']}")
        payloads.append({**case, 'candidate_pool': sorted(options)})
    constrained = {**plan, 'parent_plan_sha256': digest, 'shortlist_in_prompt': True,
                   'cases': payloads}
    with run_lock(args.out):
        put_frozen(args.out / 'plan.json', constrained)
        put_frozen(args.out / 'labels.json',
                   {'plan_sha256': fingerprint(constrained), 'cases': references['cases']})
    print(f"Prepared {len(payloads)} cases in {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, operation in [('replay', replay), ('prepare', prepare)]:
        command = commands.add_parser(name)
        for flag in ('plan', 'labels', 'out'):
            command.add_argument(f'--{flag}', type=Path, required=True)
        command.set_defaults(operation=operation)
        if name == 'replay':
            command.add_argument('--run', type=Path, required=True)
            command.add_argument('--source-policy', choices=('archive', 'strict-options'), default='archive')
            command.add_argument('--draws', type=int, default=4000)
    args = parser.parse_args()
    if getattr(args, 'draws', 1) < 1:
        parser.error('Draws must be positive')
    args.operation(args)


if __name__ == '__main__':
    main()
