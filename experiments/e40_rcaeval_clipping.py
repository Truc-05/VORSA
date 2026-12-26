"""Run the paired clipping check on the 45 frozen RCAEval development cases."""
import argparse
from pathlib import Path

import pandas as pd

from experiments.e34_collective_reliability import fingerprint, read_json, run_lock, seed_for
from experiments.e35_reviewer_audit import intervals
from experiments.e38_rcaeval import put_frozen, telemetry


def read_base(root):
    plan = read_json(root / 'shortlist-dev/plan.json')
    labels = read_json(root / 'shortlist-dev/labels.json')
    design = read_json(root / 'design.json')
    if (labels['plan_sha256'] != fingerprint(plan) or plan['design_sha256'] != fingerprint(design)
            or plan['split'] != 'dev' or not plan['shortlist_in_prompt']):
        raise ValueError('Use the original frozen RCAEval shortlist development design')
    if len(plan['cases']) != 45:
        raise ValueError('This paired comparison requires the original 45 development cases')
    return plan, labels, design


def metrics_path(source, case, cache):
    name = f'{case}/metrics.parquet'
    if 'local_snapshot' in source:
        return Path(source['local_snapshot']) / name
    from huggingface_hub import hf_hub_download

    return hf_hub_download(source['repository'], name, repo_type='dataset',
                           revision=source['revision'], cache_dir=cache, local_files_only=True)


def visible_ranks(rows, shortlist):
    """Replay the max-absolute-shift baseline using only the displayed values."""
    values = {row['service']: max(abs(value) for _, value in row['changes'])
              for row in rows if row['service'] in shortlist and row['changes']}
    ranks = sorted(values, key=lambda alias: (-values[alias], alias))
    maximum = max(values.values(), default=None)
    return ranks, [alias for alias in ranks if values[alias] == maximum]


def contrast(groups, treatment, control, draws):
    return intervals(groups, [a-b for a, b in zip(treatment, control, strict=True)], draws)


def telemetry_summary(records, draws):
    groups = [r['group'] for r in records]
    names = ('full', 'clipped_prompt', 'uncapped_prompt')
    exact, expected = {}, {}
    for name in names:
        exact[name] = [int(r['gold'] in r['ranks'][name][:1]) for r in records]
        if name != 'full':
            expected[name] = [int(r['gold'] in r['ties'][name])/len(r['ties'][name])
                              if r['ties'][name] else 0. for r in records]
    return {
        'accuracy': {
            name: {'correct': sum(exact[name]), 'top1': intervals(groups, exact[name], draws),
                   **({'tied_top1_cases': sum(len(r['ties'][name]) > 1 for r in records),
                       'uniform_tie_top1': intervals(groups, expected[name], draws)}
                      if name in expected else {})}
            for name in names
        },
        'uncapping_prompt_values_top1': contrast(groups, exact['uncapped_prompt'], exact['clipped_prompt'], draws),
        'uncapping_prompt_values_uniform_ties': contrast(
            groups, expected['uncapped_prompt'], expected['clipped_prompt'], draws),
        'clipped_vs_full_top1': contrast(groups, exact['clipped_prompt'], exact['full'], draws),
    }


def prepare(args):
    plan, labels, design = read_base(args.directory)
    design_cases = {row['id']: row for row in design['assignments'] if row['split'] == 'dev'}
    cases, records = [], []
    for case in plan['cases']:
        cid = case['id']
        entry = design_cases[cid]
        reference = labels['cases'][cid]
        frame = pd.read_parquet(metrics_path(design['source'], entry['source_case'], args.cache))
        raw, aliases, rank = telemetry(frame, entry['onset'], seed_for(design['seed'], cid), clip=None)
        clipped = [{**row, 'changes': [[metric, max(-25., min(25., value))]
                                       for metric, value in row['changes']]} for row in raw]
        if (clipped != case['telemetry'] or rank != reference['robust_shift_rank']
                or aliases.get(entry['gold_service']) != reference['gold']
                or sorted(rank[:3]) != case['candidate_pool']):
            raise ValueError(f'Uncapped telemetry does not reproduce the frozen clipped case {cid}')
        clipped_rank, clipped_ties = visible_ranks(case['telemetry'], case['candidate_pool'])
        uncapped_rank, uncapped_ties = visible_ranks(raw, case['candidate_pool'])
        cases.append({**case, 'telemetry': raw})
        records.append({
            'case': cid, 'group': reference['group'], 'gold': reference['gold'],
            'prompt_values_changed': raw != case['telemetry'],
            'ranks': {'full': rank[:3], 'clipped_prompt': clipped_rank, 'uncapped_prompt': uncapped_rank},
            'ties': {'clipped_prompt': clipped_ties, 'uncapped_prompt': uncapped_ties},
        })
    child = {**plan, 'parent_plan_sha256': fingerprint(plan), 'telemetry_clip': None, 'cases': cases}
    with run_lock(args.out):
        put_frozen(args.out / 'plan.json', child)
        put_frozen(args.out / 'labels.json',
                   {'plan_sha256': fingerprint(child), 'cases': labels['cases']})
        put_frozen(args.out / 'telemetry-comparison.json', {
            'clipped_plan_sha256': fingerprint(plan), 'uncapped_plan_sha256': fingerprint(child),
            'cases': len(records), 'scenarios': len({r['group'] for r in records}),
            'prompt_values_changed': sum(r['prompt_values_changed'] for r in records),
            'summary': telemetry_summary(records, args.draws), 'records': records,
        })
    print(f'Prepared {len(cases)} paired cases in {args.out}')


def indexed_rows(path, digest):
    report = read_json(path)
    if report['plan_sha256'] != digest or report['source_scoring_policy'] != 'archive':
        raise ValueError(f'Report {path} does not match the frozen protocol')
    rows = {r['case']: r for r in report['case_results']}
    if len(rows) != 45 or len(report['case_results']) != 45:
        raise ValueError(f'Report {path} must contain all 45 cases exactly once')
    return rows


def compare(args):
    original, _, _ = read_base(args.directory)
    new = read_json(args.paired / 'plan.json')
    diagnostic = read_json(args.paired / 'telemetry-comparison.json')
    old_digest, new_digest = fingerprint(original), fingerprint(new)
    if (diagnostic['clipped_plan_sha256'] != old_digest or diagnostic['uncapped_plan_sha256'] != new_digest
            or new['parent_plan_sha256'] != old_digest):
        raise ValueError('The telemetry comparison does not match the two plans')
    if (any(new[k] != original[k] for k in ('roster', 'settings', 'design_sha256', 'shortlist_in_prompt'))
            or [{k: v for k, v in case.items() if k != 'telemetry'} for case in original['cases']]
            != [{k: v for k, v in case.items() if k != 'telemetry'} for case in new['cases']]):
        raise ValueError('Both runs must use the same cases, shortlist, models and generation settings')
    old_rows = indexed_rows(args.directory / 'shortlist-dev/report.json', old_digest)
    new_rows = indexed_rows(args.paired / 'report.json', new_digest)
    anchor_rows = {r['case']: r for r in diagnostic['records']}
    ids = [case['id'] for case in original['cases']]
    if set(ids) != set(old_rows) or set(ids) != set(new_rows) or set(ids) != set(anchor_rows):
        raise ValueError('Case mismatch between the paired reports')
    groups = [old_rows[c]['group'] for c in ids]
    for cid in ids:
        old, new_row, anchor = old_rows[cid], new_rows[cid], anchor_rows[cid]
        if (old['group'] != new_row['group'] or old['gold'] != new_row['gold']
                or anchor['gold'] != old['gold'] or 'rca|'+anchor['group'] != old['group']
                or old['rankings']['telemetry'] != anchor['ranks']['full']
                or new_row['rankings']['telemetry'] != anchor['ranks']['full']):
            raise ValueError(f'Label, scenario or telemetry shortlist mismatch in {cid}')

    def hits(rows, method):
        return [int(rows[c]['gold'] in rows[c]['rankings'][method][:1]) for c in ids]

    anchor = hits(old_rows, 'telemetry')
    result = {}
    for method in ('history_vote_count', 'pier'):
        clipped, raw = hits(old_rows, method), hits(new_rows, method)
        result[method] = {
            'clipped_correct': sum(clipped), 'uncapped_correct': sum(raw),
            'uncapped_vs_clipped': contrast(groups, raw, clipped, args.draws),
            'uncapped_vs_full_telemetry': contrast(groups, raw, anchor, args.draws),
            'uncapped_rescues_vs_telemetry': sum(a > b for a, b in zip(raw, anchor, strict=True)),
            'uncapped_harms_vs_telemetry': sum(a < b for a, b in zip(raw, anchor, strict=True)),
        }
    raw_pier, raw_history = hits(new_rows, 'pier'), hits(new_rows, 'history_vote_count')
    put_frozen(args.out, {
        'cases': len(ids), 'scenarios': len(set(groups)),
        'clipped_plan_sha256': old_digest, 'uncapped_plan_sha256': new_digest,
        'telemetry': diagnostic['summary'], 'paired_methods': result,
        'uncapped_pier_vs_history': contrast(groups, raw_pier, raw_history, args.draws),
    })
    print(f'Wrote paired clipping report to {args.out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, func in [('prepare', prepare), ('compare', compare)]:
        cmd = sub.add_parser(name)
        cmd.add_argument('--directory', type=Path, default=Path('results/rcaeval/re1'))
        cmd.add_argument('--out', type=Path, required=True)
        cmd.add_argument('--draws', type=int, default=4000)
        cmd.set_defaults(func=func)
        if name == 'prepare':
            cmd.add_argument('--cache', type=Path)
        else:
            cmd.add_argument('--paired', type=Path, required=True)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('Draws must be positive')
    args.func(args)


if __name__ == '__main__':
    main()
