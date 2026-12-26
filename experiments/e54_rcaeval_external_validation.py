"""Freeze and evaluate the E52 gate on a separate RCAEval RE3 cohort."""
import argparse
from collections import Counter
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd

from experiments import e41_rcaeval_multisource as re2
from experiments import e42_rcaeval_incomplete as evidence
from experiments import e51_rcaeval_review_triage as e51
from experiments import e52_rcaeval_selective_debate as e52
from experiments.e34_collective_reliability import fingerprint, read_json, run_lock
from experiments.e38_rcaeval import put_frozen
from experiments.e43_rcaeval_shortlist_rerank import prepare as shortlist_prepare

ROOT = Path('results/rcaeval/re3-external')
SYSTEMS = ('ob', 'tt')


def cohort(index):
    eligible = index[
        (index['suite'] == 'RE3') & index['system'].isin(SYSTEMS)
        & index['has_logs'].fillna(False) & index['has_traces'].fillna(False)
    ].sort_values('case')
    if Counter(eligible['system']) != dict.fromkeys(SYSTEMS, 30) or eligible['case'].duplicated().any():
        raise ValueError('Expected 30 unique eligible RE3 incidents in each specified system.')
    group_columns = ['system', 'root_cause_service', 'fault']
    groups = eligible.groupby(group_columns)['repetition']
    if len(groups) != 18 or not groups.size().between(3, 6).all() or not groups.size().eq(groups.nunique()).all():
        raise ValueError('Expected 18 fault-service groups with three to six unique repetitions each.')
    rows = []
    for row in eligible.to_dict('records'):
        name = row['case']
        if not re.fullmatch(r're3(?:ob|tt)_[A-Za-z0-9.-]+_f[1-5]_\d+', name):
            raise ValueError(f'Unexpected RE3 case: {name}')
        rows.append({
            'id': fingerprint(('RE3', evidence.PROTOCOL['seed'], name))[:20],
            'group': fingerprint((evidence.PROTOCOL['seed'], tuple(row[key] for key in group_columns)))[:20],
            'system': row['system'], 'source_case': name,
            'gold': row['root_cause_service'], 'onset': int(row['inject_time']),
        })
    return rows


def freeze(args):
    original = read_json(args.checkpoint)
    if original['protocol'] != e51.PROTOCOL:
        raise ValueError('Use the original E51 checkpoint.')
    previous = read_json(args.re2_report)
    if previous['frozen_sha256'] != fingerprint(original) or previous['incidents'] != 132:
        raise ValueError('Use the original 132-incident E51 report from the chosen checkpoint.')
    source = {'dataset': re2.REPO, 'revision': re2.REVISION}
    protocol = {'version': 1, 'suite': 'RE3', 'systems': list(SYSTEMS), 'observations_per_system': 30,
                'eligibility': 'all cases with metrics, logs and traces in both systems',
                'primary_comparator': e52.TELEMETRY,
                'source': source, 'telemetry': evidence.PROTOCOL, 'selective_policy': e52.PROTOCOL,
                'e51_checkpoint_sha256': fingerprint(original), 're2_report_sha256': fingerprint(previous)}
    with run_lock(args.directory):
        put_frozen(args.directory / 'external-protocol.json', protocol)

    if args.local is None:
        from huggingface_hub import hf_hub_download

        def fetch(name):
            return hf_hub_download(re2.REPO, name, repo_type='dataset', revision=re2.REVISION,
                                   cache_dir=args.cache, local_files_only=args.offline)
    else:
        def fetch(name):
            return args.local / name

    rows = cohort(pd.read_parquet(fetch('cases.parquet')))
    if set(original['development_groups']) & {row['group'] for row in rows}:
        raise ValueError('An RE3 fault-service group overlaps E51 development.')
    prior = previous['per_incident']
    if ({row['group'] for row in prior} & {row['group'] for row in rows}
            or {row['id'] for row in prior} & {row['id'] for row in rows}):
        raise ValueError('RE3 must be disjoint from the prior RE2 evaluation.')
    cases, refs = [], {}
    for i, row in enumerate(rows, 1):
        try:
            views = {name: (case, ref) for name, case, ref in evidence.prepare_case(fetch, row)}
            case, ref = views[e51.PROTOCOL['condition']]
        except Exception as exc:
            raise ValueError(f"Could not prepare external case {row['source_case']}: {exc}") from exc
        cases.append(case)
        refs[case['id']] = ref
        if i % 5 == 0:
            print(f'Prepared RE3 telemetry {i}/{len(rows)}', flush=True)

    e43_src = args.directory / 'delayed-metrics'
    e43_dest = args.directory / 'top3'
    plan = {key: evidence.PROTOCOL[key] for key in e51.INFERENCE_FIELDS}
    if plan != original['inference_settings']:
        raise ValueError('RE3 inference settings must match frozen E51 settings.')
    plan.update(schema=2, split='eval', condition=e51.PROTOCOL['condition'],
                design_sha256=fingerprint(protocol), cases=cases)
    with run_lock(e43_src):
        put_frozen(e43_src / 'eval-plan.json', plan)
        put_frozen(e43_src / 'eval-labels.json', {'plan_sha256': fingerprint(plan), 'cases': refs})
    shortlist_prepare(SimpleNamespace(source=e43_src, directory=e43_dest, split='eval'))
    with run_lock(args.directory / 'transfer'):
        put_frozen(args.directory / 'transfer' / 'frozen.json', {
            **original, 'study_sha256': e51.load_study(e43_dest),
            'external_design_sha256': fingerprint(protocol), 'parent_checkpoint_sha256': fingerprint(original),
        })
    print(f'Frozen RE3 plan at {e43_dest}. Complete debate requires {9 * len(cases)} scheduled calls.')


def evaluate(args):
    target = args.directory / 'top3'
    out = args.directory / 'transfer'
    protocol = read_json(args.directory / 'external-protocol.json')
    state = read_json(out / 'frozen.json')
    if (state.get('external_design_sha256') != fingerprint(protocol)
            or state.get('parent_checkpoint_sha256') != protocol['e51_checkpoint_sha256']):
        raise ValueError('Use the frozen RE3 transfer checkpoint.')
    original_plan = read_json(args.directory / 'delayed-metrics' / 'eval-plan.json')
    plan, refs = e51.load_split(target, 'eval')
    if (original_plan['design_sha256'] != fingerprint(protocol)
            or plan['source_plan_sha256'] != fingerprint(original_plan)
            or Counter(ref['system'] for ref in refs.values()) != dict.fromkeys(SYSTEMS, 30)):
        raise ValueError('RE3 source, ranking plan and labels must match the frozen cohort.')
    e51.evaluate(SimpleNamespace(directory=target, out=out))
    report = e52.replay(read_json(out / 'eval-report.json'))
    report['protocol'] = {**report['protocol'], 'status': 'separate-cohort validation with a simulated inference budget'}
    report['external_protocol_sha256'] = fingerprint(protocol)
    report['primary_comparator'] = protocol['primary_comparator']
    selective = set(report['review_ids'][e52.SELECTIVE_PIER])
    full = set(report['review_ids'][e52.FULL_PIER])
    report['selective_vs_full_review_overlap'] = len(selective & full)
    with run_lock(out):
        put_frozen(out / 'selective-external.json', report)
    print(f'Selective-policy report: {out / "selective-external.json"}')
    for name, values in report['results'].items():
        print(name, 'wrong left:', values['wrong_left_unreviewed'], 'calls:', values['simulated_model_calls'])
    for name, contrast in report['selective_pier_minus_comparator'].items():
        lo, hi = contrast['ci95_per_100_incidents']
        print(f"Selective VORSA vs {name}: {contrast['fewer_wrong_left_unreviewed']:+d} fewer unreviewed errors "
              f"(95% CI per 100 incidents: [{lo:+.2f}, {hi:+.2f}])")
    print(f'Selective and full VORSA queues share {len(selective & full)}/{len(full)} review slots.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name, operation in [('prepare', freeze), ('evaluate', evaluate)]:
        sub = subs.add_parser(name)
        sub.add_argument('--directory', type=Path, default=ROOT)
        sub.set_defaults(operation=operation)
    prep = subs.choices['prepare']
    prep.add_argument('--checkpoint', type=Path, default=e51.OUTPUT / 'frozen.json')
    prep.add_argument('--re2-report', type=Path, default=e51.OUTPUT / 'eval-report.json')
    prep.add_argument('--local', type=Path, help='Local copy of the pinned RCAEval snapshot.')
    prep.add_argument('--cache', type=Path)
    prep.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    args.operation(args)


if __name__ == '__main__':
    main()
