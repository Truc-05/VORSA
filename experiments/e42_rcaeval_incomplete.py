"""Run a paired RCAEval RE2 study under frozen telemetry availability conditions."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd

from experiments import e41_rcaeval_multisource as re2
from experiments.e34_collective_reliability import fingerprint, read_json, run_lock, seed_for, write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e38_rcaeval import METRICS, put_frozen

PROTOCOL = {
    'version': 1,
    'seed': 2026,
    'window_seconds': re2.WINDOW,
    'model': 'qwen2.5:3b-instruct',
    'settings': {'temperature': .3, 'max_tokens': 256, 'num_ctx': 8192},
    'candidate_depth': 3,
    'minimum_metric_samples_per_window': 5,
    'minimum_empirical_metric_scale': 1e-9,
    'missing_metrics_category': 'cpu',
    'delayed_metrics_post_seconds': 30,
    'missing_logs_fraction_of_services': [1, 3],
    'partial_trace_fraction': [1, 2],
    'source_policy': 'archive',
}
CONDITIONS = {
    'complete': {},
    'missing-metrics': {'metrics': 'The CPU metric family is unavailable for every service.'},
    'delayed-metrics': {'metrics': 'Only the first 30 post-incident seconds of metrics have arrived.'},
    'missing-logs': {'logs': 'Log collection is unavailable for the listed service aliases.'},
    'partial-traces': {'traces': 'Only a fixed sample of half the trace identifiers is available.'},
}


def metric_table(frame, onset, cid):
    columns = sorted(c for c in frame if re.fullmatch(r'[A-Za-z0-9.-]+_[A-Za-z0-9_.-]+', c))
    services = sorted({c.split('_', 1)[0] for c in columns})
    if not services:
        raise ValueError('No service columns in metrics')
    random.Random(seed_for(cid, 'aliases')).shuffle(services)
    aliases = {name: f'S{i:02d}' for i, name in enumerate(services, 1)}
    values = frame[columns].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    before = values.loc[frame.time.between(onset - re2.WINDOW, onset, inclusive='left')]
    baseline = before.median()
    scale = pd.concat([1.4826 * before.sub(baseline).abs().median(), .05 * baseline.abs()], axis=1).max(axis=1)
    usable = (before.count() >= PROTOCOL['minimum_metric_samples_per_window']) & (
        scale >= PROTOCOL['minimum_empirical_metric_scale'])
    labels = {}
    for column in columns:
        _, metric = column.split('_', 1)
        labels[column] = next(
            (METRICS[word] for word in re.split(r'[_.-]', metric.lower()) if word in METRICS), 'other'
        )
    return aliases, values, baseline, scale, usable, labels


def metric_views(frame, onset, cid):
    aliases, values, baseline, scale, usable, labels = metric_table(frame, onset, cid)
    observations = {}
    for name, seconds in [('complete', re2.WINDOW),
                          ('delayed-metrics', PROTOCOL['delayed_metrics_post_seconds'])]:
        after = values.loc[frame.time.between(onset, onset + seconds, inclusive='left')]
        comparable = usable & (after.count() >= PROTOCOL['minimum_metric_samples_per_window'])
        changes = (after.median() - baseline).div(scale.where(comparable)).dropna()
        changes = changes[np.isfinite(changes)]
        observations[name] = changes
    observations['missing-metrics'] = observations['complete'].drop(
        [c for c in observations['complete'].index if labels[c] == PROTOCOL['missing_metrics_category']])
    output = {}
    for name, changes in observations.items():
        by_alias = defaultdict(list)
        for column, change in changes.items():
            by_alias[aliases[column.split('_', 1)[0]]].append((abs(change), labels[column], change))
        lines, signal = [], {}
        for alias, candidates in sorted(by_alias.items()):
            ordered = sorted(candidates, reverse=True)
            lines.append(f'{alias}: ' + ', '.join(f'{label} {shift:+.2f}' for _, label, shift in ordered[:3]))
            if ordered[0][0] > 0:
                signal[alias] = round(float(ordered[0][0]), 2)
                if not signal[alias]:
                    del signal[alias]
        output[name] = (lines, signal)
    return aliases, output


def reduce_logs(logs, aliases, cid):
    numerator, denominator = PROTOCOL['missing_logs_fraction_of_services']
    services = sorted(aliases.values())
    count = max(1, len(services) * numerator // denominator)
    removed = sorted(random.Random(seed_for(cid, 'missing logs')).sample(services, count))
    return logs.loc[~logs.alias.isin(removed)], removed


def reduce_traces(traces, cid):
    numerator, denominator = PROTOCOL['partial_trace_fraction']
    ids = traces.traceID.dropna().unique()
    allowed = {trace for trace in ids if int.from_bytes(
        hashlib.blake2b(f'{cid}|{trace}'.encode(), digest_size=8).digest(), 'big'
    ) % denominator < numerator}
    return traces.loc[traces.traceID.isin(allowed)]


def prepare_case(file, row):
    cid = row['id']
    frame = pd.read_parquet(file(f"{row['source_case']}/metrics.parquet"))
    aliases, metrics = metric_views(frame, row['onset'], cid)
    logs, traces = re2.read_events(file, row, aliases)
    partial_traces = reduce_traces(traces, cid)
    partial_logs, removed = reduce_logs(logs, aliases, cid)
    all_logs, incomplete_logs = (re2.event_summary(events, aliases) for events in (logs, partial_logs))
    all_traces, incomplete_traces = (
        re2.event_summary(re2.add_trace_callers(events), aliases, trace=True)
        for events in (traces, partial_traces)
    )
    for condition, changes in CONDITIONS.items():
        availability = {source: '' for source in re2.SOURCES}
        availability.update(changes)
        if condition == 'missing-logs':
            availability['logs'] += ' Unavailable aliases: ' + ', '.join(removed) + '.'
        source_data = {
            'metrics': metrics.get(condition, metrics['complete']),
            'logs': incomplete_logs if condition == 'missing-logs' else all_logs,
            'traces': incomplete_traces if condition == 'partial-traces' else all_traces,
        }
        case = {'id': cid, 'services': sorted(aliases.values()), 'availability': availability,
                'views': {source: data[0] for source, data in source_data.items()}}
        ref = {'gold': aliases.get(row['gold']), 'system': row['system'], 'group': row['group'],
               'signals': {source: data[1] for source, data in source_data.items()}}
        yield condition, case, ref


def placements(references, draws, depth):
    groups = [ref['group'] for ref in references.values()]
    records = {}
    for cid, ref in references.items():
        ranks = {source: sorted(scores, key=lambda a: (-scores[a], a))
                 for source, scores in ref['signals'].items()}
        ranks['rank_fusion'] = re2.fuse(ref['signals'])
        gold = ref['gold']
        union = sorted({a for s in re2.SOURCES for a in ranks[s][:depth]})
        records[cid] = {'group': ref['group'], 'system': ref['system'], 'gold': gold, 'rankings': ranks,
                        'top_source_union': union,
                        'top1_source_oracle_correct': gold is not None and
                        any(gold in ranks[s][:1] for s in re2.SOURCES)}
    samples = list(records.values())
    metrics = {method: {f'top{k}': intervals(groups, [r['gold'] in r['rankings'][method][:k]
                                                      for r in samples], draws)
                        for k in (1, depth)} for method in ('metrics', 'logs', 'traces', 'rank_fusion')}
    result = {'metrics': metrics, 'case_count': len(records), 'group_count': len(set(groups)),
              'top1_source_oracle': intervals(groups, [r['top1_source_oracle_correct'] for r in samples], draws),
              'source_top3_union_recall': intervals(groups, [r['gold'] in r['top_source_union']
                                                              for r in samples], draws),
              'source_union_mean_size': float(np.mean([len(r['top_source_union']) for r in samples])),
              'all_gold_in_inventory': sum(r['gold'] is not None for r in samples)}
    for name, k, is_correct in (
        ('top1_oracle_vs_metrics', 1, lambda r: r['top1_source_oracle_correct']),
        ('top3_union_vs_metrics', depth, lambda r: r['gold'] in r['top_source_union']),
        ('top1_fusion_vs_metrics', 1, lambda r: r['gold'] in r['rankings']['rank_fusion'][:1]),
        ('top3_fusion_vs_metrics', depth, lambda r: r['gold'] in r['rankings']['rank_fusion'][:depth]),
    ):
        delta = [int(is_correct(r)) - int(r['gold'] in r['rankings']['metrics'][:k]) for r in samples]
        result[name] = {**intervals(groups, delta, draws), 'rescued_cases': delta.count(1),
                        'rescued_groups': len({group for group, x in zip(groups, delta, strict=True) if x > 0}),
                        'harmed_cases': delta.count(-1)}
    result['cases'] = records
    return result


def evidence(args):
    source = {'revision': re2.REVISION}
    if args.local is None:
        from huggingface_hub import hf_hub_download

        def file(name):
            return Path(hf_hub_download(re2.REPO, name, repo_type='dataset', revision=re2.REVISION,
                                        cache_dir=args.cache, local_files_only=args.offline))
        source['repository'] = re2.REPO
    else:
        def file(name):
            return args.local / name
        source['snapshot'] = str(args.local.resolve())

    assignments, excluded = re2.split_index(pd.read_parquet(file('cases.parquet')), PROTOCOL['seed'])
    design = {'protocol': PROTOCOL, 'conditions': CONDITIONS, 'source': source,
              'assignments': assignments, 'excluded_cases': excluded}
    digest = fingerprint(design)
    with run_lock(args.directory):
        put_frozen(args.directory / 'design.json', design)
        selected = [r for r in assignments if r['split'] == args.split]
        cases = defaultdict(list)
        references = defaultdict(dict)
        for i, row in enumerate(selected, 1):
            try:
                for condition, case, ref in prepare_case(file, row):
                    cases[condition].append(case)
                    references[condition][case['id']] = ref
            except (KeyError, OSError, ValueError, TypeError) as exc:
                raise ValueError(f"Could not prepare {row['source_case']}: {exc}") from exc
            if i % 5 == 0 or i == len(selected):
                print(f'CPU evidence {i}/{len(selected)} cases', flush=True)
        results = {}
        for condition in CONDITIONS:
            root = args.directory / condition
            plan = {key: PROTOCOL[key] for key in ('model', 'settings', 'window_seconds')}
            plan.update(schema=2, split=args.split, condition=condition,
                        design_sha256=digest, cases=cases[condition])
            label_data = {'plan_sha256': fingerprint(plan), 'cases': references[condition]}
            with run_lock(root):
                put_frozen(root / f'{args.split}-plan.json', plan)
                put_frozen(root / f'{args.split}-labels.json', label_data)
            result = placements(references[condition], args.draws, PROTOCOL['candidate_depth'])
            results[condition] = result
        report = {'design_sha256': digest, 'split': args.split, 'protocol': PROTOCOL,
                  'draws': args.draws, 'results': results}
        path = args.directory / f'{args.split}-evidence-report.json'
        write_json(path, report)
        print(f'Report: {path}')
        for condition, values in results.items():
            extra = values['top3_union_vs_metrics']
            print(f"{condition}: additional Top-3 union coverage {extra['rescued_cases']} cases "
                  f"in {extra['rescued_groups']} groups", flush=True)


def run_stage(args):
    args.directory /= args.condition
    operation = re2.run if args.command == 'run' else re2.analyze
    operation(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('evidence', 'run', 'analyze'):
        command = commands.add_parser(name)
        command.add_argument('--directory', type=Path, default=Path('results/rcaeval/re2-incomplete'))
        command.add_argument('--split', choices=('dev', 'eval'), default='dev')
        if name != 'evidence':
            command.add_argument('--condition', choices=tuple(CONDITIONS), required=True)
            command.add_argument('--stage', choices=tuple(re2.ARMS) if name == 'run' else ('round0', 'debate'),
                                 required=True)
        if name != 'run':
            command.add_argument('--draws', type=int, default=4000)
    prep = commands.choices['evidence']
    prep.add_argument('--local', type=Path)
    prep.add_argument('--cache', type=Path)
    prep.add_argument('--offline', action='store_true')
    commands.choices['run'].add_argument('--ollama', default='http://localhost:11434')
    commands.choices['run'].add_argument('--timeout', type=int, default=360)
    commands.choices['run'].add_argument('--max-failures', type=int, default=3)
    commands.choices['analyze'].add_argument('--compare', nargs='+',
                                            choices=('centralized', 'independent', 'shared'), default=[])
    args = parser.parse_args()
    if any(getattr(args, name, 1) < 1 for name in ('timeout', 'max_failures', 'draws')):
        parser.error('Timeout, maximum failures and draws must be positive')
    if args.command == 'evidence':
        evidence(args)
    else:
        run_stage(args)


if __name__ == '__main__':
    main()
