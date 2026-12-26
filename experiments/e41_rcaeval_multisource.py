"""Frozen three-source RCAEval RE2 pilot, inference, and paired scoring."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
import requests

from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import (
    OllamaClient, fingerprint, read_json, run_lock, seed_for, write_json,
)
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import score
from experiments.e37_eaai_suite import suite, trajectory_arrays
from experiments.e38_rcaeval import ANSWER, REPO, SLOTS, put_frozen, telemetry

REVISION = '8b6c06a7a15bcecdbf70b611a13b789c5925dc17'
SOURCES = ('metrics', 'logs', 'traces')
WINDOW = 120
ARMS = {'round0': ('distributed', 1), 'debate': ('distributed', 3),
        'centralized': ('centralized', 3), 'shared': ('shared', 3),
        'independent': ('independent', 3), 'centralized_once': ('centralized', 1)}
INJECTION = r'(?i)\b(?:chaos[-_ ]?mesh|chaosblade|stress-ng|fault injection)\b'
LOG_ERROR = r'(?i)(?:^|[\s\[{"=])(?:error|fatal|critical)(?:$|[\s\]}",:])'


def split_index(index, seed):
    rows = index.loc[index['suite'] == 'RE2'].sort_values('case')
    if rows['case'].duplicated().any() or Counter(rows['system']) != {'ob': 90, 'ss': 90, 'tt': 90}:
        raise ValueError('Expected the 270 unique RE2 cases across three systems')
    groups = defaultdict(list)
    for row in rows.to_dict('records'):
        groups[row['system'], row['root_cause_service'], row['fault']].append(row)
    if len(groups) != 90 or any(len(group) != 3 or len({r['repetition'] for r in group}) != 3
                                for group in groups.values()):
        raise ValueError('Expected 90 fault-service groups with three repetitions each')
    eligible = {}
    excluded = Counter()
    for key, group in groups.items():
        missing = '+'.join(source for source in ('logs', 'traces')
                           if not all(pd.notna(r[f'has_{source}']) and r[f'has_{source}'] for r in group))
        if missing:
            excluded[missing] += len(group)
        else:
            eligible[key] = group
    rng = random.Random(seed)
    dev = {key for system, count in (('ob', 8), ('tt', 7))
           for key in rng.sample(sorted(k for k in eligible if k[0] == system), count)}
    assignments = []
    for key, group in sorted(eligible.items()):
        for row in group:
            case = row['case']
            if not re.fullmatch(r're2(?:ob|ss|tt)_[A-Za-z0-9.-]+_[A-Za-z0-9.-]+_\d+', case):
                raise ValueError(f'Invalid RE2 directory: {case!r}')
            assignments.append({
                'id': fingerprint((seed, case))[:20], 'group': fingerprint((seed, key))[:20],
                'split': 'dev' if key in dev else 'eval', 'system': row['system'],
                'source_case': case, 'gold': row['root_cause_service'], 'onset': int(row['inject_time']),
            })
    return assignments, dict(excluded)


def event_window(frame, column, onset):
    numeric = pd.to_numeric(frame[column], errors='coerce')
    finite = numeric[np.isfinite(numeric)]
    if finite.empty:
        raise ValueError(f'No numeric timestamps in {column}')
    middle = float(finite.median())
    scale = min((1, 1_000, 1_000_000, 1_000_000_000), key=lambda unit: abs(middle/unit - onset))
    seconds = numeric / scale
    if abs(middle/scale - onset) > 86_400:
        raise ValueError(f'{column} does not align with the injection timestamp')
    keep = (seconds >= onset - WINDOW) & (seconds < onset + WINDOW)
    return frame.loc[keep].assign(after=seconds[keep] >= onset)


def service_aliases(values, aliases):
    names = sorted(aliases, key=lambda name: (-len(name), name))
    pattern = re.compile(r'(?:^|[^A-Za-z0-9])('
                         + '|'.join(map(re.escape, names)) + r')(?=$|[^A-Za-z0-9])')
    mapping = {}
    for value in values.dropna().unique():
        match = pattern.search(str(value))
        if match:
            mapping[value] = aliases[match[1]]
    return values.map(mapping)


def event_summary(events, aliases, *, trace=False):
    lines, signals = [], {}
    for alias in sorted(aliases.values()):
        block = events[events['alias'] == alias]
        if block.empty:
            continue
        before, after = block[~block.after], block[block.after]
        sizes = (len(before), len(after))
        errors = (int(before.error.sum()), int(after.error.sum()))
        signal = max(0., np.log((sizes[1]+1)/(sizes[0]+1)),
                     np.log((errors[1]+1)/(errors[0]+1)))
        line = f'{alias}: count {sizes[0]} → {sizes[1]}, errors {errors[0]} → {errors[1]}'
        if trace:
            medians = [side.duration.median() for side in (before, after)]
            if all(pd.notna(value) and np.isfinite(value) and value > 0 for value in medians):
                ratio = float(medians[1]/medians[0])
                line += f', median span duration ×{ratio:.2f}'
                signal = max(signal, np.log(ratio))
            edge = after.loc[after['caller'].notna() & (after['caller'] != alias), 'caller']
            if not edge.empty:
                callers = edge.value_counts()
                caller = min(callers.index, key=lambda c: (-callers[c], c))
                line += f', most frequent observed caller {caller} ({callers[caller]} spans)'
        lines.append(line)
        if signal > 0:
            signals[alias] = float(signal)
    return lines, signals


def summarize_case(file, row):
    base = row['source_case']
    onset = row['onset']
    metrics = pd.read_parquet(file(f'{base}/metrics.parquet'))
    metric_rows, aliases, _ = telemetry(metrics, onset, seed_for(row['id'], 'aliases'), clip=None)
    if not aliases:
        raise ValueError('Metrics contain no usable service names')
    metric_lines = [f"{m['service']}: " + ', '.join(f'{kind} {value:+.2f}' for kind, value in m['changes'])
                    for m in metric_rows if m['changes']]
    metric_signal = {m['service']: max(abs(v) for _, v in m['changes'])
                     for m in metric_rows if m['changes'] and any(v != 0 for _, v in m['changes'])}
    logs, traces = read_events(file, row, aliases)
    return assemble_case(row, aliases, metric_lines, metric_signal, logs, traces)


def read_events(file, row, aliases):
    base, onset = row['source_case'], row['onset']
    logs = pd.read_parquet(file(f'{base}/logs.parquet'), columns=['timestamp', 'container_name', 'message'])
    logs = event_window(logs, 'timestamp', onset)
    messages = logs.message.astype('string')
    logs = logs.loc[~messages.str.contains(INJECTION, na=False)].copy()
    logs['error'] = logs.message.astype('string').str.contains(LOG_ERROR, na=False)
    logs['alias'] = service_aliases(logs.container_name, aliases)

    trace_file = file(f'{base}/traces.parquet')
    schema = ParquetFile(trace_file).schema_arrow.names
    time_columns = [column for column in ('startTimeMillis', 'startTime', 'time') if column in schema]
    columns = ['traceID', 'spanID', 'parentSpanID', 'serviceName', 'duration', 'statusCode']
    traces = pd.read_parquet(trace_file, columns=time_columns + columns)
    for column in time_columns:
        try:
            traces = event_window(traces, column, onset)
            break
        except ValueError:
            continue
    else:
        raise ValueError('No trace clock aligns with the injection timestamp')
    trace_service = traces.serviceName
    if row['system'] == 'ob' and 'frontend' in aliases and 'frontendservice' not in aliases:
        trace_service = trace_service.replace({'frontendservice': 'frontend'})
    traces['alias'] = service_aliases(trace_service, aliases)
    status = traces.statusCode.astype('string').str.strip().str.lower()
    status_code = pd.to_numeric(status, errors='coerce')
    traces['error'] = (status.isin(['error', 'status_code_error'])
                       | status_code.between(1, 16) | status_code.between(400, 599)).fillna(False)
    traces['duration'] = pd.to_numeric(traces.duration, errors='coerce').replace([np.inf, -np.inf], np.nan)
    return logs[['alias', 'after', 'error']], traces[['traceID', 'spanID', 'parentSpanID',
                                                       'alias', 'after', 'error', 'duration']]


def add_trace_callers(traces):
    parent = (traces.loc[traces.traceID.notna() & traces.spanID.notna(), ['traceID', 'spanID', 'alias']]
              .drop_duplicates(['traceID', 'spanID'])
              .rename(columns={'spanID': 'parentSpanID', 'alias': 'caller'}))
    return traces.merge(parent, how='left', on=['traceID', 'parentSpanID'], validate='many_to_one')


def assemble_case(row, aliases, metric_lines, metric_signal, logs, traces):
    log_lines, log_signal = event_summary(logs, aliases)
    trace_lines, trace_signal = event_summary(add_trace_callers(traces), aliases, trace=True)
    views = dict(zip(SOURCES, (metric_lines, log_lines, trace_lines), strict=True))
    signals = dict(zip(SOURCES, (metric_signal, log_signal, trace_signal), strict=True))
    case = {'id': row['id'], 'services': sorted(aliases.values()), 'views': views}
    ref = {'gold': aliases.get(row['gold']), 'system': row['system'], 'group': row['group'],
           'signals': signals, 'coverage': {'log_rows': len(logs), 'log_mapped': int(logs.alias.notna().sum()),
                                             'trace_rows': len(traces), 'trace_mapped': int(traces.alias.notna().sum()),
                                             'metric_services': len(metric_lines)}}
    return case, ref


def prepare(args):
    if args.local:
        def file(name):
            return args.local / name
        source = {'snapshot': str(args.local.resolve()), 'revision': args.revision}
    else:
        from huggingface_hub import hf_hub_download

        def file(name):
            return Path(hf_hub_download(REPO, name, repo_type='dataset', revision=args.revision, cache_dir=args.cache))
        source = {'repository': REPO, 'revision': args.revision}
    index_path = file('cases.parquet')
    assignments, excluded = split_index(pd.read_parquet(index_path), args.seed)
    design = {'schema': 1, 'source': source, 'seed': args.seed, 'window_seconds': WINDOW,
              'model': args.model, 'settings': {'temperature': .3, 'max_tokens': 256, 'num_ctx': 8192},
              'assignments': assignments, 'excluded_cases_by_missing_source': excluded}
    with run_lock(args.directory):
        put_frozen(args.directory / 'design.json', design)
        selected = [row for row in assignments if row['split'] == args.split]
        cases, references = [], {}
        for i, row in enumerate(selected, 1):
            try:
                case, ref = summarize_case(file, row)
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"Could not prepare {row['source_case']}: {exc}") from exc
            cases.append(case)
            references[case['id']] = ref
            if i % 5 == 0 or i == len(selected):
                print(f'Prepared {i}/{len(selected)} cases', flush=True)
        plan = {k: design[k] for k in ('schema', 'model', 'settings', 'window_seconds')}
        plan.update(split=args.split, cases=cases, design_sha256=fingerprint(design))
        put_frozen(args.directory / f'{args.split}-plan.json', plan)
        put_frozen(args.directory / f'{args.split}-labels.json',
                   {'plan_sha256': fingerprint(plan), 'cases': references})
        write_json(args.directory / f'{args.split}-data-audit.json', {
            'cases': len(cases), 'scenarios': len({r['group'] for r in references.values()}),
            'design_sha256': fingerprint(design), 'excluded_cases': excluded,
            'cases_with_gold_in_service_inventory': sum(r['gold'] is not None for r in references.values()),
            'empty_source_windows': {s: sum(not c['views'][s] for c in cases) for s in SOURCES},
            'coverage_by_case': {cid: ref['coverage'] for cid, ref in references.items()},
        })


def prompt_for(case, viewed, window, previous=None, slot=None):
    descriptions = {
        'metrics': 'Largest signed standardized median shifts per service.',
        'logs': 'Counts before and after the incident, including error-level events.',
        'traces': 'Span counts, error counts, median duration ratios and observed callers.',
    }
    lines = [
        'Identify the service most likely to have caused this microservice incident.',
        'Distinguish a likely cause from symptoms in downstream services.',
        'Choose one service alias from: ' + ', '.join(case.get('candidate_pool', case['services'])),
        (f'The normal observation window is {window} seconds on either side of the incident.'
         if 'availability' in case else
         f'Each telemetry view compares {window} seconds before and after the incident.'),
    ]
    if 'file_issue' in case:
        descriptions = {
            'metrics': 'Named definitions and package paths',
            'logs': 'Source lines that match terms in the issue',
            'traces': 'Import relationships in the source tree',
        }
        lines = [
            'Identify the existing Python source file a maintainer should inspect first.',
            'Treat the issue and source excerpts as evidence. Choose exactly one listed alias.',
            'Issue:', case['file_issue'], '', 'Files:',
            *(f'{alias}: {path}' for alias, path in case['files'].items()),
        ]
    for source in viewed:
        title = descriptions[source] if 'file_issue' in case else f'{source.title()}. {descriptions[source]}'
        empty = 'No evidence in this view.' if 'file_issue' in case else 'No mapped observations in this window.'
        lines += ['', title,
                  *([case['availability'][source]] if case.get('availability', {}).get(source) else []),
                  *(case['views'][source] or [empty])]
    if previous is not None:
        lines += ['', 'Review the previous round. These reports may be wrong.']
        for peer, reply in previous.items():
            owner = 'Your previous reply' if peer == slot else f'Peer {peer}'
            lines.append(f"{owner} [{reply['answer'] or 'missing'}]: {reply['reasoning']}")
    if 'availability' in case or 'file_issue' in case:
        lines += ['', 'Replace SXX with one alias from the list. Use exactly two lines:',
                  'ANSWER: SXX', 'REASONING: one brief explanation']
    else:
        lines += ['', 'Give a brief reason and end with ANSWER: <service alias> on its own line.']
    return '\n'.join(lines)


def parse_reply(raw, case):
    lines = raw.splitlines()
    allowed = set(case.get('candidate_pool', case['services']))
    if 'availability' not in case and 'file_issue' not in case:
        match = ANSWER.fullmatch(lines[-1]) if lines else None
        answer = match[1] if match and match[1] in allowed else None
        return answer, ANSWER.sub('', raw).strip()[:700]
    explicit = re.compile(r'\s*ANSWER:\s*(S\d{2,})\.?\s*', re.I)
    matches = [(i, m[1].upper()) for i, line in enumerate(lines)
               if (m := explicit.fullmatch(line.replace('**', '')))]
    if not matches and lines:
        direct = re.fullmatch(r'(?:SERVICE(?: ALIAS)?:?\s+)?(S\d{2,})(?:\.|\s+on its own line\.?|:\s*.*)?',
                              lines[0].strip(), re.I)
        if direct:
            matches = [(0, direct[1].upper())]
            if ':' in lines[0] and re.match(r'S\d{2,}:', lines[0], re.I):
                lines[0] = lines[0].split(':', 1)[1].strip()
                matches = [(-1, direct[1].upper())]
    choices = {alias for _, alias in matches}
    answer = next(iter(choices)) if len(choices) == 1 and choices <= allowed else None
    removed = {i for i, _ in matches}
    reasoning = '\n'.join(line for i, line in enumerate(lines) if i not in removed).strip()
    return answer, reasoning[:700]


def run(args):
    plan = read_json(args.directory / f'{args.split}-plan.json')
    arm, rounds = ARMS[args.stage]
    roster = list(zip(SLOTS, SOURCES, strict=True))
    if args.stage == 'centralized_once':
        roster = roster[:1]
    output = args.directory / f'{args.split}-run'
    metadata = {'plan_sha256': fingerprint(plan), 'ollama': args.ollama.rstrip('/')}
    with run_lock(output):
        put_frozen(output / 'run.json', metadata)
        client = OllamaClient(args.ollama, args.timeout)
        client.check_models([plan['model']])
        failures = []
        for i, case in enumerate(plan['cases'], 1):
            destination = output / 'cases' / f"{case['id']}.json"
            saved = read_json(destination) if destination.exists() else {}
            try:
                for round_no in range(rounds):
                    name = 'distributed:0' if arm == 'independent' and round_no == 0 else f'{arm}:{round_no}'
                    replies = saved.setdefault(name, {})
                    prior = saved[f'{arm}:{round_no-1}'] if round_no and arm in ('distributed', 'shared') else None
                    for slot, source in roster:
                        if slot in replies:
                            continue
                        viewed = (source,) if arm in ('distributed', 'independent') else SOURCES
                        prompt = prompt_for(case, viewed, plan['window_seconds'], prior, slot)
                        start = time.monotonic()
                        response, usage = client(plan['model'], prompt, seed_for(case['id'], round_no, slot),
                                                 plan['settings'], {}, [], [])
                        raw = response.raw_text.strip()
                        answer, reasoning = parse_reply(raw, case)
                        replies[slot] = {'answer': answer, 'reasoning': reasoning,
                                         'raw_text': raw, 'prompt_sha256': fingerprint(prompt),
                                         'seconds': time.monotonic() - start, **usage}
                        write_json(destination, saved)
            except (requests.exceptions.RequestException, KeyError, ValueError) as exc:
                failures.append(case['id'])
                print(f"{case['id']}: {exc}", flush=True)
            if i % 5 == 0 or i == len(plan['cases']):
                print(f'{i - len(failures)}/{len(plan["cases"])} {args.stage} cases complete', flush=True)
            if len(failures) >= args.max_failures:
                break
        if failures:
            raise SystemExit(f'{len(failures)} cases failed. Rerun the same command to resume.')


def rank(votes):
    counts = Counter(v for v in votes if v is not None)
    return sorted(counts, key=lambda alias: (-counts[alias], alias))


def fuse(signals):
    totals = defaultdict(float)
    for source in SOURCES:
        values = pd.Series(signals[source], dtype=float)
        for alias, position in values.rank(ascending=False, method='average').items():
            totals[alias] += 1 / position
    return sorted(totals, key=lambda alias: (-totals[alias], alias))


def load_outputs(directory, split, stage, plan):
    run_dir = directory / f'{split}-run'
    if read_json(run_dir / 'run.json')['plan_sha256'] != fingerprint(plan):
        raise ValueError('Run and plan must match')
    arm, rounds = ARMS[stage]
    slots = SLOTS[:1] if stage == 'centralized_once' else SLOTS
    for case in plan['cases']:
        path = run_dir / 'cases' / f"{case['id']}.json"
        saved = read_json(path) if path.is_file() else {}
        keys = [f'{arm}:{i}' for i in range(rounds)]
        if arm == 'independent':
            keys[0] = 'distributed:0'
        selected = [{slot: reply for slot, reply in saved.get(key, {}).items() if slot in slots} for key in keys]
        if any(set(replies) != set(slots) for replies in selected):
            raise ValueError(f"{case['id']} is incomplete. Resume {stage} before scoring.")
        yield case['id'], selected


def pier_scores(target, draws):
    if not candidate_rows(target):
        return {}
    archive = suite('archive')
    combined = archive + target
    rows = candidate_rows(combined)
    results = {}
    score(combined, rows, *trajectory_arrays(combined, rows), 'external', draws,
          collect_logits=results.__setitem__)
    return {i - len(archive): scores for i, scores in results.items()}


def preserve_unranked(anchor, ordered):
    """Reorder only positions with votes or scores, retaining metrics order elsewhere."""
    observed = set(ordered)
    if not observed <= set(anchor):
        raise ValueError('A reranker selected a candidate outside the metrics shortlist')
    suggestions = iter(ordered)
    return [next(suggestions) if service in observed else service for service in anchor]


def analyze(args):
    root = args.directory
    plan = read_json(root / f'{args.split}-plan.json')
    labels = read_json(root / f'{args.split}-labels.json')
    if labels['plan_sha256'] != fingerprint(plan):
        raise ValueError('Labels and plan must match')
    shortlist = plan.get('mode') == 'metrics-shortlist-rerank'
    stages = list(dict.fromkeys([args.stage, *args.compare]))
    outputs = {stage: dict(load_outputs(root, args.split, stage, plan)) for stage in stages}
    records, target, costs = [], [], defaultdict(list)
    for cid, rounds in outputs[args.stage].items():
        ref = labels['cases'][cid]
        gold = ref['gold']
        buckets = [{slot: r[slot]['answer'] for slot in SLOTS} for r in rounds]
        rankings = {f'{source}_agent': rank([buckets[0][slot]])
                    for source, slot in zip(SOURCES, SLOTS, strict=True)}
        rankings.update({f'{source}_signal': sorted(ref['signals'][source],
                                                  key=lambda a: (-ref['signals'][source][a], a))
                         for source in SOURCES})
        rankings['round0_vote_fusion'] = rank(buckets[0].values())
        rankings['telemetry_rank_fusion'] = fuse(ref['signals'])
        record = {'case': cid, 'group': ref['group'], 'system': ref['system'], 'gold': gold,
                  'rankings': rankings, 'round0_union_correct': gold in rankings['round0_vote_fusion']}
        if shortlist:
            record['shortlist'] = ref['metrics_shortlist']
            record['rankings']['metrics_signal'] = ref['metrics_shortlist']
        if args.stage == 'debate':
            votes = [v for row in buckets for v in row.values() if v is not None]
            rankings['history_voting'] = rank(votes)
            rankings['final_plurality'] = rank(buckets[-1].values())
            record['history_candidate_correct'] = gold in rankings['history_voting']
            record['final_candidate_correct'] = gold in rankings['final_plurality']
            record['extinction'] = gold in rankings['history_voting'] and gold not in rankings['final_plurality']
            target.append({'arm': ref['system'], 'config': 'RE2-single-backbone', 'bench': 'rcaeval-re2',
                           'group': 'rca-re2|' + ref['group'], 'agents': SLOTS, 'buckets': buckets,
                           'labels': [{slot: vote is not None and vote == gold for slot, vote in b.items()}
                                      for b in buckets]})
            record['counts'] = dict(Counter(votes))
        for stage in args.compare:
            other = outputs[stage][cid]
            rankings[stage] = rank(reply['answer'] for r in other for reply in r.values())
        for stage in stages:
            costs[stage].append([reply for r in outputs[stage][cid] for reply in r.values()])
        records.append(record)

    pair_groups, pair_scores = [], defaultdict(list)
    path_models = ('pier', 'context_support', 'trajectory_logistic', 'trajectory_boost')
    if target:
        fitted = pier_scores(target, args.draws)
        for i, record in enumerate(records):
            paths = fitted.get(i, {})
            counts = record['counts']
            if set(paths) != set(counts):
                raise ValueError(f"VORSA and history voting candidate pools differ for {record['case']}")
            for model in path_models:
                name = 'pier_support_base' if model == 'context_support' else model
                record['rankings'][name] = sorted(paths, key=lambda a: (-paths[a][model], -counts[a], a))
            record['pier_scores'] = {a: scores['pier'] for a, scores in paths.items()}
            gold = record['gold']
            if gold in paths:
                for rival in sorted(paths.keys() - {gold}):
                    if counts[rival] == counts[gold]:
                        pair_groups.append(record['group'])
                        for model in path_models:
                            delta = paths[gold][model] - paths[rival][model]
                            pair_scores[model].append(float((1 + np.sign(delta))/2))

    if shortlist:
        for record in records:
            anchor = record['shortlist']
            rankings = record['rankings']
            for method, ranked in rankings.items():
                if method.endswith('_signal') or method == 'telemetry_rank_fusion':
                    rankings[method] = [a for a in ranked if a in anchor]
                elif method.endswith('_agent') or method == 'centralized_once':
                    rankings[method] = ranked + [a for a in anchor if a not in ranked]
                else:
                    rankings[method] = preserve_unranked(anchor, ranked)

    groups = [r['group'] for r in records]

    def accuracy(method, depth):
        return [r['gold'] in r['rankings'][method][:depth] for r in records]

    metrics = {name: {f'top{depth}': intervals(groups, accuracy(name, depth), args.draws)
                      for depth in (1, 3)} for name in records[0]['rankings']}
    controls = ('history_voting', 'final_plurality', 'pier_support_base', 'trajectory_logistic',
                'trajectory_boost', 'round0_vote_fusion', 'metrics_signal', 'telemetry_rank_fusion', *args.compare)
    contrasts = {}
    def top1_delta(method, control):
        differences = [int(a) - int(b) for a, b in zip(accuracy(method, 1), accuracy(control, 1), strict=True)]
        return {**intervals(groups, differences, args.draws), 'rescued': differences.count(1),
                'harmed': differences.count(-1),
                'rescued_groups': len({g for g, diff in zip(groups, differences, strict=True) if diff > 0})}

    if target:
        contrasts = {control: top1_delta('pier', control) for control in controls}
    report = {
        'split': args.split, 'stage': args.stage, 'design_sha256': plan['design_sha256'],
        'condition': plan.get('condition', 'complete_original'),
        'plan_sha256': fingerprint(plan), 'cases': len(records), 'scenarios': len(set(groups)),
        'round0_union_recall': intervals(groups, [r['round0_union_correct'] for r in records], args.draws),
        'additional_gold_hypotheses_beyond_metrics_agent': sum(
            r['round0_union_correct'] and r['gold'] not in r['rankings']['metrics_agent'] for r in records),
        'additional_gold_hypotheses_beyond_metrics_signal_top1': sum(
            r['round0_union_correct'] and r['gold'] not in r['rankings']['metrics_signal'][:1]
            for r in records),
        'metrics': metrics, 'paired_top1_pier_minus_baseline': contrasts,
        'matched_support': {
            'pairs': len(pair_groups), 'scenarios': len(set(pair_groups)),
            'pier': intervals(pair_groups, pair_scores['pier'], args.draws) if pair_groups else None,
            'vote_count_concordance': .5 if pair_groups else None,
            'paired_gain': intervals(pair_groups, [s - .5 for s in pair_scores['pier']], args.draws)
            if pair_groups else None,
            'comparators': {model: intervals(pair_groups, pair_scores[model], args.draws)
                            for model in path_models if model != 'pier' and pair_groups},
            'pier_minus_comparator': {
                model: intervals(pair_groups, [a - b for a, b in
                                                zip(pair_scores['pier'], pair_scores[model], strict=True)], args.draws)
                for model in path_models if model != 'pier' and pair_groups},
        },
        'history_candidate_recall': intervals(
            groups, [r['history_candidate_correct'] for r in records], args.draws,
        ) if target else None,
        'final_candidate_recall': intervals(
            groups, [r['final_candidate_correct'] for r in records], args.draws,
        ) if target else None,
        'extinction': intervals(groups, [r['extinction'] for r in records], args.draws) if target else None,
        'cost': {stage: {
            'mean_calls': float(np.mean([len(group) for group in per_case])),
            'valid_answer_fraction': float(np.mean([r['answer'] is not None for g in per_case for r in g])),
            **{f'mean_{field}': float(np.mean([sum(r[field] for r in group) for group in per_case]))
               if all(r[field] is not None for group in per_case for r in group) else None
               for field in ('seconds', 'prompt_tokens', 'completion_tokens')},
        } for stage, per_case in costs.items()},
        'case_results': records,
    }
    if shortlist:
        report['shortlist_recall'] = intervals(
            groups, [r['gold'] in r['shortlist'] for r in records], args.draws,
        )
        report['paired_top1_minus_metrics'] = {
            method: top1_delta(method, 'metrics_signal')
            for method in records[0]['rankings'] if method != 'metrics_signal'
        }
    destination = root / f'{args.split}-{args.stage}-report.json'
    write_json(destination, report)
    print(f'Scored {len(records)} cases in {len(set(groups))} groups. Report: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, operation in [('prepare', prepare), ('run', run), ('analyze', analyze)]:
        command = commands.add_parser(name)
        command.add_argument('--directory', type=Path, default=Path('results/rcaeval/re2'))
        command.add_argument('--split', choices=('dev', 'eval'), default='dev')
        command.set_defaults(operation=operation)
        if name == 'prepare':
            command.add_argument('--model', default='qwen2.5:3b-instruct')
            command.add_argument('--revision', default=REVISION)
            command.add_argument('--seed', type=int, default=2026)
            command.add_argument('--local', type=Path)
            command.add_argument('--cache', type=Path)
        else:
            command.add_argument('--stage', choices=tuple(ARMS) if name == 'run' else ('round0', 'debate'),
                                 required=True)
    commands.choices['run'].add_argument('--ollama', default='http://localhost:11434')
    commands.choices['run'].add_argument('--timeout', type=int, default=360)
    commands.choices['run'].add_argument('--max-failures', type=int, default=3)
    commands.choices['analyze'].add_argument('--compare', nargs='+',
                                            choices=('centralized', 'independent', 'shared'), default=[])
    commands.choices['analyze'].add_argument('--draws', type=int, default=4000)
    args = parser.parse_args()
    if any(getattr(args, name, 1) < 1 for name in ('timeout', 'max_failures', 'draws')):
        parser.error('Timeout, maximum failures and draws must be positive')
    args.operation(args)


if __name__ == '__main__':
    main()
