"""Prepare RCAEval RE1 fault-diagnosis replay, run Ollama, and score frozen outputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
import requests

from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import (
    OllamaClient, fingerprint, read_json, run_lock, seed_for, write_json,
)
from experiments.e35_reviewer_audit import intervals
from experiments.e36_conditional_provenance import score
from experiments.e37_eaai_suite import suite, trajectory_arrays

REPO = 'phamquiluan/RCAEval'
SYSTEMS = ('ob', 'ss', 'tt')
ROSTER = (
    ('careful', 'qwen2.5:3b-instruct', .3, 'Check the telemetry carefully for direct evidence.'),
    ('skeptic', 'phi4-mini:latest', .5, 'Look for symptoms that could be downstream of another service.'),
    ('bigpicture', 'llama3.2:3b', .5, 'Compare changes across all observed services.'),
)
SLOTS = tuple(agent[0] for agent in ROSTER)
ANSWER = re.compile(r'^\s*ANSWER:\s*(S\d{2,})[ \t]*$', re.M)
METRICS = {
    'cpu': 'cpu', 'memory': 'memory', 'mem': 'memory', 'io': 'disk_io',
    'disk': 'disk_io', 'network': 'network', 'net': 'network', 'latency': 'latency',
    'duration': 'latency', 'throughput': 'traffic', 'requests': 'traffic',
    'errors': 'errors', 'error': 'errors', 'response': 'response',
}


def put_frozen(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f'{path} already belongs to another design. Use a new directory.')
    if not path.exists():
        write_json(path, value)


def split_index(index, seed):
    fields = ['case', 'suite', 'system', 'root_cause_service', 'fault', 'repetition', 'inject_time']
    data = index.loc[index['suite'] == 'RE1', fields].sort_values('case')
    counts = Counter(data['system'])
    if counts != dict.fromkeys(SYSTEMS, 125) or data['case'].duplicated().any():
        raise ValueError(f'Expected 125 unique RE1 cases per system, found {counts}')
    groups = defaultdict(list)
    for row in data.to_dict('records'):
        groups[row['system'], row['root_cause_service'], row['fault']].append(row)
    if len(groups) != 75 or any(len(g) != 5 or len({r['repetition'] for r in g}) != 5 for g in groups.values()):
        raise ValueError('Expected 75 RE1 fault scenarios with five repetitions each')
    rng = random.Random(seed)
    dev = {key for system in SYSTEMS for key in rng.sample(sorted(g for g in groups if g[0] == system), 3)}
    return [(key, 'dev' if key in dev else 'eval', row)
            for key, group in sorted(groups.items()) for row in group]


def telemetry(frame, onset, seed, *, clip=25):
    before = frame[(frame.time >= onset - 120) & (frame.time < onset)]
    after = frame[(frame.time >= onset) & (frame.time < onset + 120)]
    columns = defaultdict(list)
    for column in sorted(frame.columns):
        if not re.fullmatch(r'[A-Za-z0-9.-]+_[A-Za-z0-9_.-]+', column):
            continue
        service, metric = column.split('_', 1)
        columns[service].append((column, metric))
    services = sorted(columns)
    random.Random(seed).shuffle(services)
    aliases = {name: f'S{i:02d}' for i, name in enumerate(services, 1)}
    rows, anomaly = [], {}
    for service in services:
        alias = aliases[service]
        changes = []
        for column, name in columns[service]:
            windows = [pd.to_numeric(part[column], errors='coerce').to_numpy(dtype=float)
                       for part in (before, after)]
            base, incident = (a[np.isfinite(a)] for a in windows)
            if min(len(base), len(incident)) < 5:
                continue
            center = np.median(base)
            scale = max(1.4826 * np.median(abs(base - center)), .05 * abs(center), 1e-9)
            shift = (np.median(incident) - center) / scale
            if not np.isfinite(shift):
                continue
            label = next((METRICS[word] for word in re.split(r'[_.-]', name.lower()) if word in METRICS),
                         'other')
            reported = shift if clip is None else np.clip(shift, -clip, clip)
            changes.append((abs(shift), label, float(reported)))
        changes.sort(reverse=True)
        rows.append({'service': alias, 'changes': [[name, round(shift, 2)] for _, name, shift in changes[:3]]})
        if changes:
            anomaly[alias] = changes[0][0]
    baseline = sorted(anomaly, key=lambda alias: (-anomaly[alias], alias))
    return rows, aliases, baseline


def prepare(args):
    if args.local is None:
        from huggingface_hub import HfApi, hf_hub_download
        manifest_path = args.directory / 'design.json'
        pinned = read_json(manifest_path)['source']['revision'] if manifest_path.exists() else None
        revision = args.revision or pinned or HfApi().dataset_info(REPO).sha

        def file(name):
            return Path(hf_hub_download(REPO, name, repo_type='dataset', revision=revision, cache_dir=args.cache))
        source = {'repository': REPO, 'revision': revision}
    else:
        def file(name):
            return args.local / name
        source = {'local_snapshot': str(args.local.resolve()), 'revision': args.revision}

    index = pd.read_parquet(file('cases.parquet'))
    splits = split_index(index, args.seed)
    assignments = []
    for key, split, row in splits:
        case = row['case']
        if not re.fullmatch(r're1(?:ob|ss|tt)_[A-Za-z0-9.-]+_[A-Za-z0-9.-]+_\d+', case):
            raise ValueError(f'Invalid RCAEval directory name: {case!r}')
        assignments.append({'id': fingerprint((args.seed, case))[:20], 'system': row['system'],
                            'group': fingerprint((args.seed, key))[:20], 'split': split,
                            'source_case': case, 'gold_service': row['root_cause_service'],
                            'onset': int(row['inject_time'])})
    design = {'schema': 1, 'seed': args.seed, 'source': source, 'assignments': assignments}
    with run_lock(args.directory):
        put_frozen(args.directory / 'design.json', design)
        payloads, references = [], {}
        for row in sorted(assignments, key=lambda r: r['id']):
            if row['split'] != args.split:
                continue
            frame = pd.read_parquet(file(f"{row['source_case']}/metrics.parquet"))
            rows, aliases, baseline = telemetry(frame, row['onset'], seed_for(args.seed, row['id']))
            payloads.append({'id': row['id'], 'telemetry': rows})
            references[row['id']] = {'system': row['system'], 'group': row['group'],
                                     'gold': aliases.get(row['gold_service']), 'robust_shift_rank': baseline}
        plan = {'schema': 1, 'split': args.split, 'roster': [list(a) for a in ROSTER],
                'settings': {'rounds': 3, 'max_tokens': 384},
                'design_sha256': fingerprint(design), 'cases': payloads}
        put_frozen(args.directory / f'{args.split}-labels.json',
                   {'plan_sha256': fingerprint(plan), 'cases': references})
        put_frozen(args.directory / f'{args.split}-plan.json', plan)
    print(f'Prepared {len(payloads)} {args.split} cases in {args.directory}')


def prompt_for(case, role, previous=None, agent=None):
    lines = []
    for row in case['telemetry']:
        values = ', '.join(f'{metric} {shift:+.2f}' for metric, shift in row['changes'])
        lines.append(f"{row['service']}: {values or 'no comparable measurements'}")
    prompt = (
        'Diagnose the most likely root-cause service from metrics observed before and after an incident. '
        'Each service has up to three changes. The signed figures are standardized median shifts. '
        'Select one of the listed service identifiers. ' + role + '\n\n' + '\n'.join(lines)
    )
    if 'candidate_pool' in case:
        prompt += '\n\nChoose only from this shortlist (listed without ranking): ' + ', '.join(case['candidate_pool']) + '.'
    if previous is not None:
        prompt += '\n\nReview the previous round before deciding. Each report may be wrong.'
        for slot, reply in previous.items():
            who = 'Your earlier report' if slot == agent else f'Peer {slot}'
            choice = reply['answer'] or 'missing'
            reason = reply['reasoning']
            prompt += f'\n{who} [{choice}]: {reason}'
    return prompt + '\n\nGive a brief reason, then end with a separate line: ANSWER: <service identifier>'


def run(args):
    plan = read_json(args.plan)
    manifest = {'plan_sha256': fingerprint(plan), 'ollama': args.ollama.rstrip('/'), 'schema': 1}
    with run_lock(args.out):
        put_frozen(args.out / 'run.json', manifest)
        client = OllamaClient(args.ollama, args.timeout)
        client.check_models([slot[1] for slot in plan['roster']])
        failures = []
        for count, case in enumerate(plan['cases'], 1):
            path = args.out / 'cases' / f"{case['id']}.json"
            saved = read_json(path) if path.exists() else {}
            aliases = {x['service'] for x in case['telemetry']}
            if 'candidate_pool' in case:
                shortlist = set(case['candidate_pool'])
                if not shortlist or not shortlist <= aliases:
                    raise ValueError(f"Invalid shortlist for {case['id']}")
                aliases = shortlist
            try:
                for arm, round_number in [('shared', 0), ('debate', 1), ('debate', 2),
                                          ('independent', 1), ('independent', 2)]:
                    previous_name = 'shared:0' if round_number == 1 else 'debate:1'
                    previous = saved.get(previous_name) if arm == 'debate' else None
                    key = f'{arm}:{round_number}'
                    current = saved.setdefault(key, {})
                    for agent, model, temperature, role in plan['roster']:
                        if agent in current:
                            continue
                        prompt = prompt_for(case, role, previous, agent)
                        start = time.monotonic()
                        response, usage = client(model, prompt, seed_for(case['id'], round_number, agent),
                                                 {'temperature': temperature, **plan['settings']}, {}, [], [])
                        last_line = response.raw_text.strip().splitlines()[-1:]
                        match = ANSWER.fullmatch(last_line[0]) if last_line else None
                        answer = match[1] if match and match[1] in aliases else None
                        reasoning = ANSWER.sub('', response.raw_text).strip()[:1000]
                        current[agent] = {'answer': answer, 'reasoning': reasoning, 'raw_text': response.raw_text,
                                          'prompt_sha256': fingerprint(prompt), **usage,
                                          'seconds': time.monotonic() - start}
                        write_json(path, saved)
            except (requests.exceptions.RequestException, KeyError, ValueError) as exc:
                failures.append(case['id'])
                print(f"{case['id']}: {exc}", flush=True)
            if count % 5 == 0 or count == len(plan['cases']):
                print(f'{count-len(failures)}/{len(plan["cases"])} complete', flush=True)
            if len(failures) >= args.max_failures:
                break
        if failures:
            raise SystemExit(f'{len(failures)} cases failed this run. Rerun the same command to resume.')


def read_run(plan_path, labels_path, run_path):
    plan, labels = read_json(plan_path), read_json(labels_path)
    digest = fingerprint(plan)
    if labels['plan_sha256'] != digest or read_json(run_path / 'run.json')['plan_sha256'] != digest:
        raise ValueError('Run, labels and plan must match')
    debates, cases = [], []
    for case in plan['cases']:
        cid = case['id']
        reference = labels['cases'][cid]
        gold = reference['gold']
        path = run_path / 'cases' / f'{cid}.json'
        saved = read_json(path) if path.is_file() else {}
        keys = ('shared:0', 'debate:1', 'debate:2', 'independent:1', 'independent:2')
        if any(set(saved.get(key, {})) != set(SLOTS) for key in keys):
            raise ValueError(f'{cid} is incomplete. Resume inference before scoring.')
        debate, independent = ([saved[key] for key in ('shared:0', f'{arm}:1', f'{arm}:2')]
                               for arm in ('debate', 'independent'))
        buckets = [{agent: replies[agent]['answer'] for agent in SLOTS} for replies in debate]
        group = 'rca|' + reference['group']
        debates.append({'arm': reference['system'], 'config': 'E_orig', 'bench': 'rcaeval',
                        'group': group, 'agents': SLOTS, 'buckets': buckets,
                        'extra_accuracy': {
                            f'rca_{name}': int(gold is not None and gold in ranked[:1])
                            for name, ranked in case_rankings(reference, debate, independent).items()
                        },
                        'labels': [{a: answer is not None and answer == gold for a, answer in row.items()}
                                   for row in buckets]})
        cases.append((group, reference, debate, independent))
    return plan, debates, cases


def votes(rounds):
    return [round_row[a]['answer'] for round_row in rounds for a in SLOTS]


def frequency(values):
    counts = Counter(answer for answer in values if answer is not None)
    return sorted(counts, key=counts.get, reverse=True)


def case_rankings(reference, debate, independent):
    return {
        'single_agent': votes(debate[:1])[:1],
        'round0_plurality': frequency(votes(debate[:1])),
        'final_plurality': frequency(votes(debate[-1:])),
        'history_frequency': frequency(votes(debate)),
        'independent_sampling': frequency(votes(independent)),
        'robust_metric_shift': reference['robust_shift_rank'],
    }


def evaluate_cases(cases, draws):
    outcomes, groups, usage = defaultdict(list), [], defaultdict(list)
    for group, ref, debate, independent in cases:
        groups.append(group)
        gold = ref['gold']
        ranked = case_rankings(ref, debate, independent)
        for name, rank in ranked.items():
            outcomes[f'{name}_top1'].append(bool(gold is not None and gold in rank[:1]))
            outcomes[f'{name}_top3'].append(bool(gold is not None and gold in rank[:3]))
        h, f = gold in ranked['history_frequency'], gold in ranked['final_plurality']
        outcomes['history_recall'].append(h)
        outcomes['final_recall'].append(f)
        outcomes['extinction'].append(h and not f)
        outcomes['telemetry_service_coverage'].append(gold is not None)
        outcomes['valid_round_zero_answer_fraction'].append(sum(h is not None for h in votes(debate[:1])) / 3)
        outcomes['valid_debate_answer_fraction'].append(sum(h is not None for h in votes(debate)) / 9)
        outcomes['valid_independent_answer_fraction'].append(sum(h is not None for h in votes(independent)) / 9)
        for arm, rounds in {'single_agent': debate[:1], 'round0': debate[:1],
                            'debate': debate, 'independent': independent}.items():
            calls = [r[a] for r in rounds for a in SLOTS]
            if arm == 'single_agent':
                calls = calls[:1]
            usage[arm].append(calls)
    return {
        'cases': len(cases), 'scenarios': len(set(groups)),
        'metrics': {name: intervals(groups, values, draws) for name, values in outcomes.items()},
        'cost': {arm: {'mean_calls': float(np.mean([len(calls) for calls in records])),
                       'mean_seconds': float(np.mean([sum(c['seconds'] for c in calls) for calls in records])),
                       **{f'mean_{k}': float(np.mean([sum(c[k] for c in calls) for calls in records]))
                          if all(c[k] is not None for calls in records for c in calls) else None
                          for k in ('prompt_tokens', 'completion_tokens')}}
                 for arm, records in usage.items()},
    }


def analyze(args):
    plan, target, cases = read_run(args.plan, args.labels, args.run)
    report = {'split': plan['split'], 'source_scoring_policy': args.source_policy,
              'telemetry_and_vote_baselines': evaluate_cases(cases, args.draws),
              'by_system': {s: evaluate_cases([c for c in cases if c[1]['system'] == s], args.draws)
                            for s in sorted({c[1]['system'] for c in cases})}}
    write_json(args.out, report)
    archive = suite(args.source_policy)
    combined = archive + target
    rows = candidate_rows(combined)
    if any(r['di'] >= len(archive) for r in rows):
        report['reasoning_to_rca_transfer'] = score(
            combined, rows, *trajectory_arrays(combined, rows), 'external', args.draws)
    else:
        report['reasoning_to_rca_transfer'] = {'status': 'no recovered test candidates'}
    write_json(args.out, report)
    if args.dev_directory:
        if plan['split'] != 'eval' or not args.dev_run:
            raise ValueError('Development fitting requires --dev-directory and --dev-run for the eval split')
        dev_plan, development, _ = read_run(args.dev_directory / 'dev-plan.json',
                                           args.dev_directory / 'dev-labels.json', args.dev_run)
        if (dev_plan['design_sha256'] != plan['design_sha256'] or dev_plan['roster'] != plan['roster']
                or dev_plan['settings'] != plan['settings']):
            raise ValueError('RCA development and evaluation must come from the same frozen design')
        if not {d['group'] for d in development}.isdisjoint(d['group'] for d in target):
            raise ValueError('RCA development and evaluation scenarios overlap')
        training = [{k: v for k, v in d.items() if k != 'arm'} for d in development]
        combined = training + target
        rows = candidate_rows(combined)
        training_y = {r['correct'] for r in rows if r['di'] < len(training)}
        if training_y == {0, 1} and any(r['di'] >= len(training) for r in rows):
            report['rca_development_to_eval'] = score(
                combined, rows, *trajectory_arrays(combined, rows), 'external', args.draws)
        else:
            report['rca_development_to_eval'] = {'status': 'insufficient recovered training or test candidates'}
        write_json(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--directory', type=Path, required=True)
    prep.add_argument('--split', choices=('dev', 'eval'), default='dev')
    prep.add_argument('--seed', type=int, default=2026)
    prep.add_argument('--revision')
    prep.add_argument('--local', type=Path)
    prep.add_argument('--cache', type=Path)
    prep.set_defaults(operation=prepare)
    runner = commands.add_parser('run')
    runner.add_argument('--plan', type=Path, required=True)
    runner.add_argument('--out', type=Path, required=True)
    runner.add_argument('--ollama', default='http://localhost:11434')
    runner.add_argument('--timeout', type=int, default=360)
    runner.add_argument('--max-failures', type=int, default=3)
    runner.set_defaults(operation=run)
    analysis = commands.add_parser('analyze')
    for name in ('plan', 'labels', 'run', 'out'):
        analysis.add_argument(f'--{name}', type=Path, required=True)
    analysis.add_argument('--dev-directory', type=Path)
    analysis.add_argument('--dev-run', type=Path)
    analysis.add_argument('--source-policy', choices=('archive', 'strict-options'), default='archive')
    analysis.add_argument('--draws', type=int, default=4000)
    analysis.set_defaults(operation=analyze)
    args = parser.parse_args()
    if any(getattr(args, param, 1) < 1 for param in ('draws', 'timeout', 'max_failures')):
        parser.error('Draws, timeout and maximum failures must be positive')
    args.operation(args)


if __name__ == '__main__':
    main()
