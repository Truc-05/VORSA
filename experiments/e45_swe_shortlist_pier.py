"""Compare fixed-shortlist file rerankers on SWE-bench Lite maintenance issues."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
import re
import tarfile

import numpy as np
import pandas as pd

from experiments import e41_rcaeval_multisource as runner
from experiments import e44_swe_file_localization as retrieval
from experiments.e34_collective_reliability import fingerprint, read_json, run_lock, seed_for, write_json
from experiments.e35_reviewer_audit import intervals
from experiments.e38_rcaeval import SLOTS, put_frozen

OUTPUT = Path('results/swe-file-rerank')
MODES = ('centralized_once', 'round0', 'debate', 'independent', 'centralized')
MODEL = 'qwen2.5:3b-instruct'
SETTINGS = {'temperature': .3, 'max_tokens': 72, 'num_ctx': 4096}


def excerpts(text, query):
    lines = text.splitlines()
    # Pull small evidence windows from the pre-fix source using issue words alone.
    ranked = sorted(((len(query.intersection(retrieval.tokens(line))), i) for i, line in enumerate(lines)
                     if line.strip() and not line.lstrip().startswith(('#', 'import ', 'from '))),
                    key=lambda item: (-item[0], item[1]))
    positions = set()
    for relevance, index in ranked[:2]:
        if relevance:
            positions.update(range(max(0, index-1), min(len(lines), index+2)))
    return ' | '.join(f'{i+1} {lines[i].strip()[:100]}' for i in sorted(positions)) or 'No matching line.'


def evidence(archive, paths, issue):
    query = set(retrieval.tokens(issue))
    output = {}
    with tarfile.open(archive, mode='r|gz') as bundle:
        for member in bundle:
            _, _, path = member.name.partition('/')
            if path not in paths or not member.isfile():
                continue
            stream = bundle.extractfile(member)
            if stream is None:
                continue
            text = stream.read().decode('utf-8', errors='replace')
            info = retrieval.code_info(path, text)
            pkg = retrieval.module(path).split('.')[0]
            names = sorted(info.names, key=lambda word: (word not in query, -info.names[word], word))[:16]
            links = sorted((name for name in info.imports if name.split('.')[0] == pkg),
                           key=lambda name: (-len(query.intersection(retrieval.tokens(name))), name))[:5]
            output[path] = (', '.join(names) or 'No named definitions.',
                            excerpts(text, query), ', '.join(links) or 'No internal imports in this view.')
    if set(output) != set(paths):
        raise ValueError(f'Could not recover all five candidate files from {archive}')
    return output


def prepare(args):
    report_path = args.retrieval or Path(f'results/tables/e44_swe_lite_{args.split}.json')
    report = read_json(report_path)
    if report['split'] != args.split or report['index_sha256'] != retrieval.INDEX_SHA:
        raise ValueError('The retrieval report must match the selected dataset and split')
    if hashlib.sha256(args.index.read_bytes()).hexdigest() != retrieval.INDEX_SHA:
        raise ValueError('The index differs from the frozen SWE-bench Lite Parquet')
    index = pd.read_parquet(args.index)
    issues = {row['instance_id']: row for row in retrieval.choose(index, args.split)}
    if {row['issue'] for row in report['cases']} != issues.keys() or len(report['cases']) != len(issues):
        raise ValueError('The retrieval report does not contain the frozen maintenance sample')
    protocol = {'schema': 1, 'dataset_sha256': retrieval.INDEX_SHA, 'model': MODEL, 'settings': SETTINGS,
                'shortlist': 'symbols_top5', 'issue_character_cap': 3200, 'source_context': 'pre-fix_static',
                'ranking': 'observed_first_then_retrieval', 'pier_training': 'reasoning_archive',
                'retrieval_protocol': report['protocol']}
    if args.per_repo is not None:
        protocol['first_eligible_issues_per_repo'] = args.per_repo
    cases, labels = [], {}
    sampled = Counter()
    for row in report['cases']:
        issue = issues[row['issue']]
        if row['base_commit'] != issue['base_commit'] or row['repo'] != issue['repo']:
            raise ValueError(f"Base snapshot mismatch for {row['issue']}")
        if not row['gold']:
            continue
        if args.per_repo is not None and sampled[row['repo']] >= args.per_repo:
            continue
        sampled[row['repo']] += 1
        paths = row['top5']['symbols']
        prefix = retrieval.REPOSITORIES[row['repo']][1]
        if len(paths) != 5 or len(set(paths)) != 5 or any(not retrieval.eligible(p, prefix) for p in paths):
            raise ValueError(f"Expected five production Python files for {row['issue']}")
        cid = fingerprint((row['issue'], row['base_commit']))[:20]
        shuffled = sorted(paths)
        random.Random(seed_for(cid, 'candidate order')).shuffle(shuffled)
        files = {f'S{i:02d}': path for i, path in enumerate(shuffled, 1)}
        aliases = {path: alias for alias, path in files.items()}
        issue_text = issue['problem_statement']
        cap = protocol['issue_character_cap']
        if len(issue_text) > cap:
            issue_text = issue_text[:2400] + '\n[... omitted ...]\n' + issue_text[-(cap - 2400):]
        data = evidence(args.snapshots / f"{row['base_commit']}.tar.gz", paths, issue_text)
        cases.append({'id': cid, 'services': list(files), 'files': files, 'file_issue': issue_text,
                      'views': {view: [f'{alias}: {data[path][i]}' for alias, path in files.items()]
                                for i, view in enumerate(runner.SOURCES)}})
        labels[cid] = {'repo': row['repo'], 'issue': row['issue'], 'group': 'swe|' + row['issue'],
                       'retrieval': [aliases[path] for path in paths],
                       'gold': [aliases[path] for path in row['gold'] if path in aliases],
                       'gold_file_count': len(row['gold'])}
    plan = {**protocol, 'split': args.split, 'window_seconds': 0, 'cases': cases,
            'protocol_sha256': fingerprint(protocol), 'retrieval_sha256': fingerprint(report)}
    with run_lock(args.directory):
        put_frozen(args.directory / 'design.json', protocol)
        put_frozen(args.directory / f'{args.split}-plan.json', plan)
        put_frozen(args.directory / f'{args.split}-labels.json',
                   {'plan_sha256': fingerprint(plan), 'cases': labels})
    print(f'Prepared {len(cases)} {args.split} issues with frozen Top-5 candidates.')


def analyze(args):
    root = args.directory
    plan = read_json(root / f'{args.split}-plan.json')
    refs = read_json(root / f'{args.split}-labels.json')
    if fingerprint(plan) != refs['plan_sha256']:
        raise ValueError('Labels and plan must match')
    stages = list(dict.fromkeys([args.stage, *args.compare]))
    inputs = {stage: dict(runner.load_outputs(root, args.split, stage, plan)) for stage in stages}
    rows, target, costs = [], [], defaultdict(list)
    for cid, rounds in inputs[args.stage].items():
        ref = refs['cases'][cid]
        gold = set(ref['gold'])
        buckets = [{slot: r[slot]['answer'] for slot in SLOTS} for r in rounds]
        ranks = {'round0': runner.rank(buckets[0].values())}
        ranks.update({f'agent_{label}': runner.rank([buckets[0][slot]])
                      for label, slot in zip(('symbols', 'excerpts', 'imports'), SLOTS, strict=True)})
        for stage in args.compare:
            ranks[stage] = runner.rank(reply['answer'] for r in inputs[stage][cid] for reply in r.values())
        for stage in stages:
            costs[stage].append([reply for r in inputs[stage][cid] for reply in r.values()])
        counts = Counter(v for b in buckets for v in b.values() if v is not None)
        if args.stage == 'debate':
            ranks['history_voting'] = runner.rank(counts.elements())
            ranks['final_majority'] = runner.rank(buckets[-1].values())
            target.append({'arm': ref['repo'], 'config': 'SWE-single-backbone', 'bench': 'swe-file-localization',
                           'group': ref['group'], 'agents': SLOTS, 'buckets': buckets,
                           'labels': [{slot: vote in gold for slot, vote in b.items()} for b in buckets]})
        rows.append({**ref, 'case': cid, 'rankings': ranks, 'counts': dict(counts),
                     'round0_gold_nominated': bool(gold.intersection(ranks['round0'])),
                     'history_gold_nominated': bool(gold.intersection(counts)),
                     'final_gold_nominated': bool(gold.intersection(buckets[-1].values()))})
    pairs, pair_groups = defaultdict(list), []
    models = ('pier', 'context_support', 'trajectory_logistic', 'trajectory_boost')
    if target:
        scores = runner.pier_scores(target, args.draws)
        for i, row in enumerate(rows):
            paths = scores.get(i, {})
            if set(paths) != set(row['counts']):
                raise ValueError('VORSA and history voting must use the same candidate set')
            for model in models:
                row['rankings'][model] = sorted(paths, key=lambda a: (-paths[a][model], -row['counts'][a], a))
            gold = set(row['gold'])
            for correct in sorted(gold.intersection(paths)):
                for wrong in sorted(paths.keys() - gold):
                    if row['counts'][correct] == row['counts'][wrong]:
                        pair_groups.append(row['group'])
                        for model in models:
                            pairs[model].append(float((1 + np.sign(paths[correct][model] - paths[wrong][model]))/2))
    for row in rows:
        anchor = row['retrieval']
        for method, ranked in row['rankings'].items():
            if not set(ranked) <= set(anchor):
                raise ValueError('A reranker ranked a file outside the fixed shortlist')
            row['rankings'][method] = ranked + [a for a in anchor if a not in ranked]
        row['rankings']['retrieval'] = anchor
    groups = [r['group'] for r in rows]
    methods = rows[0]['rankings']

    def hit(method, k):
        return [bool(set(r['gold']).intersection(r['rankings'][method][:k])) for r in rows]

    def contrast(method, control):
        diff = [int(a)-int(b) for a, b in zip(hit(method, 1), hit(control, 1), strict=True)]
        return {**intervals(groups, diff, args.draws), 'rescued': diff.count(1), 'harmed': diff.count(-1)}

    report = {
        'split': args.split, 'stage': args.stage, 'plan_sha256': fingerprint(plan), 'issues': len(rows),
        'shortlist_hits': sum(bool(r['gold']) for r in rows),
        'round0_nominations': sum(r['round0_gold_nominated'] for r in rows),
        'history_nominations': sum(r['history_gold_nominated'] for r in rows) if target else None,
        'extinction': sum(r['history_gold_nominated'] and not r['final_gold_nominated'] for r in rows)
        if target else None,
        'metrics': {m: {'hit_counts': {f'hit@{k}': sum(hit(m, k)) for k in (1, 3, 5)},
                        **{f'hit@{k}': intervals(groups, hit(m, k), args.draws) for k in (1, 3, 5)},
                        'recall@3': intervals(groups, [len(set(r['gold']).intersection(r['rankings'][m][:3]))
                                                        / r['gold_file_count'] for r in rows], args.draws)}
                    for m in methods},
        'top1_minus_retrieval': {m: contrast(m, 'retrieval') for m in methods if m != 'retrieval'},
        'pier_top1_minus_controls': {m: contrast('pier', m) for m in methods if m != 'pier'} if target else {},
        'matched_support': {'pairs': len(pair_groups), 'issues': len(set(pair_groups)),
                            'history_voting': .5 if pair_groups else None,
                            'rankers': {m: intervals(pair_groups, vals, args.draws) for m, vals in pairs.items()}},
        'cost': {stage: {
            'mean_calls': float(np.mean([len(x) for x in per_case])),
            'valid_answer_fraction': float(np.mean([x['answer'] is not None for group in per_case for x in group])),
            **{f'mean_{k}': float(np.mean([sum(x[k] for x in group) for group in per_case]))
               if all(x[k] is not None for group in per_case for x in group) else None
               for k in ('prompt_tokens', 'completion_tokens', 'seconds')},
        } for stage, per_case in costs.items()},
        'cases': rows,
    }
    path = root / f'{args.split}-{args.stage}-report.json'
    write_json(path, report)
    print(f'Scored {len(rows)} issues. Report: {path}')


def reuse_run(args):
    source = args.from_directory
    destination = args.directory
    if source.resolve() == destination.resolve():
        raise ValueError('Supply a different source directory')
    split = args.split
    src = read_json(source / f'{split}-plan.json')
    dst = read_json(destination / f'{split}-plan.json')
    for name in ('split', 'model', 'settings', 'window_seconds', 'retrieval_sha256', 'source_context'):
        if src[name] != dst[name]:
            raise ValueError(f'Cannot reuse replies when {name} differs')
    index = {case['id']: case for case in dst['cases']}
    if any(index.get(case['id']) != case for case in src['cases']):
        raise ValueError('Source cases are not an identical subset of the destination plan')
    previous = source / f'{split}-run'
    current = destination / f'{split}-run'
    reused = 0
    with run_lock(previous), run_lock(current):
        manifest = read_json(previous / 'run.json')
        if manifest['plan_sha256'] != fingerprint(src):
            raise ValueError('Source run belongs to a different plan')
        put_frozen(current / 'run.json', {**manifest, 'plan_sha256': fingerprint(dst)})
        for case in src['cases']:
            relative = Path('cases') / f"{case['id']}.json"
            if not (previous / relative).is_file():
                continue
            saved = read_json(previous / relative)
            path = current / relative
            carried = read_json(path) if path.exists() else {}
            start = reused
            for stage, replies in saved.items():
                matching = carried.setdefault(stage, {})
                arm, round_number = stage.split(':')
                round_no = int(round_number)
                previous_round = saved[f'{arm}:{round_no-1}'] if round_no and arm in ('distributed', 'shared') else None
                for slot, reply in replies.items():
                    viewed = (runner.SOURCES[SLOTS.index(slot)],) if arm in ('distributed', 'independent') else runner.SOURCES
                    prompt = runner.prompt_for(case, viewed, dst['window_seconds'], previous_round, slot)
                    if reply['prompt_sha256'] != fingerprint(prompt):
                        raise ValueError(f'Saved prompt changed for {case["id"]} {stage} {slot}')
                    if slot in matching and matching[slot] != reply:
                        raise ValueError(f'Conflicting saved reply for {case["id"]} {stage} {slot}')
                    reused += int(slot not in matching)
                    matching[slot] = reply
            if reused != start:
                write_json(path, carried)
    print(f'Reused {reused} stored replies in {current}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, operation in [('prepare', prepare), ('run', runner.run), ('analyze', analyze), ('reuse-run', reuse_run)]:
        cmd = commands.add_parser(name)
        cmd.add_argument('--directory', type=Path, default=OUTPUT)
        cmd.add_argument('--split', choices=('dev', 'eval'), default='dev')
        cmd.set_defaults(operation=operation)
        if name == 'prepare':
            cmd.add_argument('--index', type=Path, default=Path('/tmp/eaai-swe-lite.parquet'))
            cmd.add_argument('--snapshots', type=Path, default=Path('/tmp/eaai-swe-snapshots'))
            cmd.add_argument('--retrieval', type=Path)
            cmd.add_argument('--per-repo', type=int)
        elif name == 'reuse-run':
            cmd.add_argument('--from-directory', type=Path, required=True)
        else:
            cmd.add_argument('--stage', choices=MODES if name == 'run' else ('round0', 'debate'), required=True)
    commands.choices['run'].add_argument('--ollama', default='http://localhost:11434')
    commands.choices['run'].add_argument('--timeout', type=int, default=360)
    commands.choices['run'].add_argument('--max-failures', type=int, default=3)
    commands.choices['analyze'].add_argument('--draws', type=int, default=4000)
    commands.choices['analyze'].add_argument('--compare', nargs='+', default=[],
                                            choices=('independent', 'centralized_once', 'centralized'))
    args = parser.parse_args()
    if any(getattr(args, key, 1) < 1 for key in ('timeout', 'max_failures', 'draws')) or (
        getattr(args, 'per_repo', None) is not None and args.per_repo < 1
    ):
        parser.error('Timeout, maximum failures, draws and per-repository limit must be positive')
    args.operation(args)


if __name__ == '__main__':
    main()
