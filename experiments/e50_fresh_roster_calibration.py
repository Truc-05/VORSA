"""Frozen fresh-question check of target-roster calibration with Ollama."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import re
import time
import unicodedata

import numpy as np
import requests
from threadpoolctl import threadpool_limits

from experiments.e26_independence import logdir
from experiments.e33_provenance_audit import candidate_rows
from experiments.e34_collective_reliability import OllamaClient, fingerprint, read_json, run_lock, seed_for, write_json
from experiments.e37_eaai_suite import prep_log, suite, trajectory_arrays
from experiments.e38_rcaeval import put_frozen
from experiments.e49_roster_calibration import MODELS, fit_fold, outcomes, summarize
from src.agents.peer_agent import PERSONAS
from src.utils.io_utils import read_jsonl

BENCHMARKS = ('aqua', 'bbh', 'commonsenseqa', 'mmlu')
TARGET = 'E_orig'
SEED = 41127
ROSTER = [
    ['careful', 'qwen2.5:3b-instruct', .3],
    ['skeptic', 'phi4-mini:latest', .5],
    ['bigpicture', 'llama3.2:3b', .5],
]
SETTINGS = {'rounds': 3, 'max_tokens': 64, 'num_ctx': 4096}
OUT = Path('results/e50_fresh_roster')


def question_text(text):
    # Catch duplicates across whitespace and formatting variants.
    return re.sub(r'\W+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip()


def make(args):
    archive = suite()
    by_benchmark = defaultdict(set)
    for d in archive:
        if d['config'] == TARGET:
            by_benchmark[d['bench']].add(d['group'])
    old_ids, old_text = set(), set()
    for path in sorted(Path('data/debate_logs').rglob('*.jsonl')):
        for row in read_jsonl(path):
            if 'question_id' in row:
                old_ids.add(row['question_id'])
            if isinstance(row.get('question'), str):
                old_text.add(question_text(row['question']))

    cases, labels, calibration = [], {}, []
    accepted_text = set()
    for bench in BENCHMARKS:
        rng = random.Random(seed_for(SEED, bench))
        calibration.extend(rng.sample(sorted(by_benchmark[bench]), 8))
        available = sorted(read_jsonl(Path('data/processed') / f'{bench}.jsonl'),
                           key=lambda row: row['question_id'])
        rng.shuffle(available)
        count = 0
        for row in available:
            qid, question = row['question_id'], row['question']
            cleaned = question_text(question)
            if qid in old_ids or not cleaned or cleaned in old_text or cleaned in accepted_text:
                continue
            case_id = fingerprint((bench, qid))[:20]
            accepted_text.add(cleaned)
            cases.append({'id': case_id, 'benchmark': bench, 'question_id': qid, 'question': question})
            labels[case_id] = row['ground_truth']
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(f'{bench} has only {count} unseen questions')
    random.Random(SEED).shuffle(cases)
    plan = {'schema': 1, 'target_roster': TARGET, 'agents': ROSTER, 'settings': SETTINGS,
            'seed': SEED, 'calibration_questions': sorted(calibration), 'cases': cases,
            'archived_ids_checked': len(old_ids), 'archived_question_texts_checked': len(old_text)}
    with run_lock(args.out):
        put_frozen(args.out / 'plan.json', plan)
        put_frozen(args.out / 'labels.json', {'plan_sha256': fingerprint(plan), 'answers': labels})
    print(f'Prepared {len(cases)} fresh test questions and {len(calibration)} archived calibration questions')


def prompt(case, agent, round_no, saved, agents):
    start = PERSONAS[agent] + '\n\nQuestion:\n' + case['question']
    if round_no:
        previous = saved[str(round_no-1)]
        lines = [f"{name} ({'your answer' if name == agent else 'peer answer'}): "
                 f"{previous[name]['answer']} | {previous[name]['reasoning']}" for name in agents]
        start += '\n\nPrevious round:\n' + '\n'.join(lines)
        start += '\nReconsider the answer. Change it only if a peer exposes an error.'
    return start + '\n\nReply with two lines. State the answer first and keep the explanation under 15 words.\nANSWER: <answer>\nREASONING: <brief explanation>'


def generate(args):
    plan = read_json(args.out / 'plan.json')
    run_dir = args.out / 'run'
    client = OllamaClient(args.ollama, args.timeout)
    models = [a[1] for a in plan['agents']]
    agents = [a[0] for a in plan['agents']]
    client.check_models(models)
    response = client.session.get(client.base_url + '/api/tags', timeout=10)
    response.raise_for_status()
    tags = {row['name']: row['digest'] for row in response.json()['models']}
    manifest = {'plan_sha256': fingerprint(plan), 'ollama': client.base_url,
                'model_digests': {name: tags[name] for name in models}}
    with run_lock(run_dir):
        put_frozen(run_dir / 'run.json', manifest)
        cases = plan['cases']
        snapshots = {}
        for case in cases:
            path = run_dir / 'cases' / f"{case['id']}.json"
            snapshots[case['id']] = read_json(path) if path.is_file() else {}
        count = sum(len(replies) for saved in snapshots.values() for replies in saved.values())
        expected = len(cases) * plan['settings']['rounds'] * len(agents)
        for r in range(plan['settings']['rounds']):
            # Group calls by model to avoid reloading it on each question.
            for name, model, temp in plan['agents']:
                for case in cases:
                    cid = case['id']
                    saved = snapshots[cid]
                    replies = saved.setdefault(str(r), {})
                    if name in replies:
                        continue
                    message = prompt(case, name, r, saved, agents)
                    start = time.monotonic()
                    for attempt in range(2):
                        try:
                            answer, usage = client(model, message, seed_for(plan['seed'], cid, r, name),
                                                   {**plan['settings'], 'temperature': temp}, {}, [], [])
                            break
                        except (requests.exceptions.RequestException, ValueError, KeyError):
                            if attempt:
                                raise
                            time.sleep(2)
                    replies[name] = {'answer': answer.answer, 'reasoning': answer.reasoning,
                                     'raw_text': answer.raw_text, 'seconds': time.monotonic() - start,
                                     'prompt_sha256': fingerprint(message), **usage}
                    write_json(run_dir / 'cases' / f'{cid}.json', saved)
                    count += 1
                    if count % 8 == 0:
                        print(f'Saved {count}/{expected} replies, round {r}, {name}', flush=True)
        print(f'Finished {count}/{expected} replies', flush=True)


def analyze(args):
    plan = read_json(args.out / 'plan.json')
    labels = read_json(args.out / 'labels.json')
    run_dir = args.out / 'run'
    manifest = read_json(run_dir / 'run.json')
    if {labels['plan_sha256'], manifest['plan_sha256']} != {fingerprint(plan)}:
        raise ValueError('Plan, labels and run must match')
    archive = suite()
    calibration = set(plan['calibration_questions'])
    held = {f"{case['benchmark']}|{case['question_id']}" for case in plan['cases']}
    if held & {d['group'] for d in archive}:
        raise ValueError('Test questions overlap the archive')
    if len(calibration) != 32 or not calibration <= {
        d['group'] for d in archive if d['config'] == plan['target_roster']
    }:
        raise ValueError('The target-roster calibration set is invalid')
    target = []
    names = [agent[0] for agent in plan['agents']]
    for case in plan['cases']:
        saved = read_json(run_dir / 'cases' / f"{case['id']}.json")
        rounds = []
        for r in range(plan['settings']['rounds']):
            replies = saved.get(str(r), {})
            if set(replies) != set(names):
                raise ValueError('Resume inference before scoring an incomplete debate')
            rounds.append({'answers': {name: replies[name] for name in names}})
        prepared = prep_log({'rounds': rounds, 'ground_truth': labels['answers'][case['id']]}, case['benchmark'])
        target.append({'group': case['benchmark'] + '|' + case['question_id'],
                       'bench': case['benchmark'], 'config': plan['target_roster'], 'agents': prepared['agents'],
                       'buckets': prepared['B'], 'labels': prepared['C']})
    combined = archive + target
    rows = candidate_rows(combined)
    paths, features, y, owner = trajectory_arrays(combined, rows)
    test = np.flatnonzero(owner >= len(archive))
    source_train = np.array([
        i for i, d in enumerate(archive) if d['config'] != plan['target_roster']
    ])
    adapted_train = np.array([
        i for i, d in enumerate(archive) if d['config'] != plan['target_roster'] or d['group'] in calibration
    ])
    budgets, zero = {}, None
    for budget, train_ids in ((0, source_train), (32, adapted_train)):
        train = np.flatnonzero(np.isin(owner, train_ids))
        scores = fit_fold(combined, rows, paths, features, y, owner, train, test)
        top1, pairs = outcomes(rows, paths, features, y, owner, test, scores)
        for i in range(len(archive), len(combined)):
            top1.setdefault(i, dict.fromkeys(MODELS, 0))
        if zero is None:
            zero = pairs
        total = summarize(combined, top1, pairs, zero, args.draws)
        total['training_debates'] = len(train_ids)
        budgets[str(budget)] = total
    report = {'plan_sha256': fingerprint(plan), 'test_cases': len(target), 'calibration_questions': 32,
              'benchmarks': list(BENCHMARKS), 'target_roster': plan['target_roster'], 'budgets': budgets,
              'generation': manifest, 'primary': 'concordance on identical round counts; compare trajectory logistic',
              'scope': 'small fixed fresh-archive-question check; calibration uses archived transcripts'}
    write_json(args.out / 'report.json', report)
    print(args.out / 'report.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    commands = parser.add_subparsers(dest='stage', required=True)
    commands.add_parser('prepare').set_defaults(operation=make)
    gen = commands.add_parser('run')
    gen.add_argument('--ollama', default='http://localhost:11434')
    gen.add_argument('--timeout', type=int, default=360)
    gen.set_defaults(operation=generate)
    ana = commands.add_parser('analyze')
    ana.add_argument('--draws', type=int, default=4000)
    ana.set_defaults(operation=analyze)
    args = parser.parse_args()
    if min(getattr(args, 'draws', 1), getattr(args, 'timeout', 1)) < 1:
        parser.error('draws and timeout must be positive')
    with threadpool_limits(limits=1):
        args.operation(args)


if __name__ == '__main__':
    main()
