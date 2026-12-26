"""Sample masked review packets from the seven-benchmark VORSA archive."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import random

from experiments.e26_independence import CONFIGS, logdir
from experiments.e34_collective_reliability import fingerprint, read_json
from experiments.e37_eaai_suite import BENCHMARKS, prep_log, suite
from src.utils.io_utils import read_jsonl

SEED = 2026


def case_id(debate):
    return (debate['config'], debate['bench'], debate['seed_file'], debate['qid'])


def blind_id(kind, value):
    return fingerprint((SEED, kind, value))[:18]


def same_round_pairs(debates):
    by_benchmark = defaultdict(list)
    for debate in debates:
        correct = {row[a] for row, labels in zip(debate['buckets'], debate['labels'], strict=True)
                   for a, answer in row.items() if answer is not None and labels[a]}
        counts = {}
        for i, row in enumerate(debate['buckets']):
            for a in row.values():
                if a is not None:
                    counts.setdefault(a, [0] * len(debate['buckets']))[i] += 1
        for a, b in combinations(sorted(counts, key=str), 2):
            if counts[a] == counts[b] and ((a in correct) != (b in correct)):
                by_benchmark[debate['bench']].append((case_id(debate), a, b, a if a in correct else b))
    if sum(map(len, by_benchmark.values())) != 351:
        raise ValueError('The identical-round-count cohort differs from the 351 pairs in the paper')
    return by_benchmark


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def common_reference(row):
    ref = [row['ground_truth'], *(row.get('correct_answers') or [])]
    return {'question': row['question'], 'reference_answers': json.dumps(ref, ensure_ascii=False)}


def clean_reply(reply):
    return {k: reply[k] for k in ('answer', 'reasoning') if k in reply}


def export(args):
    folder = args.directory
    folder.mkdir(parents=True, exist_ok=True)
    filenames = ('debates_blinded.csv', 'pairs_blinded.csv', 'scoring_key.json')
    if any((folder / name).exists() for name in filenames):
        raise ValueError('A packet already exists. Use a new directory to preserve reviewer copies.')
    debates = suite()
    inventory = defaultdict(list)
    for d in debates:
        final = any(d['labels'][-1].values())
        history = any(any(round_.values()) for round_ in d['labels'])
        inventory[d['bench'], d['config'], history and not final].append(case_id(d))
    rng = random.Random(SEED)
    pairs = same_round_pairs(debates)
    members = {str(i): sorted(keys) for i, (_, keys) in enumerate(sorted(inventory.items()))}
    draw_map = {str(i): rng.sample(members[str(i)], min(len(keys), args.per_stratum))
                for i, (_, keys) in enumerate(sorted(inventory.items()))}
    pair_sample = [p for bench, batch in sorted(pairs.items())
                   for p in rng.sample(batch, min(len(batch), args.pairs_per_benchmark))]
    selected = {key for draw in draw_map.values() for key in draw} | {key for key, *_ in pair_sample}
    raw = {}
    targets = defaultdict(set)
    for config, bench, filename, qid in selected:
        targets[config, bench, filename].add(qid)
    for (config, bench, filename), wanted in sorted(targets.items()):
        if config not in CONFIGS or bench not in BENCHMARKS:
            raise ValueError('Unexpected benchmark or ensemble')
        for row in read_jsonl(Path(logdir(config, bench)) / filename):
            if row['question_id'] in wanted:
                raw[config, bench, filename, row['question_id']] = row
    if raw.keys() != selected:
        raise ValueError('Some transcripts could not be recovered')

    packet, pair_packet = [], []
    key = {'seed': SEED, 'population': len(debates), 'debates': {}, 'pairs': {}, 'strata': {}}
    for i, ((bench, config, flagged), population) in enumerate(sorted(inventory.items())):
        stratum = str(i)
        key['strata'][stratum] = {'benchmark': bench, 'ensemble': config, 'flagged': flagged,
                                  'population': len(population), 'sample': len(draw_map[stratum])}
        for identifier in draw_map[stratum]:
            row = raw[identifier]
            rid = blind_id('debate', identifier)
            messages = [[clean_reply(reply) for reply in r['answers'].values()] for r in row['rounds']]
            packet.append({'review_id': rid, **common_reference(row),
                           'replies_by_round': json.dumps(messages, ensure_ascii=False),
                           'history_correct': '', 'final_correct': '', 'notes': ''})
            key['debates'][rid] = {'record': identifier, 'stratum': stratum}
    for identifier, a, b, gold in pair_sample:
        row = raw[identifier]
        prepared = prep_log(row, identifier[1])
        labels = [a, b]
        rng.shuffle(labels)
        alias = dict(zip(labels, ('a', 'b'), strict=True))
        examples = {'a': [], 'b': []}
        for turn, votes in zip(row['rounds'], prepared['B'], strict=True):
            for agent, answer in votes.items():
                if answer in alias:
                    examples[alias[answer]].append(clean_reply(turn['answers'][agent]))
        for replies in examples.values():
            rng.shuffle(replies)
        rid = blind_id('pair', (identifier, a, b))
        pair_packet.append({'review_id': rid, **common_reference(row),
                            'candidate_a': json.dumps(examples['a'], ensure_ascii=False),
                            'candidate_b': json.dumps(examples['b'], ensure_ascii=False),
                            'a_correct': '', 'b_correct': '', 'notes': ''})
        key['pairs'][rid] = {'record': identifier, 'automatic_correct': alias[gold]}
    rng.shuffle(packet)
    rng.shuffle(pair_packet)
    write_csv(folder / filenames[0], packet)
    write_csv(folder / filenames[1], pair_packet)
    with (folder / filenames[2]).open('x', encoding='utf-8') as stream:
        json.dump(key, stream, indent=2)
        stream.write('\n')
    print(f'Exported {len(packet)} blind debates and {len(pair_packet)} blind pairs into {folder}')


def read_sheet(path, expected, fields):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    actual = {row['review_id'] for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f'{path} does not contain the original review IDs exactly once')
    results = {}
    for row in rows:
        values = tuple(row[k].strip().lower() or 'unsure' for k in fields)
        if any(value not in {'yes', 'no', 'unsure'} for value in values):
            raise ValueError(f'Use yes, no or unsure in {row["review_id"]}')
        results[row['review_id']] = values
    return results


def summarize(args):
    key = read_json(args.directory / 'scoring_key.json')
    report = {}
    if args.debates:
        rows = read_sheet(args.debates, set(key['debates']), ('history_correct', 'final_correct'))
        counts = defaultdict(Counter)
        for rid, (hist, final) in rows.items():
            if hist == 'no' and final == 'yes':
                raise ValueError(f'Final correct requires history correct for {rid}')
            class_ = 'loss' if (hist, final) == ('yes', 'no') else (
                'no_loss' if hist == 'no' or final == 'yes' else 'uncertain')
            counts[key['debates'][rid]['stratum']][class_] += 1
        contributions = {}
        for flag in (False, True):
            strata = [(i, s) for i, s in key['strata'].items() if s['flagged'] == flag]
            n = sum(s['population'] for _, s in strata)
            confirmed = sum(counts[i]['loss'] * s['population'] / s['sample'] for i, s in strata)
            unresolved = sum(counts[i]['uncertain'] * s['population'] / s['sample'] for i, s in strata)
            contributions[str(flag).lower()] = {'population': n, 'projected_confirmed': confirmed,
                                                  'projected_uncertain': unresolved}
        confirmed = sum(v['projected_confirmed'] for v in contributions.values())
        unresolved = sum(v['projected_uncertain'] for v in contributions.values())
        report['debates'] = {'strata': counts, 'by_automatic_flag': contributions,
                             'weighted_extinction_range_due_to_unresolved': [
                                 confirmed/key['population'], (confirmed + unresolved)/key['population']]}
    if args.pairs:
        rows = read_sheet(args.pairs, set(key['pairs']), ('a_correct', 'b_correct'))
        counts = Counter()
        for rid, labels in rows.items():
            order = ('a', 'b')
            if 'unsure' in labels:
                counts['uncertain'] += 1
            elif labels[0] == labels[1]:
                counts['not_a_correct_incorrect_pair'] += 1
            elif order[labels.index('yes')] == key['pairs'][rid]['automatic_correct']:
                counts['agrees'] += 1
            else:
                counts['reversed'] += 1
        report['pairs'] = dict(counts)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('results/e48_blind_review'))
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('export')
    prep.add_argument('--per-stratum', type=int, default=2)
    prep.add_argument('--pairs-per-benchmark', type=int, default=3)
    prep.set_defaults(operation=export)
    extraction = commands.add_parser('summarize')
    extraction.add_argument('--debates', type=Path)
    extraction.add_argument('--pairs', type=Path)
    extraction.set_defaults(operation=summarize)
    args = parser.parse_args()
    if args.command == 'export' and min(args.per_stratum, args.pairs_per_benchmark) < 1:
        parser.error('Sample sizes must be positive')
    if args.command == 'summarize' and not (args.debates or args.pairs):
        parser.error('Provide at least one adjudicated sheet')
    args.operation(args)


if __name__ == '__main__':
    main()
