"""Export the 325 core extinction cases for independent answer review."""
import argparse
import csv
import json
from pathlib import Path

from experiments.e26_independence import CORE, logdir
from experiments.e33_provenance_audit import attach_references, truthfulqa_references
from experiments.e3_router import prep_log
from src.utils.io_utils import read_jsonl


def records():
    references = truthfulqa_references()
    for benchmark in CORE:
        for path in sorted(Path(logdir('E_orig', benchmark)).glob(f'{benchmark}_seed*.jsonl')):
            for record in read_jsonl(path):
                record = attach_references(record, benchmark, references)
                log = prep_log(record, benchmark)
                if not any(log['ncorr']) or log['ncorr'][-1] > 0:
                    continue
                yield {
                    'benchmark': benchmark,
                    'question_id': record['question_id'],
                    'run': path.stem,
                    'question': record['question'],
                    'accepted_answers': json.dumps(
                        [record['ground_truth'], *(record.get('correct_answers') or [])],
                        ensure_ascii=False,
                    ),
                    'rounds': json.dumps(
                        [round_record['answers'] for round_record in record['rounds']], ensure_ascii=False,
                    ),
                    'correct_answer_present_in_history': '',
                    'correct_answer_present_in_final_round': '',
                    'possible_truncation_or_missing_answer': '',
                    'reviewer_notes': '',
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = list(records())
    if not rows:
        raise ValueError('No extinction cases found in the core archives')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} cases exported to {args.out}')


if __name__ == '__main__':
    main()
