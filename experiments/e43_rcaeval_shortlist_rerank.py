"""Rerank the frozen delayed-metrics Top-3 shortlist without new data preparation."""
import argparse
from pathlib import Path

from experiments import e41_rcaeval_multisource as re2
from experiments.e34_collective_reliability import fingerprint, read_json, run_lock
from experiments.e38_rcaeval import put_frozen

SOURCE = Path('results/rcaeval/re2-incomplete/delayed-metrics')
DESTINATION = SOURCE.with_name('delayed-metrics-top3')
MODE = 'metrics-shortlist-rerank'
SHORTLIST_SIZE = 3


def prepare(args):
    source_plan = read_json(args.source / f'{args.split}-plan.json')
    source_labels = read_json(args.source / f'{args.split}-labels.json')
    digest = fingerprint(source_plan)
    if source_labels['plan_sha256'] != digest:
        raise ValueError('The Stage A plan and labels must match')
    if (source_plan['split'] != args.split or source_plan.get('condition') != 'delayed-metrics'
            or source_plan.get('mode')):
        raise ValueError('Provide the original delayed-metrics plan for the selected split')
    design = {'mode': MODE, 'shortlist_size': SHORTLIST_SIZE, 'version': 1,
              'source_design_sha256': source_plan['design_sha256'],
              'shortlist_order_in_prompt': 'service_alias',
              'pool_reranking': 'only reorder positions backed by a vote or path score',
              'single_vote': 'put the explicitly chosen candidate first; otherwise keep metrics order',
              'archive_scoring_policy': 'archive'}
    cases, references = [], {}
    for case in source_plan['cases']:
        cid = case['id']
        ref = source_labels['cases'][cid]
        metrics = ref['signals']['metrics']
        shortlist = sorted(metrics, key=lambda a: (-metrics[a], a))[:SHORTLIST_SIZE]
        if not shortlist or not set(shortlist) <= set(case['services']):
            raise ValueError(f'{cid} does not have a usable metrics shortlist')
        cases.append({**case, 'candidate_pool': sorted(shortlist)})
        references[cid] = {**ref, 'metrics_shortlist': shortlist}
    plan = {**source_plan, 'cases': cases, 'mode': MODE, 'design_sha256': fingerprint(design),
            'source_plan_sha256': digest}
    coverage = sum(ref['gold'] in ref['metrics_shortlist'] for ref in references.values())
    correct = sum(ref['gold'] == ref['metrics_shortlist'][0] for ref in references.values())
    with run_lock(args.directory):
        put_frozen(args.directory / 'design.json', design)
        put_frozen(args.directory / f'{args.split}-plan.json', plan)
        put_frozen(args.directory / f'{args.split}-labels.json',
                   {'plan_sha256': fingerprint(plan), 'cases': references})
        put_frozen(args.directory / f'{args.split}-shortlist-audit.json', {
            'plan_sha256': fingerprint(plan), 'cases': len(cases),
            'groups': len({ref['group'] for ref in references.values()}),
            'metrics_top1_correct': correct, 'shortlist_contains_gold': coverage,
        })
    print(f'Prepared {len(cases)} {args.split} shortlists in {args.directory}')
    if args.split == 'dev':
        print(f'Metrics Top-1: {correct}/{len(cases)}; shortlist coverage: {coverage}/{len(cases)}')


def run_stage(args):
    plan = read_json(args.directory / f'{args.split}-plan.json')
    if plan.get('mode') != MODE or plan.get('split') != args.split:
        raise ValueError('Use the prepared Top-3 reranking plan for this split')
    operation = re2.run if args.command == 'run' else re2.analyze
    operation(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, operation in [('prepare', prepare), ('run', run_stage), ('analyze', run_stage)]:
        command = commands.add_parser(name)
        command.add_argument('--directory', type=Path, default=DESTINATION)
        command.add_argument('--split', choices=('dev', 'eval'), default='dev')
        command.set_defaults(operation=operation)
        if name == 'prepare':
            command.add_argument('--source', type=Path, default=SOURCE)
        else:
            command.add_argument('--stage', required=True,
                                 choices=tuple(re2.ARMS) if name == 'run' else ('round0', 'debate'))
    commands.choices['run'].add_argument('--ollama', default='http://localhost:11434')
    commands.choices['run'].add_argument('--timeout', type=int, default=360)
    commands.choices['run'].add_argument('--max-failures', type=int, default=3)
    commands.choices['analyze'].add_argument('--draws', type=int, default=4000)
    commands.choices['analyze'].add_argument('--compare', nargs='+',
                                            choices=('centralized_once', 'centralized', 'independent', 'shared'),
                                            default=[])
    args = parser.parse_args()
    if any(getattr(args, name, 1) < 1 for name in ('timeout', 'max_failures', 'draws')):
        parser.error('Timeout, maximum failures and draws must be positive')
    args.operation(args)


if __name__ == '__main__':
    main()
