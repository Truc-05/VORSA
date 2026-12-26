"""CPU-only file localization on public Python maintenance issues."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import NamedTemporaryFile
import warnings

import pandas as pd
import requests

from experiments.e34_collective_reliability import write_json

INDEX_URL = ('https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/main/'
             'data/test-00000-of-00001.parquet')
INDEX_SHA = '7a21f37b8bc179c7db5beeb14e88ac538ba283455c776e6b2535bbfb6e3551b4'
REPOSITORIES = {
    'matplotlib/matplotlib': ('dev', 'lib/matplotlib'),
    'sympy/sympy': ('dev', 'sympy'),
    'scikit-learn/scikit-learn': ('eval', 'sklearn'),
}
SEED = 2026
PER_REPO = 12
DEPTH = 5
SEED_DEPTH = 5
RRF_DEPTH = 20
RRF_OFFSET = 20
WORD = re.compile(r'[A-Za-z][A-Za-z0-9]*')
CAMEL = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
STOP = set('a an and are as at be by can class code def did do error for from get had has have how i if in is it '
           'me my no not of on or our out return should so than that the their them then there these this '
           'to try up use was we were what when where which while will with would you your'.split())


@dataclass
class SourceFile:
    terms: Counter
    names: Counter
    imports: tuple[str, ...]


def tokens(text):
    return [part.lower() for word in WORD.findall(text) for part in CAMEL.split(word)
            if len(part) > 1 and part.lower() not in STOP]


def download(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                for block in response.iter_content(chunk_size=1 << 20):
                    stream.write(block)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def choose(index, split):
    fields = ['repo', 'instance_id', 'base_commit', 'problem_statement', 'patch']
    if len(index) != 300 or index['instance_id'].duplicated().any():
        raise ValueError('Expected the 300 distinct SWE-bench Lite issues')
    selected = []
    for repo, (stage, _) in REPOSITORIES.items():
        if stage != split:
            continue
        rows = index.loc[index.repo == repo, fields].to_dict('records')
        sampled = sorted(rows, key=lambda r: hashlib.sha256(f"{SEED}|{r['instance_id']}".encode()).hexdigest())
        if len(sampled) < PER_REPO:
            raise ValueError(f'Insufficient issues for {repo}')
        for row in sampled[:PER_REPO]:
            if not re.fullmatch(r'[0-9a-f]{40}', row['base_commit']):
                raise ValueError(f"Unexpected Git commit for {row['instance_id']}")
            selected.append(row)
    return selected


def eligible(path, prefix):
    parts = PurePosixPath(path).parts
    return (path.startswith(prefix + '/') and path.endswith('.py')
            and 'tests' not in parts and 'testing' not in parts
            and not PurePosixPath(path).name.startswith('test_'))


def module(path):
    path = path.removeprefix('lib/').removesuffix('.py').removesuffix('/__init__')
    return path.replace('/', '.')


def code_info(path, text):
    names = tokens(path)
    imports = set()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError, RecursionError):
        tree = None
    if tree is not None:
        pkg = module(path).split('.')
        if not path.endswith('/__init__.py'):
            pkg.pop()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.extend(tokens(node.name))
            elif isinstance(node, ast.Import):
                imports.update(item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level > len(pkg):
                    continue
                stem = pkg[:len(pkg) - node.level + 1] if node.level else []
                base = '.'.join([*stem, *([node.module] if node.module else [])])
                imports.add(base)
                imports.update(f'{base}.{item.name}' for item in node.names if item.name != '*')
    return SourceFile(Counter(tokens(path) + tokens(text)), Counter(names), tuple(sorted(imports)))


def source_inventory(archive, prefix):
    files = {}
    with tarfile.open(archive, mode='r|gz') as bundle:
        for member in bundle:
            _, _, path = member.name.partition('/')
            if not member.isfile() or not eligible(path, prefix):
                continue
            stream = bundle.extractfile(member)
            if stream is not None:
                files[path] = code_info(path, stream.read().decode('utf-8', errors='replace'))
    if not files:
        raise ValueError(f'No Python package files in {archive}')
    return files


def bm25(query, profiles):
    doc_count = len(profiles)
    frequency = Counter(term for profile in profiles.values() for term in query if term in profile)
    idf = {term: math.log1p((doc_count - n + .5)/(n + .5)) for term, n in frequency.items()}
    lengths = {path: sum(profile.values()) for path, profile in profiles.items()}
    avg = sum(lengths.values()) / doc_count
    scores = {}
    for path, profile in profiles.items():
        norm = 1.2 * (.25 + .75 * lengths[path] / avg)
        values = sum(idf[term] * profile[term] * 2.2 / (profile[term] + norm)
                     for term in sorted(profile.keys() & idf.keys()))
        if values > 0:
            scores[path] = values
    return sorted(scores, key=lambda path: (-scores[path], path))


def import_neighbors(files, seeds):
    graph = defaultdict(set)
    lookup = {module(path): path for path in sorted(files)}
    for path, entry in files.items():
        for name in entry.imports:
            linked = lookup.get(name)
            if linked and linked != path:
                graph[path].add(linked)
                graph[linked].add(path)
    scores = defaultdict(float)
    for index, path in enumerate(seeds, 1):
        for linked in sorted(graph[path] - set(seeds)):
            scores[linked] += 1 / (index * len(graph[path]))
    return sorted(scores, key=lambda path: (-scores[path], path))


def fusion(rankings):
    scores = defaultdict(float)
    for ranked in rankings:
        for position, path in enumerate(ranked[:RRF_DEPTH], 1):
            scores[path] += 1 / (RRF_OFFSET + position)
    return sorted(scores, key=lambda path: (-scores[path], path))


def evaluate_issue(row, snapshots, online):
    repo, commit = row['repo'], row['base_commit']
    archive = snapshots / f'{commit}.tar.gz'
    if online:
        download(f'https://codeload.github.com/{repo}/tar.gz/{commit}', archive)
    files = source_inventory(archive, REPOSITORIES[repo][1])
    issue_terms = set(tokens(row['problem_statement']))
    text = bm25(issue_terms, {path: entry.terms for path, entry in files.items()})
    symbols = bm25(issue_terms, {path: entry.names for path, entry in files.items()})
    imports = import_neighbors(files, text[:SEED_DEPTH])
    ranks = {'bm25': text, 'symbols': symbols, 'imports': imports, 'rrf': fusion((text, symbols, imports))}
    # Reference patch paths are used after ranking. Newly created files cannot be localized at the base commit.
    modified = set(re.findall(r'^--- a/(.+)$', row['patch'], re.M))
    gold = sorted(modified & files.keys())
    return {'issue': row['instance_id'], 'repo': repo, 'base_commit': commit,
            'inventory_size': len(files), 'gold': gold,
            'top5': {name: paths[:DEPTH] for name, paths in ranks.items()}}


def summarize(rows):
    eligible_rows = [row for row in rows if row['gold']]
    if not eligible_rows:
        raise ValueError('No existing Python package files in the reference edits')
    metrics = {}
    for method in eligible_rows[0]['top5']:
        correct = [len(set(row['gold']) & set(row['top5'][method])) for row in eligible_rows]
        metrics[method] = {'hit_at_5': sum(n > 0 for n in correct),
                           'hit_at_1': sum(bool(set(row['gold']) & set(row['top5'][method][:1]))
                                           for row in eligible_rows),
                           'macro_recall_at_5': sum(n / len(row['gold']) for n, row in
                                                    zip(correct, eligible_rows, strict=True)) / len(eligible_rows)}
    cpu_rescue, lost, union_add = [], [], []
    for row in eligible_rows:
        gold = set(row['gold'])
        top = row['top5']
        bm25_hit, rrf_hit = bool(gold.intersection(top['bm25'])), bool(gold.intersection(top['rrf']))
        if rrf_hit and not bm25_hit:
            cpu_rescue.append(row['issue'])
        if bm25_hit and not rrf_hit:
            lost.append(row['issue'])
        if not bm25_hit and (gold.intersection(top['symbols']) or gold.intersection(top['imports'])):
            union_add.append(row['issue'])
    return {'sampled_issues': len(rows), 'eligible_issues': len(eligible_rows), 'metrics': metrics,
            'rrf_rescued_vs_bm25': cpu_rescue, 'rrf_harmed_vs_bm25': lost,
            'symbol_or_import_rescue_in_union': union_add,
            'excluded_issues': [row['issue'] for row in rows if not row['gold']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'eval'), default='dev')
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--snapshots', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.download:
        download(INDEX_URL, args.index)
    digest = hashlib.sha256(args.index.read_bytes()).hexdigest()
    if digest != INDEX_SHA:
        raise ValueError('The index differs from the frozen SWE-bench Lite Parquet')
    rows = choose(pd.read_parquet(args.index), args.split)
    reports = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(evaluate_issue, row, args.snapshots, args.download) for row in rows]
        for i, task in enumerate(futures, 1):
            reports.append(task.result())
            if i % 4 == 0 or i == len(rows):
                print(f'Localized {i}/{len(rows)} issues', flush=True)
    result = {'split': args.split, 'index_sha256': digest,
              'protocol': {'seed': SEED, 'sample_per_repository': PER_REPO, 'depth': DEPTH,
                           'import_bm25_seeds': SEED_DEPTH, 'rrf_depth': RRF_DEPTH, 'rrf_offset': RRF_OFFSET},
              'overall': summarize(reports),
              'by_repository': {repo: summarize([row for row in reports if row['repo'] == repo])
                                for repo in sorted({row['repo'] for row in reports})},
              'cases': reports}
    write_json(args.out, result)
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
