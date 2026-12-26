"""Plan and run fixed-budget provenance experiments. See experiments/E34_RUN.md."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import sys
import tempfile

from src.agents.base_agent import AgentResponse, BaseAgent
from src.agents.peer_agent import PERSONAS
from src.utils.answer_extract import robust_answer
from src.utils.io_utils import read_jsonl
from src.utils.scoring import _extract_number, _normalize_text, is_correct


MODELS = ("qwen2.5:3b-instruct", "phi4-mini:latest", "llama3.2:3b", "mistral:7b", "qwen2.5:7b")
ROLE_ORDER = ("careful", "skeptic", "bigpicture", "careful", "skeptic")
OVERLAPS = ("disjoint", "mixed", "shared")
TOPOLOGIES = ("chain", "star", "sparse", "random_tree", "complete")
MCQ = {"aqua", "bbh", "commonsenseqa", "mmlu", "arc", "synthetic"}
SUPPORTED = MCQ | {"gsm8k", "svamp", "strategyqa", "truthfulqa"}
SCHEMA = 1


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def seed_for(*parts):
    return int(fingerprint(parts)[:8], 16) & 0x7fff_ffff


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_questions(count, width, design_seed, offset):
    """Generate independently noisy source reports with known accuracy."""
    questions = []
    for number in range(offset, offset + count):
        rng = random.Random(seed_for(design_seed, "synthetic-corpus", number))
        answer = rng.choice(("A", "B"))
        packets = [
            {
                "id": f"{number}:{source}",
                "text": f"Report {source:02d} estimates outcome {answer if rng.random() < 0.75 else ('B' if answer == 'A' else 'A')}.",
            }
            for source in range(1, 2 * width + 1)
        ]
        questions.append({
            "benchmark": "synthetic", "question_id": f"reports-{number:05d}",
            "question": ("Which outcome occurred, A or B? The outcomes are initially equally likely. "
                         "Each distinct report is correct with probability 0.75. Repeated reports "
                         "from the same source describe the same observation."),
            "ground_truth": answer, "packets": packets,
        })
    return questions


def load_questions(args, width):
    if args.study in {"factorial", "display"} and not args.evidence:
        return synthetic_questions(args.questions, width, args.design_seed, args.offset)
    if args.evidence:
        rows = read_jsonl(args.evidence)
        sources = [("evidence", rows)]
    else:
        sources = [(bench, read_jsonl(Path("data/processed") / f"{bench}.jsonl")) for bench in args.benchmarks]
    excluded = set()
    if getattr(args, "exclude_archive", False):
        from experiments.e26_independence import BENCHES, CONFIGS, logdir
        for bench in BENCHES:
            for roster in CONFIGS:
                for path in Path(logdir(roster, bench)).glob(f"{bench}_seed*.jsonl"):
                    excluded.update((bench, str(r["question_id"])) for r in read_jsonl(path))
    questions = []
    for source, records in sources:
        records = [r for r in records if (r.get("benchmark", source), str(r["question_id"])) not in excluded]
        chosen = records[args.offset:args.offset + args.questions]
        if len(chosen) != args.questions:
            raise ValueError(f"{source} has only {len(chosen)} rows in the requested slice")
        for row in chosen:
            q = {**row, "benchmark": row.get("benchmark", source)}
            questions.append(q)
    return questions


def validate_question(q, width, evidence_required):
    if q.get("benchmark") not in SUPPORTED:
        raise ValueError(f"Unsupported benchmark: {q.get('benchmark')!r}")
    if any(not str(q.get(field, "")).strip() for field in ("question_id", "question", "ground_truth")):
        raise ValueError("Each question needs a question_id, question, and ground_truth")
    if evidence_required:
        packets = q.get("packets", [])
        if (len(packets) < 2 * width or any(not p.get("id") or not p.get("text") for p in packets)
                or len({p["id"] for p in packets}) != len(packets)):
            raise ValueError(f"{q['question_id']} needs at least {2 * width} distinct, nonempty evidence packets")


def assign_packets(q, width, overlap, key):
    if overlap is None:
        return [[] for _ in range(width)]
    packets = list(q["packets"])
    random.Random(seed_for(key, "packets")).shuffle(packets)
    if overlap == "shared":
        return [packets[:2] for _ in range(width)]
    if overlap == "mixed":
        return [[packets[0], packets[2 * i + 1]][::(-1 if i % 2 else 1)] for i in range(width)]
    return [packets[2 * i:2 * i + 2] for i in range(width)]


def incoming_edges(topology, width, key):
    """Adjacency lists indexed by recipient. Edge order matches display order."""
    rng = random.Random(seed_for(key, "graph"))
    nodes = list(range(width))
    rng.shuffle(nodes)
    if topology == "complete":
        edges = {(sender, target) for sender in nodes for target in nodes if sender != target}
    elif topology == "sparse":
        # A directed cycle plus distinct chords provides 2(n-1) actual messages.
        edges = {(nodes[i], nodes[(i + 1) % width]) for i in range(width)}
        other = sorted({(s, t) for s in nodes for t in nodes if s != t} - edges)
        edges.update(rng.sample(other, 2 * (width - 1) - len(edges)))
    else:
        if topology == "chain":
            links = list(zip(nodes, nodes[1:]))
        elif topology == "star":
            links = [(nodes[0], node) for node in nodes[1:]]
        elif topology == "random_tree":
            # Prüfer code gives a uniform labeled tree. A five-node draw can
            # happen to be a chain or star, which is recorded in the adjacency.
            import networkx as nx
            links = list(nx.from_prufer_sequence(rng.choices(range(width), k=width - 2)).edges)
        else:
            raise ValueError(f"Unknown topology: {topology}")
        edges = set(links) | {(b, a) for a, b in links}
    return [[sender for sender in nodes if (sender, target) in edges] for target in range(width)]


def study_conditions(study):
    if study == "matched-peer":
        return [
            {"arm": arm, "overlap": None, "topology": "complete", "sampling": False,
             "peer_visible": arm != "all-masked", "mask_target": arm == "target-masked"}
            for arm in ("visible", "target-masked", "all-masked")
        ]
    if study == "display":
        return [
            {"arm": f"display:{origin}", "overlap": "disjoint", "topology": "complete",
             "peer_visible": False, "sampling": False, "display_origin": origin}
            for origin in ("independent", "copied")
        ]
    if study == "factorial":
        return [
            {"arm": f"{overlap}:{'visible' if visible else 'masked'}",
             "overlap": overlap, "topology": "complete", "peer_visible": visible, "sampling": False}
            for overlap in OVERLAPS for visible in (False, True)
        ]
    topologies = TOPOLOGIES if study == "topology" else ("complete",)
    debaters = [
        {"arm": topology if study == "topology" else "debate",
         "overlap": None, "topology": topology, "peer_visible": True, "sampling": False}
        for topology in topologies
    ]
    if study == "compute-control":
        debaters.append({"arm": "private", "overlap": None, "topology": "complete",
                          "peer_visible": False, "sampling": False})
    if study in {"baselines", "compute-control"}:
        debaters.append({"arm": "independent", "overlap": None, "topology": "complete",
                         "peer_visible": False, "sampling": True})
    return debaters


def make_plan(args):
    models = tuple(args.models or MODELS[:5 if args.study == "topology" else 3])
    width = len(models)
    if len(set(models)) != width or not 3 <= width <= 5 or (args.study == "topology" and width < 5):
        raise ValueError("Use 3–5 distinct backbone names, or exactly 5 for the topology study")
    rounds = args.rounds if args.rounds is not None else (2 if args.study == "display" else 3)
    if args.study == "display" and rounds != 2:
        raise ValueError("The fixed-support display study has exactly two rounds")
    if args.questions < 1 or args.offset < 0 or rounds < 2 or args.max_tokens < 1:
        raise ValueError("Use positive question/token counts, a nonnegative offset, and at least two rounds")
    if not 0 <= args.temperature <= 2:
        raise ValueError("Temperature must be in [0, 2]")
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Seeds must be distinct")
    if args.judge_model and args.study != "baselines":
        raise ValueError("The optional external judge is available only for the baseline study")
    if args.evidence and args.study != "factorial":
        raise ValueError("Custom evidence packets are used by the factorial study")
    questions = load_questions(args, width)
    corpus = "synthetic_noisy_reports" if args.study in {"factorial", "display"} and not args.evidence else (
        "external_evidence" if args.evidence else "processed_benchmarks"
    )
    by_question = {}
    blocks = []
    for q in questions:
        validate_question(q, width, args.study in {"factorial", "display"})
        qkey = f"{q['benchmark']}:{q['question_id']}"
        if qkey in by_question:
            raise ValueError(f"Duplicate question: {qkey}")
        by_question[qkey] = q
        for seed in args.seeds:
            blocks.append((qkey, seed))
    rng = random.Random(args.design_seed)
    rng.shuffle(blocks)
    persona_order = list(ROLE_ORDER[:width])
    rng.shuffle(persona_order)
    trials = []
    crossed = getattr(args, "cross_personas", False)
    if crossed and width != 3:
        raise ValueError("The full persona crossing requires three distinct backbones")
    permutations_to_run = list(permutations(persona_order)) if crossed else [None]
    scheduled = [(qkey, seed, roles) for qkey, seed in blocks for roles in permutations_to_run]
    for block_index, (qkey, seed, roles) in enumerate(scheduled):
        block_fields = (args.study, qkey, seed, args.design_seed)
        if roles is not None:
            block_fields += (roles,)
        block = fingerprint(block_fields)[:16]
        role_assignment = roles or tuple(persona_order[(i + block_index) % width] for i in range(width))
        assignment = list(zip(models, role_assignment, strict=True))
        random.Random(seed_for(block, "position")).shuffle(assignment)
        arms = study_conditions(args.study)
        random.Random(seed_for(block, "arm-order")).shuffle(arms)
        for arm in arms:
            if args.study == "display":
                arm["display_answer"] = random.Random(seed_for(block, "nominated-answer")).choice(("A", "B"))
            trials.append({
                **arm, "id": fingerprint((block, arm["arm"]))[:20], "block": block,
                "question": qkey, "seed": seed, "assignments": assignment,
            })
    return {
        "schema": SCHEMA, "study": args.study, "corpus": corpus,
        "settings": {
            "rounds": rounds, "temperature": args.temperature, "max_tokens": args.max_tokens,
            **({"answer_first": True} if getattr(args, "answer_first", False) else {}),
        },
        "models": models, "judge_model": args.judge_model, "questions": by_question, "trials": trials,
    }


def budget(plan):
    calls_per_trial = plan["settings"]["rounds"] * len(plan["models"])
    judge_calls = sum(not t["sampling"] for t in plan["trials"]) if plan["judge_model"] else 0
    return {
        "study": plan["study"], "corpus": plan["corpus"], "questions": len(plan["questions"]),
        "trials": len(plan["trials"]), "arms": dict(Counter(t["arm"] for t in plan["trials"])),
        "calls_per_trial": calls_per_trial, "total_logical_calls": calls_per_trial * len(plan["trials"]),
        "extra_judge_calls_upper_bound": judge_calls,
    }


def answer_bucket(answer, reasoning, benchmark):
    text = robust_answer(answer, reasoning, benchmark)
    if text is None:
        return None
    if benchmark in MCQ:
        candidate = text.strip().strip("()[]{} .:").upper()
        choices = "AB" if benchmark == "synthetic" else "ABCDE"
        return candidate if len(candidate) == 1 and candidate in choices else None
    if benchmark == "strategyqa":
        candidate = text.strip().strip(".! ").lower()
        return {"yes": "yes", "true": "yes", "no": "no", "false": "no"}.get(candidate)
    if benchmark in {"gsm8k", "svamp"}:
        number = _extract_number(text)
        return str(round(number, 4)) if number is not None else None
    return _normalize_text(text) or None


def answer_correct(bucket, q):
    if q["benchmark"] == "synthetic":
        return bucket == q["ground_truth"]
    return is_correct(bucket, str(q["ground_truth"]), q["benchmark"], q.get("correct_answers"))


def make_prompt(q, persona, packets, prior=None, peer_display=None, display_origin=None, answer_first=False):
    prompt = [PERSONAS[persona], "", f"Question: {q['question']}"]
    if answer_first and q["benchmark"] == "synthetic":
        prompt.append(
            "Treat the distinct reports as independent conditional on the outcome. "
            "If the evidence is tied, make a best guess and still choose A or B."
        )
    if packets:
        prompt.extend(["", "Evidence:", *(packet["text"] for packet in packets)])
    if prior is not None:
        prompt.extend([
            "", f"Your previous answer: {prior['bucket'] or '[unavailable]'}",
            ("Displayed recommendations and their labeled origin (masked entries provide no information):"
             if display_origin else "Previous peer answers (masked entries provide no information):"),
            *(f"- {answer if answer is not None else '[masked]'}" for answer in peer_display),
            "Reconsider your answer based on the information available.",
        ])
    if q["benchmark"] == "synthetic":
        rule = "Use exactly A or B for the answer."
    elif q["benchmark"] in MCQ:
        rule = "Use only the option letter for the answer."
    elif q["benchmark"] == "strategyqa":
        rule = "Use exactly yes or no for the answer."
    elif q["benchmark"] in {"gsm8k", "svamp"}:
        rule = "Use only the number for the answer."
    else:
        rule = "Keep the answer brief."
    if answer_first:
        return "\n".join([
            *prompt, "", rule, "Put the answer on the first line, then give at most one sentence of reasoning:",
            "ANSWER: <answer>", "REASONING: <one sentence>",
        ])
    return "\n".join([*prompt, "", rule, "Respond in two fields:", "REASONING: <reasoning>", "ANSWER: <answer>"])


class OllamaClient(BaseAgent):
    """Same answer parser as the existing debate runner, with seeded Ollama usage logging."""

    def __init__(self, url, timeout):
        import requests

        super().__init__("", "experiment", 0, url.rstrip("/"), timeout=timeout)
        self.session = requests.Session()

    def check_models(self, models):
        import requests

        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=min(self.timeout, 10))
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise ValueError(f"Cannot list models at {self.base_url}. Check that Ollama is running: {exc}") from exc
        try:
            installed = {row.get("name") or row["model"] for row in response.json()["models"]}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid model list from {self.base_url}/api/tags") from exc
        missing = []
        for model in dict.fromkeys(models):
            tag = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
            if tag not in installed:
                missing.append(tag)
        if missing:
            raise ValueError(f"Missing Ollama model tags: {', '.join(missing)}. Pull these exact tags before resuming.")

    def __call__(self, model, prompt, seed, settings, q, packets, shown):
        response = self.session.post(
            f"{self.base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": {
                "seed": seed, "temperature": settings["temperature"], "num_predict": settings["max_tokens"],
                **({"num_ctx": settings["num_ctx"]} if "num_ctx" in settings else {}),
            }},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return self._parse_response(payload["response"]), {
            "prompt_tokens": payload.get("prompt_eval_count"),
            "completion_tokens": payload.get("eval_count"),
            "stop_reason": payload.get("done_reason"),
        }


def mock_answer(model, prompt, seed, settings, q, packets, shown):
    """Explicit test double. Mock outcomes never enter a real run directory."""
    rng = random.Random(seed)
    if shown and rng.random() < 0.55:
        counts = Counter(shown)
        answer = max(counts, key=counts.get)
    elif q["benchmark"] == "synthetic":
        counts = Counter(packet["text"].strip(".").split()[-1] for packet in packets)
        answer = max(("A", "B"), key=lambda option: (counts[option], rng.random()))
    elif rng.random() < 0.60:
        answer = str(q["ground_truth"])
    elif q["benchmark"] in MCQ:
        answer = next(option for option in "ABCDE" if option != str(q["ground_truth"]))
    elif q["benchmark"] == "strategyqa":
        answer = "no" if q["ground_truth"] == "yes" else "yes"
    elif q["benchmark"] in {"gsm8k", "svamp"}:
        answer = str(float(_extract_number(str(q["ground_truth"]))) + 1)
    else:
        answer = "unknown"
    raw = f"REASONING: synthetic runner check\nANSWER: {answer}"
    return AgentResponse(answer, "synthetic runner check", raw), {
        "prompt_tokens": None, "completion_tokens": None, "stop_reason": "mock",
    }


def judge_candidates(model, trial, q, rounds, generate, settings):
    pool = {r["bucket"]: r["correct"] for row in rounds for r in row if r["bucket"] is not None}
    seed = seed_for(trial["block"], "judge")
    rng = random.Random(seed)
    candidates = sorted(pool)
    rng.shuffle(candidates)
    if not candidates:
        return {"bucket": None, "correct": False, "calls": 0}
    prompt = "\n".join([
        f"Question: {q['question']}",
        "Choose the numbered candidate that best answers the question.",
        *(f"{i + 1}. {candidate}" for i, candidate in enumerate(candidates)),
        "REASONING: <explanation>",
        "ANSWER: <candidate number only>",
    ])
    if generate is mock_answer:
        choice = str(rng.randint(1, len(candidates)))
        parsed = AgentResponse(choice, "", f"ANSWER: {choice}")
        usage = {"prompt_tokens": None, "completion_tokens": None, "stop_reason": "mock"}
    else:
        parsed, usage = generate(model, prompt, seed, settings, q, [], [])
    answer = parsed.answer.strip().strip("(). ")
    index = int(answer) - 1 if answer.isascii() and answer.isdigit() and len(answer) <= 2 else -1
    h = candidates[index] if 0 <= index < len(candidates) else None
    return {"bucket": h, "correct": pool.get(h, False), "calls": 1, "raw_text": parsed.raw_text, **usage}


def nominated_peer_answer(previous, agent, incoming):
    own = previous[agent]["bucket"]
    if own is None:
        return None
    return next((previous[j]["bucket"] for j in incoming
                 if previous[j]["bucket"] not in (own, None)), None)


def run_trial(plan, trial, generate):
    q = plan["questions"][trial["question"]]
    settings = plan["settings"]
    assignments = trial["assignments"]
    width = len(assignments)
    packets = assign_packets(q, width, trial["overlap"], trial["block"])
    incoming = incoming_edges(trial["topology"], width, trial["block"])
    rounds = []
    display_origin = trial.get("display_origin")
    for r in range(settings["rounds"]):
        previous = rounds[-1] if r and not trial["sampling"] else None
        responses = []
        for i, (model, persona) in enumerate(assignments):
            visible = incoming[i] if previous is not None and trial["peer_visible"] else []
            shown_answers = [previous[j]["bucket"] for j in visible]
            display = shown_answers.copy()
            if r == 1 and trial.get("mask_target"):
                target = nominated_peer_answer(previous, i, incoming[i])
                display = [None if answer == target else answer for answer in shown_answers]
                visible = [j for j, answer in zip(visible, shown_answers) if answer != target or target is None]
                shown_answers = display.copy()
            if previous is not None and display_origin:
                answer = trial["display_answer"]
                second_origin = "own answer" if display_origin == "independent" else "copied from recommender 1"
                shown_answers = [answer, answer]
                display = [f"{answer} (own answer)", f"{answer} ({second_origin})"]
            display += [None] * (width - 1 - len(display))
            prompt = make_prompt(
                q, persona, packets[i], None if previous is None else previous[i], display, display_origin,
                answer_first=settings.get("answer_first", False),
            )
            call_seed = seed_for(trial["block"], "model-call", i, r)
            parsed, usage = generate(model, prompt, call_seed, settings, q, packets[i], [h for h in shown_answers if h])
            bucket = answer_bucket(parsed.answer, parsed.reasoning, q["benchmark"])
            responses.append({
                "bucket": bucket, "correct": answer_correct(bucket, q),
                "raw_text": parsed.raw_text, "visible_peers": visible,
                "displayed_recommendations": shown_answers if display_origin else [],
                "seed": call_seed, **usage,
            })
        rounds.append(responses)
    judge = None
    if plan["judge_model"] and not trial["sampling"]:
        judge = judge_candidates(plan["judge_model"], trial, q, rounds, generate, settings)
    return {
        "trial": trial, "benchmark": q["benchmark"], "judge": judge, "packets": [[p["id"] for p in ps] for ps in packets],
        "assigned_incoming": incoming, "rounds": rounds,
    }


@contextmanager
def run_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another runner is writing {output}") from exc
        yield


def run(args):
    plan = read_json(args.plan)
    if plan.get("schema") != SCHEMA:
        raise ValueError("Unsupported plan schema")
    metadata = {
        "schema": SCHEMA, "plan_sha256": fingerprint(plan), "mock": args.mock,
        "ollama_url": None if args.mock else args.ollama_url.rstrip("/"),
    }
    with run_lock(args.out):
        metadata_path = args.out / "run.json"
        if metadata_path.exists() and read_json(metadata_path) != metadata:
            raise ValueError("Output directory belongs to another plan, endpoint, or mock setting")
        if not metadata_path.exists():
            if (args.out / "trials").exists():
                raise ValueError("Found existing trial data without run metadata")
            write_json(metadata_path, metadata)
        generate = mock_answer if args.mock else OllamaClient(args.ollama_url, args.timeout)
        pending = [trial for trial in plan["trials"] if not (args.out / "trials" / f"{trial['id']}.json").is_file()]
        if pending and not args.mock:
            required = [model for trial in pending for model, _ in trial["assignments"]]
            if plan["judge_model"] and any(not trial["sampling"] for trial in pending):
                required.append(plan["judge_model"])
            generate.check_models(required)
        done, failures = 0, []
        for trial in plan["trials"]:
            target = args.out / "trials" / f"{trial['id']}.json"
            if not target.exists():
                try:
                    write_json(target, run_trial(plan, trial, generate))
                except Exception as exc:
                    failures.append(trial["id"])
                    print(f"{trial['id']} {trial['arm']}: {exc}", file=sys.stderr, flush=True)
                    if len(failures) >= args.stop_after_errors:
                        break
                    continue
            done += 1
            if done % 10 == 0 or done == len(plan["trials"]):
                print(f"{done}/{len(plan['trials'])} completed", flush=True)
        print(json.dumps({"complete": done, "planned": len(plan["trials"]), "failed_this_run": failures}))
        return 1 if done != len(plan["trials"]) else 0


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    plan = stages.add_parser("plan")
    plan.add_argument("--study", choices=("factorial", "display", "topology", "baselines", "matched-peer", "compute-control"), required=True)
    plan.add_argument("--questions", type=int, default=20, help="Question count per benchmark or corpus")
    plan.add_argument("--offset", type=int, default=0)
    plan.add_argument("--exclude-archive", action="store_true", help="Exclude question IDs appearing in the five-roster archive")
    plan.add_argument("--cross-personas", action="store_true", help="Run all six assignments of three personas to three backbones within each item and seed")
    plan.add_argument("--benchmarks", nargs="+", default=["gsm8k", "strategyqa", "bbh"],
                      choices=sorted(SUPPORTED - {"synthetic"}))
    plan.add_argument("--evidence", type=Path)
    plan.add_argument("--models", nargs="+")
    plan.add_argument("--judge-model", help="Optional Ollama tag for an extra judge call on each debate")
    plan.add_argument("--seeds", nargs="+", type=int, default=[42])
    plan.add_argument("--design-seed", type=int, default=707)
    plan.add_argument("--rounds", type=int, help="Defaults to 3, or 2 for fixed support")
    plan.add_argument("--temperature", type=float, default=0.4)
    plan.add_argument("--max-tokens", type=int, default=256)
    plan.add_argument("--answer-first", action="store_true",
                      help="Put the answer before a one-sentence explanation; clarify tie handling on synthetic tasks")
    plan.add_argument("--out", type=Path, required=True, help="New JSON plan file")
    runner = stages.add_parser("run")
    runner.add_argument("--plan", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--mock", action="store_true")
    runner.add_argument("--ollama-url", default="http://localhost:11434")
    runner.add_argument("--timeout", type=float, default=180)
    runner.add_argument("--stop-after-errors", type=int, default=1)
    analysis = stages.add_parser("analyze")
    analysis.add_argument("--plan", type=Path, required=True)
    analysis.add_argument("--out", type=Path, required=True, help="Run directory")
    analysis.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    try:
        if args.stage == "plan":
            generated = make_plan(args)
            if args.out.exists() and fingerprint(read_json(args.out)) != fingerprint(generated):
                raise ValueError(f"Plan already exists with different contents: {args.out}")
            write_json(args.out, generated)
            print(json.dumps(budget(generated), indent=2))
            return 0
        if args.stage == "run":
            if args.stop_after_errors < 1 or args.timeout <= 0:
                raise ValueError("Use a positive timeout and error limit")
            return run(args)
        from experiments.e34_analysis import analyze
        analyze(args.plan, args.out, args.bootstrap)
        return 0
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(cli())
