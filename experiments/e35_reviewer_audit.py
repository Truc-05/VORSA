"""Question-disjoint selector and transcript reconstruction audits on the frozen logs."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
from math import lcm
import json
from pathlib import Path
import random
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.e26_independence import BENCHES, CONFIGS, CORE, logdir, matched_stratum
from experiments.e33_provenance_audit import (
    attach_references, bootstrap_coefficients, candidate_rows, load_debates, majority, truthfulqa_references,
)
from experiments.e34_collective_reliability import fingerprint, write_json
from experiments.e4a_extinction_anatomy import bucket
from src.utils.answer_extract import robust_answer, _degenerate
from src.utils.io_utils import read_jsonl
from src.utils.scoring import _normalize_text, is_correct


def intervals(groups, values, draws):
    """Paired question-cluster interval with the same repeat weights as the point estimate."""
    totals = defaultdict(lambda: [0, 0.0])
    for group, value in zip(groups, values, strict=True):
        totals[group][0] += 1
        totals[group][1] += value
    n, delta = np.asarray(list(totals.values())).T
    samples = np.random.default_rng(42).integers(0, len(n), (draws, len(n)))
    boot = delta[samples].sum(axis=1) / n[samples].sum(axis=1)
    return {"estimate": float(delta.sum() / n.sum()), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def fit_predictions(features, labels, train, test):
    output = {}
    for name, x in {"support": features[:, :1], "provenance": features}.items():
        learner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        learner.fit(x[train], labels[train])
        output[name] = learner.decision_function(x[test])
    return output


def free_mad_expected_accuracy(rounds, correct):
    """Replay Cui et al.'s Algorithm 1 score at the published default weights."""
    unit = lcm(*range(1, len(rounds) + 1))
    scores = Counter({h: 20 * unit * count for h, count in Counter(rounds[0].values()).items()})
    for r, (previous, current) in enumerate(zip(rounds, rounds[1:]), start=1):
        discount = unit // (r + 1)
        for agent, answer in current.items():
            old = previous.get(agent)
            if answer == old:
                scores[answer] += 20 * discount
            else:
                if old in scores:
                    scores[old] -= 25 * discount
                scores[answer] += 30 * discount
    scores.pop(None, None)
    best = max(scores.values(), default=None)
    ties = [h for h, score in scores.items() if score == best]
    return sum(h in correct for h in ties) / len(ties) if ties else 0.0


def summarize_picks(choices, draws):
    groups = [row["group"] for row in choices]
    accuracy_names = {
        "final_plurality", "round0_plurality", "round0_competence", "free_mad_score",
        "support_history", "support_final", "provenance_history", "provenance_final",
        "round0_recall", "support_round0", "provenance_round0",
        "persistence", "frequency_final_ties", "lost_correct", "history_recall", "final_recall",
    }
    values = {name: np.array([row[name] for row in choices], dtype=float if name == "free_mad_score" else int)
              for name in accuracy_names if name in choices[0]}
    report = {
        "questions": len(set(groups)), "debates": len(choices),
        "accuracy": {name: float(ys.mean()) for name, ys in values.items() if name != "lost_correct"},
        "lost_correct": int(values["lost_correct"].sum()),
        "mean_candidate_counts": {
            "history": float(np.mean([row["n_history"] for row in choices])),
            "final": float(np.mean([row["n_final"] for row in choices])),
        },
    }
    comparisons = [
        ("provenance_history", "support_history"), ("provenance_final", "support_final"),
        ("support_history", "support_final"), ("provenance_history", "provenance_final"),
        ("provenance_history", "final_plurality"), ("provenance_history", "round0_plurality"),
        ("provenance_history", "persistence"), ("provenance_history", "frequency_final_ties"),
        ("provenance_history", "free_mad_score"),
        ("provenance_history", "round0_competence"),
    ]
    report["paired"] = {f"{a}-vs-{b}": intervals(groups, values[a] - values[b], draws)
                       for a, b in comparisons if a in values and b in values}
    report["extinction"] = intervals(groups, values["lost_correct"], draws)
    report["paired"]["pool-by-provenance"] = intervals(
        groups, values["provenance_history"] - values["support_history"]
        - values["provenance_final"] + values["support_final"], draws,
    )
    report["policy_events"] = {
        name: {
            "recovers_extinct_correct": int(np.count_nonzero(ys & values["lost_correct"])),
            "overturns_correct_final_plurality_to_wrong": int(np.count_nonzero((1 - ys) & values["final_plurality"])),
        }
        for name, ys in values.items() if name in {
            "support_final", "support_history", "provenance_final", "provenance_history",
        }
    }
    return report


def evaluate(debates, rows, scheme, draws, return_choices=False):
    features = np.array([[r[k] for k in ("n_support", "n_independent", "persistence", "first")] for r in rows])
    labels = np.array([r["correct"] for r in rows])
    row_debate = np.array([r["di"] for r in rows])
    groups = np.array([d["group"] for d in debates])
    group_folds = [
        (groups[train], groups[test]) for train, test in GroupKFold(5).split(groups, groups=groups)
    ]
    if scheme == "core_question_folds":
        core = np.array([d["config"] == "E_orig" and d["bench"] in CORE for d in debates])
        candidate_mask = core[row_debate]
        core_groups = groups[row_debate[candidate_mask]]
        group_folds = [(np.unique(core_groups[tr]), np.unique(core_groups[te]))
                       for tr, te in GroupKFold(5).split(core_groups, groups=core_groups)]
        splits = ((None, np.isin(groups[row_debate], tr) & candidate_mask,
                   np.isin(groups, te) & core) for tr, te in group_folds)
    elif scheme == "suite_question_folds":
        splits = ((None, np.isin(groups[row_debate], tr), np.isin(groups, te)) for tr, te in group_folds)
    elif scheme == "leave_benchmark_out":
        bench = np.array([d["bench"] for d in debates])
        splits = ((b, bench[row_debate] != b, bench == b) for b in sorted(set(bench)))
    else:
        # A new roster and a new benchmark item at the same time. Using the
        # same item from any other ensemble would undermine a transfer test.
        cfg = np.array([d["config"] for d in debates])
        splits = ((c, (cfg[row_debate] != c) & np.isin(groups[row_debate], tr),
                   (cfg == c) & np.isin(groups, te)) for c in sorted(set(cfg)) for tr, te in group_folds)
    choices, strata = [], defaultdict(list)
    calibration_rows = []
    for label, train, test_debates in splits:
        test_indices = np.flatnonzero(test_debates[row_debate])
        scores = fit_predictions(features, labels, train, test_indices)
        probabilities = {name: 1 / (1 + np.exp(-np.clip(score, -35, 35)))
                         for name, score in scores.items()}
        for local, ri in enumerate(test_indices):
            calibration_rows.append({
                "group": groups[row_debate[ri]], "correct": int(labels[ri]),
                "support": float(probabilities["support"][local]),
                "provenance": float(probabilities["provenance"][local]),
            })
        candidates = defaultdict(list)
        for local, ri in enumerate(test_indices):
            candidates[row_debate[ri]].append((ri, {name: by[local] for name, by in scores.items()}))
        for i in np.flatnonzero(test_debates):
            d = debates[i]
            pool = candidates.get(i, [])
            final = {h for h in d["buckets"][-1].values() if h is not None}
            initial = {h for h in d["buckets"][0].values() if h is not None}
            candidate_pools = {"history": None, "final": final, "round0": initial}
            labels_by_hypothesis = {rows[ri]["hypothesis"]: rows[ri]["correct"] for ri, _ in pool}
            gold = {h for h, correct in labels_by_hypothesis.items() if correct}
            row = {"group": d["group"],
                   "lost_correct": bool(gold and not (gold & final)),
                   "round0_recall": bool(gold & initial),
                   "history_recall": bool(gold), "final_recall": bool(gold & final),
                   "cell": d["cell"],
                   "final_plurality": majority(d["buckets"][-1].values()) in gold,
                   "round0_plurality": majority(d["buckets"][0].values()) in gold,
                   "free_mad_score": free_mad_expected_accuracy(d["buckets"], gold),
                   "n_history": len(set().union(*(set(r.values()) for r in d["buckets"])) - {None}),
                   "n_final": len({h for h in d["buckets"][-1].values() if h is not None})}
            if scheme == "core_question_folds":
                competence = defaultdict(list)
                train_debates = sorted({rows[ri]["di"] for ri in np.flatnonzero(train)})
                for train_di in train_debates:
                    train_d = debates[train_di]
                    for agent, ok in train_d["labels"][0].items():
                        competence[train_d["bench"], agent].append(
                            bool(ok and train_d["buckets"][0][agent] is not None))
                weights = {key: float(np.mean(value)) for key, value in competence.items()}
                weighted = defaultdict(float)
                for agent, hypothesis in d["buckets"][0].items():
                    if hypothesis is not None:
                        weighted[hypothesis] += weights.get((d["bench"], agent), 0.0)
                pick = max(weighted, key=weighted.get, default=None)
                row["round0_competence"] = pick in gold
            for feat in scores:
                for name, hypotheses in candidate_pools.items():
                    available = [r for r in pool if hypotheses is None or rows[r[0]]["hypothesis"] in hypotheses]
                    pick = max(available, key=lambda x: (x[1][feat], features[x[0], 0], str(rows[x[0]]["hypothesis"])),
                               default=None)
                    row[f"{feat}_{name}"] = bool(pick is not None and labels[pick[0]])
            for name, feature in (("persistence", 2), ("frequency_final_ties", 0)):
                # The untrained control uses persistence or cumulative support
                # with final support as a predeclared tie break, then canonical order.
                pick = max(pool, key=lambda x: (features[x[0], feature],
                           sum(h == rows[x[0]]["hypothesis"] for h in d["buckets"][-1].values()),
                           str(rows[x[0]]["hypothesis"])), default=None)
                row[name] = bool(pick is not None and labels[pick[0]])
            choices.append(row)
            strata[label or d["bench"]].append(row)
            if scheme == "core_question_folds":
                strata[f"seed:{d['seed_file'].split('_seed')[-1].split('.')[0]}"].append(row)
    calibration = summarize_calibration(calibration_rows, draws)
    result = {"pooled": summarize_picks(choices, draws), "calibration": calibration,
              "by_setting": {key: summarize_picks(value, draws) for key, value in sorted(strata.items())}}
    return (result, choices) if return_choices else result


def summarize_calibration(rows, draws):
    """Candidate-level OOF scores with paired bootstrap resampling by question."""
    if not rows:
        return {}
    groups = sorted({row["group"] for row in rows})
    grouped = {group: [row for row in rows if row["group"] == group] for group in groups}
    metrics = {}
    losses = {}
    for name in ("support", "provenance"):
        squared, nll = [], []
        for row in rows:
            prob = min(max(row[name], 1e-12), 1 - 1e-12)
            label = row["correct"]
            squared.append((prob - label) ** 2)
            nll.append(-(label * np.log(prob) + (1 - label) * np.log(1 - prob)))
        losses[name] = {"brier": np.asarray(squared), "nll": np.asarray(nll)}
        metrics[name] = {"brier": float(np.mean(squared)), "nll": float(np.mean(nll))}

    # Paired support-minus-provenance differences; positive values favor provenance.
    row_index = {group: [i for i, row in enumerate(rows) if row["group"] == group] for group in groups}
    rng = np.random.default_rng(42)
    sampled = rng.integers(0, len(groups), (draws, len(groups)))
    paired = {}
    for metric in ("brier", "nll"):
        diff = losses["support"][metric] - losses["provenance"][metric]
        sums = np.array([diff[idx].sum() for idx in row_index.values()])
        counts = np.array([len(idx) for idx in row_index.values()])
        boot = (sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1))
        paired[metric] = {"estimate": float(diff.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()}
    return {"scores": metrics, "paired_support_minus_provenance": paired,
            "candidates": len(rows), "questions": len(groups)}


def origin_at_round0(debates, rows, draws):
    initial = [r for r in rows if r["n_independent"] > 0]
    features = np.array([[r["n_independent"], r["n_support"]] for r in initial])
    labels = np.array([r["correct"] for r in initial])
    groups = [debates[r["di"]]["group"] for r in initial]
    return {
        "candidates": len(initial), "questions": len(set(groups)),
        "fit": bootstrap_coefficients(features, labels, groups, draws),
        "matched_support_strata": matched_stratum(initial),
    }


def within_debate_support(debates, rows, draws):
    by_debate_and_support = defaultdict(list)
    for row in rows:
        by_debate_and_support[row["di"], row["n_support"]].append(row)
    summary = {}
    for initial_only in (False, True):
        outcomes, items = [], []
        contributing_debates = set()
        for (di, _), candidates in by_debate_and_support.items():
            pool = [r for r in candidates if not initial_only or r["n_independent"]]
            for left, right in combinations(pool, 2):
                if left["correct"] == right["correct"]:
                    continue
                correct, wrong = (left, right) if left["correct"] else (right, left)
                outcomes.append(np.sign(correct["n_independent"] - wrong["n_independent"]))
                items.append(debates[di]["group"])
                contributing_debates.add(di)
        summary["initial_only" if initial_only else "all"] = {
            "pairs": len(outcomes), "debates": len(contributing_debates), "questions": len(set(items)),
            "higher": outcomes.count(1), "equal": outcomes.count(0), "lower": outcomes.count(-1),
            "preference_with_ties_split": intervals(items, (1 + np.asarray(outcomes)) / 2, draws),
        }
    return summary


def surface_key(text):
    return " ".join(re.findall(r"\w+", text.casefold())) or text


def archive_reconstruction(draws):
    references = truthfulqa_references()
    reconstruction = defaultdict(list)
    frontier = defaultdict(Counter)
    missing_reasons = defaultdict(Counter)
    truth_pairs = {}
    for cfg in ("E_orig", "E_frontier", "E_strong24"):
        for bench in (CORE if cfg == "E_orig" else BENCHES):
            for path in sorted(Path(logdir(cfg, bench)).glob(f"{bench}_seed*.jsonl")):
                for raw in read_jsonl(path):
                    item = attach_references(raw, bench, references)
                    qkey = f"{bench}|{item['question_id']}"
                    d = {"bench": bench, "group": qkey}
                    ref_keys = {_normalize_text(str(a)) for a in [
                        item["ground_truth"], *(item.get("correct_answers") or [])
                    ]}
                    scores = defaultdict(list)
                    round_pairs = []
                    for r, state in enumerate(item["rounds"]):
                        cases = defaultdict(list)
                        answers = state["answers"]
                        for response in answers.values():
                            answer, reasoning = response["answer"], response["reasoning"]
                            recovered = robust_answer(answer, reasoning, bench)
                            b = bucket(recovered, bench)
                            base_ok = b is not None and is_correct(
                                recovered, item["ground_truth"], bench, item.get("correct_answers"))
                            if cfg != "E_orig":
                                reason = ("missing_bucket" if b is None else "rescued_degenerate_span"
                                          if _degenerate(answer) else "nondegenerate_span")
                                key = (cfg, bench, r)
                                frontier[key][reason] += 1
                                if b is None:
                                    if not (answer or "").strip():
                                        missing_reasons[key]["empty_logged_span"] += 1
                                    elif _degenerate(answer):
                                        missing_reasons[key]["degenerate_logged_span"] += 1
                                    else:
                                        missing_reasons[key]["unscorable_nonempty_span"] += 1
                                continue
                            direct = bucket(answer, bench) if answer and not _degenerate(answer) else None
                            cases["robust"].append((b, base_ok))
                            cases["span_only"].append((direct, direct is not None and is_correct(
                                answer, item["ground_truth"], bench, item.get("correct_answers"))))
                            if bench == "truthfulqa":
                                exact = b is not None and _normalize_text(recovered) in ref_keys
                                cases["exact_reference"].append((b, bool(exact)))
                                cases["surface_merge"].append((surface_key(b) if b is not None else None, base_ok))
                                cases["accepted_reference_class"].append(
                                    ("<acceptable>" if exact else b, base_ok))
                        for setting, vals in cases.items():
                            scores[setting].append(vals)
                        if bench == "truthfulqa" and cfg == "E_orig":
                            round_pairs.append([(v["answer"], bucket(robust_answer(v["answer"], v["reasoning"], bench), bench))
                                                for v in answers.values()])
                    if cfg != "E_orig":
                        continue
                    for setting, rounds in scores.items():
                        history = any(ok for row in rounds for _, ok in row)
                        final = any(ok for _, ok in rounds[-1])
                        adoption = sum(
                            h is not None and last[i][0] not in (None, h) and
                            any(peer != i and prev == h for peer, (prev, _) in enumerate(last))
                            for last, current in zip(rounds, rounds[1:]) for i, (h, _) in enumerate(current)
                        )
                        pool = {h for row in rounds for h, _ in row if h is not None}
                        reconstruction[bench, setting].append((d, history, final, int(history and not final), adoption, len(pool)))
                    for prev, follow in zip(round_pairs, round_pairs[1:]):
                        for receiver, (answer, key) in enumerate(follow):
                            for sender, (peer, peer_key) in enumerate(prev):
                                if receiver != sender and key and peer_key and answer and peer:
                                    pair = tuple(sorted((answer, peer)))
                                    uid = fingerprint((qkey, pair))[:20]
                                    truth_pairs[uid] = (item["question"], *pair, key == peer_key)
    out = []
    for (bench, setting), rows in reconstruction.items():
        primary = reconstruction[bench, "robust"]
        out.append({
            "benchmark": bench, "extractor": setting, "debates": len(rows),
            "history_recall": float(np.mean([r[1] for r in rows])),
            "final_recall": float(np.mean([r[2] for r in rows])),
            "extinction": float(np.mean([r[3] for r in rows])),
            "extinction_delta": intervals([r[0]["group"] for r in rows], [a[3]-b[3] for a,b in zip(rows, primary)], draws),
            "peer_compatible_transitions": int(sum(r[4] for r in rows)),
            "candidate_pool_mean": float(np.mean([r[5] for r in rows])),
        })
    result = {
        "extraction": out,
        "frontier_by_round": [
            {"ensemble": cfg, "benchmark": bench, "round": r, **dict(counts),
             "missing_by_logged_span": dict(missing_reasons[cfg, bench, r])}
            for (cfg, bench, r), counts in sorted(frontier.items())
        ],
    }
    return result, truth_pairs


def load_pair_verdicts(path, pairs):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = "\t" if "\t" in stream.readline() else ","
        stream.seek(0)
        rows = [row for row in csv.DictReader(stream, delimiter=delimiter) if any(row.values())]
    verdicts = {}
    for row in rows:
        pid = row["pair_id"]
        verdict = row["equivalent_yes_no_unsure"].strip().casefold()
        if pid in verdicts or pid not in pairs or verdict not in {"yes", "no", "unsure"}:
            raise ValueError(f"Invalid ID, repeated ID, or incomplete verdict for {pid}")
        question, first, second, _ = pairs[pid]
        if row["question"] != question or sorted((row["answer_1"], row["answer_2"])) != [first, second]:
            raise ValueError(f"The question or answers changed for {pid}")
        verdicts[pid] = verdict
    return verdicts, len({row["question"] for row in rows})


def audit_annotated_pairs(path, pairs, draws, second_path=None):
    verdicts, n_questions = load_pair_verdicts(path, pairs)
    agreement = {}
    if second_path:
        second, _ = load_pair_verdicts(second_path, pairs)
        if verdicts.keys() != second.keys():
            raise ValueError("The two annotation files must contain the same pair IDs")
        first_labels = list(verdicts.values())
        second_labels = [second[pid] for pid in verdicts]
        classes = ("yes", "no", "unsure")
        cross = Counter(zip(first_labels, second_labels))
        agreement = {
            "agreed": sum(cross[c, c] for c in classes),
            "cohen_kappa": float(cohen_kappa_score(first_labels, second_labels, labels=classes)),
            "label_counts": {a: {b: cross[a, b] for b in classes} for a in classes},
            "replay_uses_only_agreed_yes_or_no": True,
        }
        verdicts = {pid: label if label == second[pid] else "unsure" for pid, label in verdicts.items()}
    counts = {"same": Counter(), "different": Counter()}
    for pid, verdict in verdicts.items():
        counts["same" if pairs[pid][-1] else "different"][verdict] += 1

    groups, before, after = [], [], []
    extinction_before, extinction_after = [], []
    matched_occurrences = Counter()
    references = truthfulqa_references()
    for log in sorted(Path(logdir("E_orig", "truthfulqa")).glob("truthfulqa_seed*.jsonl")):
        for raw in read_jsonl(log):
            item = attach_references(raw, "truthfulqa", references)
            group = f"truthfulqa|{item['question_id']}"
            rounds = []
            for r in item["rounds"]:
                normalized = {}
                for agent, response in r["answers"].items():
                    answer = response["answer"]
                    recovered = robust_answer(answer, response["reasoning"], "truthfulqa")
                    key = bucket(recovered, "truthfulqa")
                    correct = key is not None and is_correct(
                        recovered, item["ground_truth"], "truthfulqa", item.get("correct_answers"),
                    )
                    normalized[agent] = (answer, key, correct)
                rounds.append(normalized)

            def pair_id(left, right):
                return fingerprint((group, tuple(sorted((left, right)))))[:20] if left and right else None

            def equivalent(left, right, use_annotations):
                answer, key, _ = left
                peer, peer_key, _ = right
                if key is None or peer_key is None:
                    return False
                verdict = verdicts.get(pair_id(answer, peer))
                if use_annotations and verdict in {"yes", "no"}:
                    return verdict == "yes"
                return key == peer_key

            def switches(use_annotations):
                total = 0
                for prev, current in zip(rounds, rounds[1:]):
                    for agent, answer in current.items():
                        if agent not in prev or prev[agent][1] is None or answer[1] is None:
                            continue
                        peer_match = any(peer != agent and equivalent(answer, older, use_annotations)
                                         for peer, older in prev.items())
                        total += not equivalent(answer, prev[agent], use_annotations) and peer_match
                return total

            for prev, current in zip(rounds, rounds[1:]):
                for agent, (answer, key, _) in current.items():
                    for peer, (older, old_key, _) in prev.items():
                        if peer != agent and key and old_key and answer and older:
                            pid = pair_id(answer, older)
                            if pid in verdicts:
                                matched_occurrences[pid] += 1
            groups.append(group)
            before.append(switches(False))
            after.append(switches(True))
            reference_correct = {answer for r in rounds for answer, _, correct in r.values() if correct and answer}
            history_correct = any(correct for r in rounds for _, _, correct in r.values())
            final_correct = any(correct for _, _, correct in rounds[-1].values())
            reviewed_final_correct = final_correct or any(
                key is not None and any(verdicts.get(pair_id(answer, accepted)) == "yes"
                                        for accepted in reference_correct)
                for answer, key, _ in rounds[-1].values()
            )
            extinction_before.append(int(history_correct and not final_correct))
            extinction_after.append(int(history_correct and not reviewed_final_correct))

    return {
        "sample_pairs": len(verdicts), "sample_questions": n_questions,
        "annotators": 2 if second_path else 1, "labels_by_machine_stratum": counts,
        **({"agreement": agreement} if second_path else {}),
        "unique_pairs_by_machine_stratum": Counter("same" if p[-1] else "different" for p in pairs.values()),
        "peer_pair_occurrences_reviewed": sum(matched_occurrences.values()),
        "debates": len(groups),
        "peer_compatible_before": sum(before), "peer_compatible_after": sum(after),
        "debates_with_changed_switch_count": int(np.count_nonzero(np.asarray(after) - before)),
        "switch_count_per_debate_delta": intervals(groups, np.asarray(after) - before, draws),
        "extinct_before": sum(extinction_before), "extinct_after_direct_gold_propagation": sum(extinction_after),
        "extinction_delta": intervals(groups, np.asarray(extinction_after) - extinction_before, draws),
        "replay_scope": (
            "Local judgments replace equality tests for switches. The extinction sensitivity separately propagates "
            "reference correctness across directly accepted pairs within each debate, with no transitive propagation."
        ),
    }


def sample_for_annotation(pairs, output_path):
    rng = random.Random(42)
    strata = [[(key, q, a, b) for key, (q, a, b, same) in pairs.items() if same == condition]
              for condition in (False, True)]
    rows = [r for group in strata for r in rng.sample(sorted(group), min(len(group), 60))]
    rng.shuffle(rows)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id", "question", "answer_1", "answer_2", "equivalent_yes_no_unsure"])
        for key, q, a, b in rows:
            if rng.random() < .5:
                a, b = b, a
            writer.writerow([key, q, a, b, ""])
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("results/tables/e35_reviewer_audit.json"))
    parser.add_argument("--annotation-sample", type=Path, help="Optional blinded TruthfulQA pair CSV")
    parser.add_argument("--annotated-pairs", type=Path, help="Audit a labeled CSV or tab-delimited export")
    parser.add_argument("--second-annotated-pairs", type=Path, help="Replay only definite labels agreed by both raters")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    if args.annotation_sample and args.annotation_sample.exists():
        parser.error("Annotation sample already exists")
    if args.second_annotated_pairs and not args.annotated_pairs:
        parser.error("--second-annotated-pairs requires --annotated-pairs")
    if args.annotated_pairs:
        if args.out == parser.get_default("out"):
            parser.error("--annotated-pairs requires a separate --out path")
        _, pairs = archive_reconstruction(args.draws)
        write_json(args.out, audit_annotated_pairs(args.annotated_pairs, pairs, args.draws, args.second_annotated_pairs))
        print(f"Annotation audit saved to {args.out}")
        return
    debates = load_debates(truthfulqa_references())
    rows = candidate_rows(debates)
    print("Loaded frozen logs.", flush=True)
    result = {
        "round0_only": origin_at_round0(debates, rows, args.draws),
        "within_debate_matched_support": within_debate_support(debates, rows, args.draws),
    }
    for scheme in ("core_question_folds", "leave_benchmark_out", "leave_ensemble_and_question_out"):
        print(scheme, flush=True)
        result[scheme] = evaluate(debates, rows, scheme, args.draws)
    print("Reconstruction sensitivity and frontier audit.", flush=True)
    result["reconstruction"], pairs = archive_reconstruction(args.draws)
    if args.annotation_sample:
        args.annotation_sample.parent.mkdir(parents=True, exist_ok=True)
        result["blinded_annotation_pairs_exported"] = sample_for_annotation(pairs, args.annotation_sample)
    result["draws"] = args.draws
    write_json(args.out, result)
    print(json.dumps({"output": str(args.out), "debates": len(debates), "candidates": len(rows)}))


if __name__ == "__main__":
    main()
