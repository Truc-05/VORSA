"""Reproduce the IEEE manuscript's frozen-log audit without model calls."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.e26_independence import BENCHES, CONFIGS, CORE, logdir, matched_stratum
from experiments.e3_router import prep_log
from src.utils.io_utils import read_jsonl
from src.utils.scoring import _normalize_text


def truthfulqa_references():
    return {row["question_id"]: row for row in read_jsonl("data/processed/truthfulqa.jsonl")}


def attach_references(log, benchmark, references):
    if benchmark != "truthfulqa" or log.get("correct_answers"):
        return log
    record = references[log["question_id"]]
    if log["ground_truth"] != record["ground_truth"] or log["question"] != record["question"]:
        raise ValueError(f"Reference mismatch for {log['question_id']}")
    return {**log, "correct_answers": record["correct_answers"]}


def load_debates(references, benchmarks=BENCHES, prepare=prep_log):
    debates = []
    for config in CONFIGS:
        for bench in benchmarks:
            for path in sorted(Path(logdir(config, bench)).glob(f"{bench}_seed*.jsonl")):
                for log in read_jsonl(path):
                    prepared = prepare(attach_references(log, bench, references), bench)
                    agents, buckets, labels = (prepared[key] for key in ("agents", "B", "C"))
                    debates.append({
                        "config": config, "bench": bench, "qid": log["question_id"],
                        "group": f"{bench}|{log['question_id']}",
                        "seed_file": path.name,
                        "cell": f"{config}|{bench}", "agents": agents,
                        "buckets": buckets, "labels": labels,
                    })
    return debates


def paired_draws(debates, delta, draws=4000):
    by_question = defaultdict(list)
    for debate, change in zip(debates, delta):
        by_question[debate["group"]].append(change)
    scores = np.array([np.mean(values) for values in by_question.values()])
    rng = np.random.default_rng(42)
    sample = rng.integers(0, len(scores), (draws, len(scores)))
    return scores[sample].mean(axis=1)


def paired_interval(debates, delta, draws=4000):
    return np.quantile(paired_draws(debates, delta, draws), [0.025, 0.975]).tolist()


def majority(votes):
    counts = Counter(vote for vote in votes if vote is not None)
    return max(counts, key=counts.get, default=None)


def uniform_tie_accuracy(votes, correct):
    counts = Counter(vote for vote in votes if vote is not None)
    highest = max(counts.values(), default=0)
    tied = [hypothesis for hypothesis, count in counts.items() if count == highest]
    return sum(h in correct for h in tied) / len(tied) if tied else 0.0


def candidate_rows(debates):
    rows = []
    for index, debate in enumerate(debates):
        buckets, labels = debate["buckets"], debate["labels"]
        correct = {row[a] for row, ok in zip(buckets, labels) for a in row if ok[a]}
        for hypothesis in sorted(set().union(*(row.values() for row in buckets)) - {None}, key=str):
            counts = [list(row.values()).count(hypothesis) for row in buckets]
            origins = [a for a in debate["agents"] if buckets[0][a] == hypothesis]
            adoption = sum(
                current[a] == hypothesis and previous[a] is not None and previous[a] != hypothesis
                and any(previous[peer] == hypothesis for peer in previous if peer != a)
                for previous, current in zip(buckets, buckets[1:]) for a in current
            )
            rows.append({
                "di": index, "hypothesis": hypothesis, "correct": int(hypothesis in correct),
                "n_support": sum(counts), "n_independent": len(origins),
                "persistence": sum(count > 0 for count in counts),
                "first": next(i for i, count in enumerate(counts) if count),
                "adoption": adoption, "origins": origins,
            })
    return rows


def round0_dependence(debates):
    cells = defaultdict(list)
    for d in debates:
        if all(d["buckets"][0][a] is not None for a in d["agents"]):
            cells[d["cell"]].append([not d["labels"][0][a] for a in sorted(d["agents"])])
    by_bench = defaultdict(list)
    for key, errors in cells.items():
        matrix = np.array(errors, dtype=float)
        correlations = [
            np.corrcoef(x, y)[0, 1] for x, y in combinations(matrix.T, 2)
            if x.std() > 0 and y.std() > 0
        ]
        by_bench[key.split("|")[1]].append([
            len(matrix), matrix.all(axis=1).mean(), matrix.mean(axis=0).prod(),
            float(np.mean(correlations)) if correlations else np.nan,
        ])
    result = {}
    for bench, cells in by_bench.items():
        n, observed, predicted, pairwise = np.array(cells).T
        valid = np.isfinite(pairwise)
        result[bench] = {
            "complete": int(n.sum()), "all_wrong": float(np.average(observed, weights=n)),
            "null": float(np.average(predicted, weights=n)),
            "pairwise_phi": float(np.average(pairwise[valid], weights=n[valid])) if valid.any() else None,
        }
    return result


def audit_free_text(references):
    tally = Counter()
    for path in sorted(Path("data/debate_logs").glob("truthfulqa_seed*.jsonl")):
        for log in read_jsonl(path):
            tally["debates"] += 1
            tally["restored_references"] += not bool(log.get("correct_answers"))
            log = attach_references(log, "truthfulqa", references)
            prepared = prep_log(log, "truthfulqa")
            refs = set(map(_normalize_text, [log["ground_truth"], *(log.get("correct_answers") or [])]))
            for buckets, labels in zip(prepared["B"], prepared["C"]):
                for agent, bucket in buckets.items():
                    tally["responses"] += 1
                    if bucket is not None:
                        tally["extracted"] += 1
                        if labels[agent]:
                            tally["exact" if bucket in refs else "containment_only"] += 1
    return {k: tally[k] for k in ("debates", "restored_references", "responses", "extracted", "exact", "containment_only")}


def observational_fit(debates, rows, draws):
    groups = np.array([debates[r["di"]]["group"] for r in rows])
    labels = np.array([r["correct"] for r in rows])
    support = np.array([r["n_support"] for r in rows])
    origin = np.array([r["n_independent"] for r in rows])
    basic = np.column_stack((origin, support))
    adjusted = [
        basic, np.array([[r["adoption"], r["persistence"]] for r in rows]),
    ]
    cells = sorted({d["cell"] for d in debates})
    adjusted.append(np.array([[debates[r["di"]]["cell"] == cell for cell in cells[1:]] for r in rows]))
    # Relative origin composition within each configuration. Omit its last slot
    # because the complete set of slot counts sums to total pre-interaction origins.
    slot_columns = [(cfg, a) for cfg in CONFIGS for a in next(d["agents"] for d in debates if d["config"] == cfg)[:-1]]
    identities = np.array([
        [(debates[r["di"]]["config"] == cfg and a in r["origins"]) for cfg, a in slot_columns]
        for r in rows
    ], dtype=int)
    # Use within-configuration slot contrasts with sum zero, so the main
    # origin term corresponds to the unweighted average across slots.
    for col, (cfg, _) in enumerate(slot_columns):
        identities[:, col] -= np.array([
            debates[r["di"]]["config"] == cfg and debates[r["di"]]["agents"][-1] in r["origins"]
            for r in rows
        ], dtype=int)
    designs = {
        "matched": basic,
        "decomposition": np.column_stack((origin, adjusted[1])),
        "without_persistence": np.column_stack((adjusted[1][:, 0], origin)),
        "cell_trajectory_adjusted": np.column_stack(adjusted),
        "slot_adjusted": np.column_stack((*adjusted, identities)),
    }
    result = {
        name: bootstrap_coefficients(features, labels, groups, draws, name == "decomposition")
        for name, features in designs.items()
    }
    structured = np.array([debates[r["di"]]["bench"] != "truthfulqa" for r in rows])
    result["without_truthfulqa"] = bootstrap_coefficients(
        basic[structured], labels[structured], groups[structured], draws
    )
    result["descriptive_auc"] = [roc_auc_score(labels, support),
                                 roc_auc_score(labels, LogisticRegression(C=1e6).fit(basic, labels).decision_function(basic))]
    result["strata"] = matched_stratum(rows)
    return result


def bootstrap_coefficients(features, labels, groups, draws, contrast=False):
    # Identical design and outcome rows contribute the same to the likelihood.
    # Summing their resampling weights substantially reduces each refit's cost.
    unique, row_ids = np.unique(np.column_stack((features, labels)), axis=0, return_inverse=True)
    _, group_ids = np.unique(groups, return_inverse=True)
    n_groups = int(group_ids.max()) + 1

    def estimate(cluster_weights):
        row_weights = np.bincount(row_ids, weights=cluster_weights[group_ids], minlength=len(unique))
        model = LogisticRegression(C=1e6, max_iter=2000, tol=1e-8)
        beta = model.fit(unique[:, :-1], unique[:, -1], sample_weight=row_weights).coef_[0]
        return [beta[0], beta[1], beta[2], beta[0] - beta[1]] if contrast else [beta[0]]

    point = estimate(np.ones(n_groups))
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=draws)
    boot = [estimate(replicate) for replicate in weights]
    return {"estimate": point, "ci": np.quantile(boot, [0.025, 0.975], axis=0).T.tolist()}


def core_evaluation(debates, rows):
    core = [i for i, d in enumerate(debates) if d["config"] == "E_orig" and d["bench"] in CORE]
    core_set = set(core)
    rows = [r for r in rows if r["di"] in core_set]
    features = np.array([[r[k] for k in ("n_support", "n_independent", "persistence", "first")] for r in rows])
    y = np.array([r["correct"] for r in rows])
    groups = np.array([debates[r["di"]]["group"] for r in rows])
    folds = list(GroupKFold(5).split(features, y, groups))
    competence_by_debate = {}
    for train, test in folds:
        competence = defaultdict(list)
        for index in sorted({rows[i]["di"] for i in train}):
            d = debates[index]
            for agent, ok in d["labels"][0].items():
                competence[d["bench"], agent].append(ok and d["buckets"][0][agent] is not None)
        weights = {key: float(np.mean(values)) for key, values in competence.items()}
        for index in {rows[i]["di"] for i in test}:
            competence_by_debate[index] = weights
    predictions = {}
    for name, X in {"support": features[:, :1], "provenance": features}.items():
        oof = np.empty(len(rows))
        for train, test in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            oof[test] = model.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        predictions[name] = oof
    by_debate = defaultdict(list)
    for i, r in enumerate(rows):
        by_debate[r["di"]].append(i)
    policy = defaultdict(list)
    for index in core:
        buckets = debates[index]["buckets"]
        candidates = by_debate[index]
        correct = {rows[i]["hypothesis"] for i in candidates if y[i]}
        policy["history_recall"].append(bool(correct))
        policy["final_recall"].append(bool(correct.intersection(buckets[-1].values())))
        policy["round0_majority"].append(majority(buckets[0].values()) in correct)
        policy["final_majority"].append(majority(buckets[-1].values()) in correct)
        policy["round0_uniform_ties"].append(uniform_tie_accuracy(buckets[0].values(), correct))
        policy["final_uniform_ties"].append(uniform_tie_accuracy(buckets[-1].values(), correct))
        weights = competence_by_debate.get(index, {})
        weighted = defaultdict(float)
        for agent, h in buckets[0].items():
            if h is not None:
                weighted[h] += weights.get((debates[index]["bench"], agent), 0.0)
        policy["round0_competence"].append(max(weighted, key=weighted.get, default=None) in correct)
        for name in ("history_frequency", "persistence", "support", "provenance"):
            def key(i):
                r = rows[i]
                scores = {"history_frequency": r["n_support"], "persistence": r["persistence"],
                          "support": predictions["support"][i], "provenance": predictions["provenance"][i]}
                return scores[name], r["n_support"], str(r["hypothesis"])
            selected = max(candidates, key=key, default=None)
            policy[name].append(selected is not None and bool(y[selected]))
    def comparison(name, baseline, indices):
        delta = np.array(policy[name], dtype=float) - np.array(policy[baseline], dtype=float)
        sample = [debates[core[i]] for i in indices]
        return [float(delta[indices].mean()), *paired_interval(sample, delta[indices])]
    result = {}
    for label in [*CORE, "pooled"]:
        indices = [i for i, di in enumerate(core) if label == "pooled" or debates[di]["bench"] == label]
        result[label] = {k: float(np.mean(np.asarray(v)[indices])) for k, v in policy.items()}
        result[label]["extinction"] = comparison("history_recall", "final_recall", indices)
        result[label]["selector_vs_final"] = comparison("provenance", "final_majority", indices)
        result[label]["selector_vs_round0"] = comparison("provenance", "round0_majority", indices)
        result[label]["selector_vs_round0_uniform"] = comparison("provenance", "round0_uniform_ties", indices)
        result[label]["selector_vs_round0_competence"] = comparison("provenance", "round0_competence", indices)
        result[label]["selector_vs_frequency"] = comparison("provenance", "history_frequency", indices)
    result["calibration"] = {
        name: {"auc": roc_auc_score(y, oof), "brier": brier_score_loss(y, oof), "nll": log_loss(y, oof)}
        for name, oof in predictions.items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/tables/e33_provenance_audit.json"))
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    references = truthfulqa_references()
    debates = load_debates(references)
    rows = candidate_rows(debates)
    data_counts = defaultdict(lambda: {"debates": 0, "questions": set(), "seed_files": set()})
    for debate in debates:
        cell = data_counts[debate["cell"]]
        cell["debates"] += 1
        cell["questions"].add(debate["qid"])
        cell["seed_files"].add(debate["seed_file"])
    result = {
        "data_counts": {
            key: {"debates": c["debates"], "questions": len(c["questions"]), "seeds": len(c["seed_files"])}
            for key, c in data_counts.items()
        },
        "debates": len(debates),
        "core_calls_per_debate": float(np.mean([
            len(d["agents"]) * len(d["buckets"]) for d in debates
            if d["config"] == "E_orig" and d["bench"] in CORE
        ])), "candidates": len(rows),
        "questions": len({d["group"] for d in debates}),
        "core": core_evaluation(debates, rows), "errors": round0_dependence(debates),
        "truthfulqa_audit": audit_free_text(references),
        "models": observational_fit(debates, rows, args.draws),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
