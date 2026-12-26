"""Analyze complete E34 runs using question-level resampling and held-out predictions."""
from collections import Counter, defaultdict
from itertools import combinations
import json

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.e34_collective_reliability import fingerprint, nominated_peer_answer, read_json, write_json


def plurality(answers):
    counts = Counter(h for h in answers if h is not None)
    return max(counts, key=counts.get, default=None)


def candidate_record(rounds, packets):
    pool = defaultdict(list)
    for r, row in enumerate(rounds):
        for agent, response in enumerate(row):
            if response["bucket"] is not None:
                pool[response["bucket"]].append((r, agent))
    result = {}
    for h, occurrences in pool.items():
        presence = {r for r, _ in occurrences}
        final_supporters = [i for r, i in occurrences if r == len(rounds) - 1]
        compatible = sum(
            r > 0 and rounds[r - 1][i]["bucket"] not in (None, h)
            and any(rounds[r - 1][j]["bucket"] == h for j in rounds[r][i]["visible_peers"])
            for r, i in occurrences
        )
        assigned_sources = [set(packets[i]) for i in final_supporters]
        pairs = list(combinations(assigned_sources, 2))
        overlap = np.mean([len(a & b) / len(a | b) if a | b else 0 for a, b in pairs]) if pairs else 0
        result[h] = {
            "correct": any(rounds[r][i]["correct"] for r, i in occurrences),
            "support": len(occurrences),
            "origin": sum(r == 0 for r, _ in occurrences),
            "persistence": len(presence),
            "first": min(presence),
            "compatible": compatible,
            "final_count": len(final_supporters),
            "source_overlap": float(overlap),
            "supporters": final_supporters,
        }
    return result


def describe_trial(log):
    trial, rounds = log["trial"], log["rounds"]
    values = [[response["bucket"] for response in row] for row in rounds]
    candidates = candidate_record(rounds, log["packets"])
    correct = {h for h, item in candidates.items() if item["correct"]}
    final = values[-1]
    samples = [h for row in values for h in row]
    deployed = plurality(samples if trial["sampling"] else final)
    history = bool(correct)
    last_pool = bool(correct.intersection(final))
    metrics = {
        "decision_accuracy": float(deployed in correct),
        "round0_plurality": float(plurality(values[0]) in correct),
        "final_plurality": float(plurality(final) in correct),
        "history_frequency": float(plurality(samples) in correct),
        "persistence": float(max(candidates, key=lambda h: (candidates[h]["persistence"],
                                                           candidates[h]["support"]), default=None) in correct),
        "history_recall": float(history), "final_recall": float(last_pool),
        "extinction": float(history and not last_pool),
        "decision_coverage": float(deployed is not None),
        "final_unanimous": float(None not in final and len(set(final)) == 1),
        "round0_all_wrong_or_missing": float(not any(x["correct"] for x in rounds[0])),
        "final_all_wrong_or_missing": float(not any(x["correct"] for x in rounds[-1])),
        "round0_extraction_complete": float(None not in values[0]),
        "final_extraction_complete": float(None not in final),
    }
    # Use the same pre-revision opportunity definition in visible and masked arms.
    # Later realized support is intentionally not used for the randomized contrasts.
    opportunity, matches = 0, 0
    if not trial["sampling"]:
        for i, old in enumerate(values[0]):
            incoming = log["assigned_incoming"][i]
            nominated = trial.get("display_answer")
            if "mask_target" in trial:
                options = {nominated_peer_answer(rounds[0], i, incoming)}
            else:
                options = {nominated} if nominated else {values[0][j] for j in incoming}
            other = options - {old, None}
            if old is not None and other:
                opportunity += 1
                matches += values[1][i] in other
    metrics["first_revision_eligible_fraction"] = opportunity / len(final)
    metrics["first_revision_match_per_agent"] = matches / len(final)
    assigned = [set(ids) for ids in log["packets"]]
    evidence_pairs = list(combinations(assigned, 2))
    usage = [r for row in rounds for r in row]
    return {
        "trial": trial, "benchmark": log["benchmark"], "candidates": candidates, "metrics": metrics,
        "trajectory": [candidate_record(rounds[:i], log["packets"]) for i in range(1, len(rounds) + 1)]
        if len(rounds) > 3 else [],
        "round_votes": values,
        "decision": deployed, "round0": rounds[0], "last": rounds[-1], "judge": log.get("judge"),
        "first_revision_eligible": opportunity, "first_revision_matches": matches,
        "assigned_source_overlap": float(np.mean([
            len(a & b) / len(a | b) if a | b else 0.0 for a, b in evidence_pairs
        ])),
        "shown_peer_answers": sum(
            rounds[r - 1][peer]["bucket"] is not None
            for r in range(1, len(rounds)) for response in rounds[r] for peer in response["visible_peers"]
        ),
        "assigned_peer_edges": 0 if trial["sampling"] or trial.get("display_origin") else sum(map(len, log["assigned_incoming"])),
        "logical_calls": len(usage),
        "prompt_tokens": sum(r["prompt_tokens"] for r in usage) if all(r["prompt_tokens"] is not None for r in usage) else None,
        "completion_tokens": sum(r["completion_tokens"] for r in usage) if all(r["completion_tokens"] is not None for r in usage) else None,
        "length_stops": sum(r.get("stop_reason") == "length" for r in usage),
    }


def paired_intervals(blocks, contrast, endpoints, draws, rng):
    per_question = defaultdict(list)
    for qkey, cells in blocks.values():
        per_question[qkey].append([
            sum(weight * cells[arm]["metrics"][endpoint] for arm, weight in contrast.items())
            for endpoint in endpoints
        ])
    question_means = np.array([np.mean(rows, axis=0) for rows in per_question.values()])
    point = question_means.mean(axis=0)
    if len(question_means) < 2:
        return {endpoint: {"delta": float(delta), "ci95": None} for endpoint, delta in zip(endpoints, point)}
    choices = rng.integers(0, len(question_means), (draws, len(question_means)))
    limits = np.quantile(question_means[choices].mean(axis=1), [0.025, 0.975], axis=0)
    results = {}
    for i, (endpoint, delta) in enumerate(zip(endpoints, point)):
        changes = question_means[:, i]
        nonzero = changes[~np.isclose(changes, 0, rtol=0, atol=1e-12)]
        positive = int(np.count_nonzero(nonzero > 0))
        n = len(nonzero)
        results[endpoint] = {
            "delta": float(delta), "ci95": limits[:, i].tolist(), "questions": len(question_means),
            "positive_questions": positive, "negative_questions": n - positive,
            "exact_sign_p_two_sided": float(binomtest(positive, n).pvalue) if n else 1.0,
        }
    return results


def contrasts(study):
    if study == "compute-control":
        return {
            "debate-private": {"debate": 1, "private": -1},
            "debate-independent": {"debate": 1, "independent": -1},
            "private-independent": {"private": 1, "independent": -1},
        }
    if study == "matched-peer":
        return {
            "visible-minus-target-masked": {"visible": 1, "target-masked": -1},
            "visible-minus-all-masked": {"visible": 1, "all-masked": -1},
        }
    if study == "factorial":
        output = {}
        for spread in ("disjoint", "mixed", "shared"):
            output[f"expose:{spread}"] = {f"{spread}:visible": 1, f"{spread}:masked": -1}
        for spread in ("mixed", "shared"):
            output[f"{spread}-disjoint:masked"] = {f"{spread}:masked": 1, "disjoint:masked": -1}
            output[f"{spread}-disjoint:visible"] = {f"{spread}:visible": 1, "disjoint:visible": -1}
            output[f"interaction:{spread}"] = {
                f"{spread}:visible": 1, f"{spread}:masked": -1,
                "disjoint:visible": -1, "disjoint:masked": 1,
            }
        return output
    if study == "display":
        return {"independent-copied-at-fixed-display": {"display:independent": 1, "display:copied": -1}}
    if study == "topology":
        return {f"{topology}-chain": {topology: 1, "chain": -1}
                for topology in ("star", "sparse", "random_tree", "complete")}
    return {"debate-independent": {"debate": 1, "independent": -1}}


def error_matrix(rows, key, models, complete_only=True):
    records = []
    for row in rows:
        by_model = {assignment[0]: response for assignment, response in zip(row["trial"]["assignments"], row[key])}
        if complete_only and any(by_model[m]["bucket"] is None for m in models):
            continue
        records.append([not by_model[m]["correct"] for m in models])
    return np.asarray(records, dtype=float).reshape((-1, len(models)))


def error_summary(rows, key, models):
    errors = error_matrix(rows, key, models)
    if not len(errors):
        return {"complete": 0, "total": len(rows)}
    pairs = [float(np.corrcoef(a, b)[0, 1])
             for a, b in combinations(errors.T, 2) if a.std() and b.std()]
    return {
        "complete": len(errors), "total": len(rows),
        "all_wrong": float(errors.all(axis=1).mean()),
        "independence_reference": float(errors.mean(axis=0).prod()),
        "mean_pairwise_phi": float(np.mean(pairs)) if pairs else None,
    }


def fit_error_features(training, models):
    competence_errors = error_matrix(training, "round0", models, complete_only=False)
    weights = (len(competence_errors) - competence_errors.sum(axis=0) + 1) / (len(competence_errors) + 2)
    errors = error_matrix(training, "last", models)
    matrix = np.eye(len(models))
    if len(errors) >= 8:
        valid = np.flatnonzero(errors.std(axis=0) > 0)
        if len(valid) > 1:
            drawn = np.corrcoef(errors[:, valid].T)
            matrix[np.ix_(valid, valid)] = 0.8 * drawn + 0.2 * np.eye(len(valid))
    return weights, matrix


def effective_support(weights, matrix, supporters):
    if not supporters:
        return 0.0
    w = weights[supporters]
    return float(w.sum() ** 2 / (w @ matrix[np.ix_(supporters, supporters)] @ w))


def crossfit_design(training, rows, models):
    feature_sets = {name: [] for name in ("support", "provenance", "dependence")}
    labels, mapping, rules = [], [], []
    corpus_weights, corpus_matrix = fit_error_features(training, models)
    by_bench = defaultdict(list)
    by_cell = defaultdict(list)
    for row in training:
        by_bench[row["benchmark"]].append(row)
        by_cell[row["benchmark"], row["trial"]["arm"]].append(row)
    bench_params = {b: fit_error_features(group, models) for b, group in by_bench.items() if len(group) >= 8}
    cell_params = {
        key: fit_error_features(group, models) for key, group in by_cell.items()
        if len(error_matrix(group, "last", models)) >= 8
    }
    for row in rows:
        model_idx = [models.index(pair[0]) for pair in row["trial"]["assignments"]]
        weights, fallback = bench_params.get(row["benchmark"], (corpus_weights, corpus_matrix))
        _, matrix = cell_params.get((row["benchmark"], row["trial"]["arm"]), (weights, fallback))
        round0_weights = defaultdict(float)
        final_support = defaultdict(list)
        for i, (start, end) in enumerate(zip(row["round0"], row["last"])):
            if start["bucket"] is not None:
                round0_weights[start["bucket"]] += weights[model_idx[i]]
            if end["bucket"] is not None:
                final_support[end["bucket"]].append(model_idx[i])
        adjusted = {h: effective_support(weights, matrix, slots) for h, slots in final_support.items()}
        correct = {h for h, c in row["candidates"].items() if c["correct"]}
        rules.append({
            "competence_round0": max(round0_weights, key=round0_weights.get, default=None) in correct,
            "correlation_adjusted_final": max(adjusted, key=adjusted.get, default=None) in correct,
        })
        for h, candidate in row["candidates"].items():
            supporting_models = [model_idx[i] for i in candidate["supporters"]]
            basic = [candidate["support"], candidate["final_count"]]
            provenance = basic + [candidate[name] for name in ("origin", "persistence", "first", "compatible")]
            dependence = provenance + [candidate["source_overlap"],
                                       effective_support(weights, matrix, supporting_models)]
            for name, features in zip(feature_sets, (basic, provenance, dependence)):
                feature_sets[name].append(features)
            mapping.append((row["trial"]["id"], h, row["decision"] == h))
            labels.append(candidate["correct"])
    return feature_sets, labels, mapping, rules


def probability_metrics(labels, values, ids):
    y, p = np.array(labels), np.array(values)
    bin_ids = np.minimum((p * 10).astype(int), 9)
    ece = sum(np.count_nonzero(mask) * abs(float(y[mask].mean() - p[mask].mean()))
              for b in range(10) if (mask := bin_ids == b).any()) / len(y)
    by_trial = defaultdict(list)
    decision = []
    for i, (trial, hypothesis, fixed_selection) in enumerate(ids):
        by_trial[trial].append(i)
        if fixed_selection:
            decision.append(i)
    selected = [max(indices, key=lambda i: p[i]) for indices in by_trial.values()]
    decision.sort(key=lambda i: (-p[i], ids[i][0]))
    risk = []
    for target in (0.25, 0.5, 0.75, 1.0):
        if decision:
            kept = decision[:max(1, int(np.ceil(target * len(decision))))]
            risk.append({
                "target_coverage_of_emitted_answers": target,
                "coverage_of_all_debates": len(kept) / len(by_trial),
                "risk": float(1 - y[kept].mean()),
            })
    both = len(set(y)) == 2
    return {
        "candidates": len(y), "brier": float(brier_score_loss(y, p)),
        "nll": float(log_loss(y, p, labels=[False, True])), "ece_10_equal_width": float(ece),
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "auprc": float(average_precision_score(y, p)) if both else None,
        "selector_correct_count": int(y[selected].sum()), "risk_coverage_fixed_decisions": risk,
    }


def crossfit(rows, models):
    groups = np.asarray([row["trial"]["question"] for row in rows])
    folds = min(5, len(set(groups)))
    if folds < 3:
        return {"status": "At least three distinct questions are needed for nested cross-fitting"}
    labels, mapping, rule_scores = [], [], []
    probabilities = defaultdict(list)
    for train, test in GroupKFold(folds).split(groups, groups=groups):
        training = [rows[i] for i in train]
        # Construct nuisance features for the learner's training candidates
        # without using their own question's correctness labels.
        inner_groups = groups[train]
        inner_folds = min(4, len(set(inner_groups)))
        train_x = defaultdict(list)
        train_y = []
        for fit, holdout in GroupKFold(inner_folds).split(inner_groups, groups=inner_groups):
            inner_x, inner_y, _, _ = crossfit_design(
                [training[i] for i in fit], [training[i] for i in holdout], models,
            )
            for name, features in inner_x.items():
                train_x[name].extend(features)
            train_y.extend(inner_y)
        x, y, ids, rules = crossfit_design(training, [rows[i] for i in test], models)
        if not y:
            rule_scores.extend(rules)
            continue
        if len(set(train_y)) < 2:
            return {"status": "A training fold lacks one correctness class"}
        for name in x:
            learner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            probabilities[name].extend(learner.fit(train_x[name], train_y).predict_proba(x[name])[:, 1])
        labels.extend(y)
        mapping.extend(ids)
        rule_scores.extend(rules)
    if not labels:
        return {"status": "No scored candidates"}
    metrics = {name: probability_metrics(labels, p, mapping) for name, p in probabilities.items()}
    for value in metrics.values():
        value["selector_accuracy_all_debates"] = value.pop("selector_correct_count") / len(rows)
        for point in value["risk_coverage_fixed_decisions"]:
            point["coverage_of_all_debates"] *= len({trial for trial, _, _ in mapping}) / len(rows)
    return {
        "folds": folds, "question_groups": len(set(groups)), "models": metrics,
        "accuracy": {key: float(np.mean([record[key] for record in rule_scores])) for key in rule_scores[0]},
    }


def matched_support_counts(rows):
    cells = defaultdict(lambda: [0, 0])
    for row in rows:
        for candidate in row["candidates"].values():
            key = (row["trial"]["arm"], candidate["support"], candidate["origin"])
            cells[key][0] += 1
            cells[key][1] += candidate["correct"]
    return [{"arm": arm, "support": support, "origin": origin, "count": count, "correct": correct}
            for (arm, support, origin), (count, correct) in sorted(cells.items())]


def arm_summary(rows):
    metrics = rows[0]["metrics"]
    prompts = [r["prompt_tokens"] for r in rows]
    completions = [r["completion_tokens"] for r in rows]
    correct_targets = sum(row["first_revision_matches"] for row in rows)
    opportunities = sum(row["first_revision_eligible"] for row in rows)
    return {
        "trials": len(rows), **{key: float(np.mean([r["metrics"][key] for r in rows])) for key in metrics},
        "first_revision_eligible": opportunities, "first_revision_matches": correct_targets,
        "conditional_peer_match_rate": correct_targets / opportunities if opportunities else None,
        "mean_assigned_source_overlap": float(np.mean([r["assigned_source_overlap"] for r in rows])),
        "mean_assigned_peer_edges_per_graph": float(np.mean([r["assigned_peer_edges"] for r in rows])),
        "mean_shown_peer_answers_per_trial": float(np.mean([r["shown_peer_answers"] for r in rows])),
        "mean_logical_calls": float(np.mean([r["logical_calls"] for r in rows])),
        "mean_prompt_tokens": float(np.mean(prompts)) if all(x is not None for x in prompts) else None,
        "mean_completion_tokens": float(np.mean(completions)) if all(x is not None for x in completions) else None,
        "total_prompt_tokens": sum(prompts) if all(x is not None for x in prompts) else None,
        "total_completion_tokens": sum(completions) if all(x is not None for x in completions) else None,
        "length_stops": sum(r["length_stops"] for r in rows),
    }



def horizon_summary(rows, draws):
    from experiments.e33_provenance_audit import bootstrap_coefficients

    summary = []
    for r in range(len(rows[0]["trajectory"])):
        features, correctness, groups = [], [], []
        counts = Counter()
        for row in rows:
            prefix = row["trajectory"][r]
            votes = row["round_votes"]
            acceptable = {h for h, candidate in prefix.items() if candidate["correct"]}
            any_correct = [bool(acceptable.intersection(vote)) for vote in votes[:r + 1]]
            caps = [i for i, vote in enumerate(votes[:r + 1]) if None not in vote and len(set(vote)) == 1]
            counts["fixed_plurality_correct"] += plurality(votes[r]) in acceptable
            counts["stop_at_unanimity_plurality_correct"] += plurality(votes[caps[0] if caps else r]) in acceptable
            counts["correct_candidate_present"] += any_correct[-1]
            counts["lost_at_this_round"] += r > 0 and any_correct[-2] and not any_correct[-1]
            counts["reappeared_at_this_round"] += r > 1 and not any_correct[-2] and any_correct[-1] and any(any_correct[:-2])
            counts["extinct_at_this_round"] += bool(acceptable) and not any_correct[-1]
            for candidate in prefix.values():
                if candidate["origin"]:
                    features.append([candidate["origin"], candidate["support"]])
                    correctness.append(candidate["correct"])
                    groups.append(row["trial"]["question"])
        # At round zero these columns are identical by definition.
        fit = None
        if r and len(set(correctness)) > 1:
            design = np.asarray(features)
            if np.linalg.matrix_rank(np.column_stack((np.ones(len(design)), design))) == 3:
                fit = bootstrap_coefficients(design, np.asarray(correctness), groups, draws)
        summary.append({"round": r, "debates": len(rows), **counts,
                        "initial_support_at_fixed_cumulative_support": fit})
    return summary


def analyze(plan_path, output, draws):
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    plan = read_json(plan_path)
    metadata = read_json(output / "run.json")
    if metadata["plan_sha256"] != fingerprint(plan):
        raise ValueError("The run and analysis plans differ")
    paths = [(output / "trials" / f"{trial['id']}.json", trial) for trial in plan["trials"]]
    missing = sum(not path.exists() for path, _ in paths)
    if missing:
        raise ValueError(f"{missing} trials remain. Resume the runner before analyzing this plan.")
    rows = []
    quality = defaultdict(Counter)
    for path, expected in paths:
        log = read_json(path)
        if log["trial"] != expected or len(log["rounds"]) != plan["settings"]["rounds"]:
            raise ValueError(f"Trial does not match the frozen plan: {path}")
        rows.append(describe_trial(log))
        for round_index, responses in enumerate(log["rounds"]):
            for assignment, response in zip(expected["assignments"], responses, strict=True):
                missing = response["bucket"] is None
                capped = response.get("stop_reason") == "length"
                for scope in (("overall",), ("by_round", str(round_index)), ("by_model", assignment[0])):
                    counts = quality[scope]
                    counts["calls"] += 1
                    counts["missing"] += missing
                    counts["length_stops"] += capped
                    counts["missing_at_length_stop"] += missing and capped
    by_arm = defaultdict(list)
    by_cell = defaultdict(list)
    blocks = {}
    for row in rows:
        trial = row["trial"]
        by_arm[trial["arm"]].append(row)
        by_cell[trial["arm"], row["benchmark"]].append(row)
        _, cells = blocks.setdefault(trial["block"], (trial["question"], {}))
        cells[trial["arm"]] = row
    endpoints = (
        "decision_accuracy", "extinction", "history_recall", "final_recall",
        "first_revision_match_per_agent", "final_all_wrong_or_missing", "final_extraction_complete",
        "round0_all_wrong_or_missing",
    )
    rng = np.random.default_rng(707)
    def contrast_results(subset):
        return {name: paired_intervals(subset, weights, endpoints, draws, rng)
                for name, weights in contrasts(plan["study"]).items()}

    benchmark_blocks = defaultdict(dict)
    for key, block in blocks.items():
        benchmark = next(iter(block[1].values()))["benchmark"]
        benchmark_blocks[benchmark][key] = block

    initial_agreement = {}
    if plan["study"] == "display":
        checks = []
        for _, arms in blocks.values():
            copied = arms["display:copied"]["round0"]
            independent = arms["display:independent"]["round0"]
            checks.extend(a["bucket"] == b["bucket"] for a, b in zip(copied, independent))
        initial_agreement["fixed_support"] = float(np.mean(checks))
    if plan["study"] == "matched-peer":
        for arm in ("target-masked", "all-masked"):
            checks = [a["bucket"] == b["bucket"] for _, arms in blocks.values()
                      for a, b in zip(arms["visible"]["round0"], arms[arm]["round0"], strict=True)]
            initial_agreement[arm] = float(np.mean(checks))
    if plan["study"] == "factorial":
        for overlap in ("disjoint", "mixed", "shared"):
            checks = []
            for _, arms in blocks.values():
                masked = arms[f"{overlap}:masked"]["round0"]
                visible = arms[f"{overlap}:visible"]["round0"]
                checks.extend(a["bucket"] == b["bucket"] for a, b in zip(masked, visible))
            initial_agreement[overlap] = float(np.mean(checks))

    debating_rows = [r for r in rows if not r["trial"]["sampling"]]
    judges = [row["judge"] for row in debating_rows if row["judge"] is not None]
    judge_summary = None
    if judges:
        judged = [result for result in judges if result["calls"]]
        judge_summary = {
            "model": plan["judge_model"], "debates": len(judges),
            "accuracy": float(np.mean([r["correct"] for r in judges])),
            "extra_calls": len(judged),
            "extra_prompt_tokens": sum(r["prompt_tokens"] for r in judged) if all(r["prompt_tokens"] is not None for r in judged) else None,
            "extra_completion_tokens": sum(r["completion_tokens"] for r in judged) if all(r["completion_tokens"] is not None for r in judged) else None,
        }
    report = {
        "study": plan["study"], "corpus": plan["corpus"], "mock": metadata["mock"],
        "completed_trials": len(rows), "bootstrap_draws": draws,
        "generation_quality": {
            "overall": dict(quality[("overall",)]),
            **{scope: {key[1]: dict(value) for key, value in quality.items() if key[0] == scope}
               for scope in ("by_round", "by_model")},
        },
        "notes": [
            "Contrast intervals are pointwise, question-clustered, and paired within question–seed block.",
            "Exact sign tests exclude zero changes and test direction among remaining questions. P-values are unadjusted.",
            "Complete-case error summaries are descriptive; the wrong-or-missing contrasts retain all assigned groups.",
            "Complete topology uses a separate communication budget. Logical call counts match; prompt tokens need inspection.",
            "Matched-support strata are descriptive post-assignment summaries, not causal contrasts.",
            "Cross-fitted scores use training-only competence and shrunken complete-case error correlations.",
        ],
        "arms": {arm: arm_summary(items) for arm, items in by_arm.items()},
        "arms_by_benchmark": [
            {"arm": arm, "benchmark": bench, **arm_summary(items)} for (arm, bench), items in by_cell.items()
        ],
        "paired_contrasts": contrast_results(blocks),
        "paired_contrasts_by_benchmark": {key: contrast_results(items) for key, items in benchmark_blocks.items()},
        "round0_bucket_agreement_between_exposure_arms": initial_agreement,
        "coerrors_by_arm_and_benchmark": [
            {"arm": arm, "benchmark": bench, "round0": error_summary(items, "round0", plan["models"]),
             "final": error_summary(items, "last", plan["models"])}
            for (arm, bench), items in by_cell.items()
        ],
        "matched_support_counts": matched_support_counts(debating_rows),
        "crossfit_debate": crossfit(debating_rows, plan["models"]),
        "external_judge": judge_summary,
        **({"horizons": horizon_summary(by_arm["debate"], draws)}
           if "debate" in by_arm and plan["settings"]["rounds"] > 3 else {}),
    }
    write_json(output / "summary.json", report)
    print(json.dumps({"summary": str(output / "summary.json"), "trials": len(rows), "mock": metadata["mock"]}, indent=2))
