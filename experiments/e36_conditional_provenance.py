"""Post-debate provenance scoring conditional on cumulative support.

Run from the repository root: python -m experiments.e36_conditional_provenance
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.e26_independence import CORE
from experiments.e33_provenance_audit import candidate_rows, load_debates, majority, truthfulqa_references
from experiments.e34_collective_reliability import fingerprint, read_json, write_json
from experiments.e35_reviewer_audit import free_mad_expected_accuracy, intervals

SCHEMES = ('core_question_folds', 'leave_benchmark_out', 'leave_ensemble_and_question_out')
FEATURE_NAMES = {
    'support': [0], 'support_origin': [0, 1], 'support_persistence': [0, 2],
    'support_first': [0, 3], 'provenance': [0, 1, 2, 3],
}


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def transition_features(previous, competence, time, horizon, evidence=None):
    """Features for each agent, with a dedicated state for missing answers."""
    n = len(competence)
    support = previous == 1
    missing = previous < 0
    features = np.stack([
        np.full_like(previous, time == 0),
        support, missing,
        (support.sum(axis=1, keepdims=True) - support) / max(1, n - 1),
        (missing.sum(axis=1, keepdims=True) - missing) / max(1, n - 1),
        np.broadcast_to(competence, previous.shape),
        np.full_like(previous, time), np.full_like(previous, n),
        np.full_like(previous, horizon),
    ], axis=-1)
    if evidence is not None:
        context = np.broadcast_to(evidence, (*previous.shape, len(evidence)))
        features = np.concatenate((features, context), axis=-1)
    return features


def next_states(observed):
    indices = np.flatnonzero(observed)
    states = np.full((2**len(indices), len(observed)), -1, dtype=np.int8)
    states[:, indices] = (np.arange(len(states))[:, None] >> np.arange(len(indices))) & 1
    return states


def forward_distribution(mask, competence, model, evidence=None):
    """Return the probability of every support total under the fitted chain."""
    horizon, n = mask.shape
    state_list = [next_states(row) for row in mask]
    previous = np.full((1, n), -1, dtype=np.int8)
    totals = np.zeros((1, int(mask.sum()) + 1))
    totals[0, 0] = 1
    transitions = []
    for time, states in enumerate(state_list):
        design = transition_features(previous, competence, time, horizon, evidence)
        probability = model.predict_proba(design.reshape(-1, design.shape[-1]))[:, 1]
        probability = np.clip(probability.reshape(len(previous), n)[:, mask[time]], 1e-8, 1-1e-8)
        bits = states[:, mask[time]].astype(float)
        log_transition = np.log(probability) @ bits.T + np.log1p(-probability) @ (1-bits).T
        propagated = np.exp(log_transition).T @ totals
        totals = np.zeros_like(propagated)
        for added in np.unique(bits.sum(axis=1).astype(int)):
            selected = bits.sum(axis=1) == added
            totals[selected, added:] = propagated[selected, : totals.shape[1]-added]
        transitions.append(log_transition)
        previous = states
    return totals.sum(axis=0), transitions


def count_path_log_mass(state_counts, log_transitions, round_counts):
    """Marginalize agent assignments while preserving each round's vote count."""
    log_mass = np.zeros(1)
    for counts, transition, target in zip(state_counts, log_transitions, round_counts, strict=True):
        allowed = counts == target
        next_mass = np.full(len(counts), -np.inf)
        next_mass[allowed] = logsumexp(log_mass[:, None] + transition[:, allowed], axis=0)
        log_mass = next_mass
    return logsumexp(log_mass)


def context_weights(debates, train_debates):
    successes = defaultdict(int)
    attempts = defaultdict(int)
    for index in train_debates:
        debate = debates[index]
        for agent in debate['agents']:
            if debate['buckets'][0][agent] is not None:
                key = (debate['config'], agent)
                successes[key] += int(debate['labels'][0][agent])
                attempts[key] += 1
    mean = sum(successes.values()) / sum(attempts.values())
    return {key: (successes[key] + 20*mean)/(n+20) for key, n in attempts.items()}, mean


def trajectory(debate, hypothesis):
    return np.array([[-1 if answers.get(agent) is None else int(answers[agent] == hypothesis)
                      for agent in debate['agents']] for answers in debate['buckets']], dtype=np.int8)


class SmoothedTransition:
    """Intercept-only Bernoulli fit for a class with no transition variation."""

    def __init__(self, observations):
        self.probability = (observations.sum() + 1) / (len(observations) + 2)

    def predict_proba(self, design):
        return np.tile([1 - self.probability, self.probability], (len(design), 1))


def fit_chain(paths, weights, labels, train, evidence=None):
    x, z, y = [], [], []
    for i in train:
        path = paths[i]
        previous = np.full((1, path.shape[1]), -1, dtype=np.int8)
        for t, state in enumerate(path):
            observed = state >= 0
            context = evidence[i] if evidence is not None else None
            design = transition_features(previous, weights[i], t, len(path), context)[0, observed]
            x.extend(design)
            z.extend(state[observed])
            y.extend([labels[i]]*len(design))
            previous = state[None, :]
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    models = []
    for cls in (0, 1):
        selected = y == cls
        observations = z[selected]
        if np.unique(observations).size < 2:
            models.append(SmoothedTransition(observations))
        else:
            models.append(logistic().fit(x[selected], observations))
    return models


def chain_evidence(paths, weights, train, test, labels, support, evidence=None):
    models = fit_chain(paths, weights, labels, train, evidence)
    cache, count_cache = {}, {}
    conditional = np.empty(len(test))
    joint = np.empty(len(test))
    timing = np.empty(len(test))
    for local, i in enumerate(test):
        path = paths[i]
        mask = path >= 0
        candidate_evidence = evidence[i] if evidence is not None else None
        context = (mask.shape, mask.tobytes(), tuple(weights[i]),
                   tuple(candidate_evidence) if candidate_evidence is not None else None)
        if context not in cache:
            state_counts = [(next_states(row) == 1).sum(axis=1) for row in mask]
            cache[context] = (state_counts, [
                forward_distribution(mask, weights[i], model, candidate_evidence) for model in models
            ])
        state_counts, distributions = cache[context]
        round_counts = tuple((path == 1).sum(axis=1))
        count_key = (context, round_counts)
        if count_key not in count_cache:
            count_cache[count_key] = [count_path_log_mass(state_counts, transitions, round_counts)
                                      for _, transitions in distributions]
        indices = [int(row[observed] @ (1 << np.arange(observed.sum())))
                   for row, observed in zip(path, mask)]
        likelihoods, masses = [], []
        for mass, log_transition in distributions:
            likelihoods.append(sum(matrix[a, b] for matrix, a, b in
                                   zip(log_transition, [0]+indices[:-1], indices)))
            masses.append(np.log(max(mass[support[i]], 1e-300)))
        joint[local] = likelihoods[1] - likelihoods[0]
        marginal_support = masses[1] - masses[0]
        conditional[local] = joint[local] - marginal_support
        count_negative, count_positive = count_cache[count_key]
        timing[local] = count_positive - count_negative - marginal_support
    return conditional, joint, timing


def splits(debates, row_debate, scheme):
    group = np.array([d['group'] for d in debates])
    bench = np.array([d['bench'] for d in debates])
    roster = np.array([d['config'] for d in debates])
    if scheme == 'external':
        target = np.array(['arm' in d for d in debates])
        yield 'external', np.flatnonzero(~target[row_debate]), np.flatnonzero(target)
    elif scheme == 'suite_question_folds':
        for tr, te in GroupKFold(min(5, len(set(group)))).split(group, groups=group):
            yield 'question', np.flatnonzero(np.isin(group[row_debate], group[tr])), te
    elif scheme == SCHEMES[0]:
        subset = (roster == 'E_orig') & np.isin(bench, CORE)
        row_indices = np.flatnonzero(subset[row_debate])
        subjects = group[row_debate[row_indices]]
        for tr, te in GroupKFold(5).split(subjects, groups=subjects):
            yield 'core', row_indices[tr], np.flatnonzero(subset & np.isin(group, subjects[te]))
    elif scheme == SCHEMES[1]:
        for name in sorted(set(bench)):
            yield name, np.flatnonzero(bench[row_debate] != name), np.flatnonzero(bench == name)
    else:
        for tr, te in GroupKFold(5).split(group, groups=group):
            for name in sorted(set(roster)):
                yield name, np.flatnonzero((roster[row_debate] != name) & np.isin(group[row_debate], group[tr])), te[roster[te] == name]


def override_scores(debates, rows, design, labels, train, test, row_debate, logits):
    """Matched-budget learned override of final plurality on the same candidates."""
    by_debate = defaultdict(list)
    for i in train:
        by_debate[row_debate[i]].append(i)
    x, y = [], []
    for di, indices in by_debate.items():
        final = majority(debates[di]['buckets'][-1].values())
        anchor = next((i for i in indices if rows[i]['hypothesis'] == final), None)
        if anchor is None:
            continue
        for candidate in indices:
            if labels[candidate] != labels[anchor]:
                x.append(design[candidate] - design[anchor])
                y.append(labels[candidate])
    if len(set(y)) < 2:
        return logits.copy()
    gate = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=2,
                                           random_state=42).fit(x, y)
    scores = logits.copy()
    test_by_debate = defaultdict(list)
    for local, i in enumerate(test):
        test_by_debate[row_debate[i]].append(local)
    gate_design = []
    gate_positions = []
    for di, indices in test_by_debate.items():
        final = majority(debates[di]['buckets'][-1].values())
        anchor = next((j for j in indices if rows[test[j]]['hypothesis'] == final), None)
        if anchor is None:
            continue
        scores[anchor] = 0.
        for j in indices:
            if j != anchor:
                gate_positions.append(j)
                gate_design.append(design[test[j]] - design[test[anchor]])
    if gate_positions:
        scores[gate_positions] = gate.decision_function(gate_design)
    return scores


def fitted_context(debates, row_debate, paths, features, train):
    weights_by_slot, mean = context_weights(debates, np.unique(row_debate[train]))
    weights_by_debate = [
        np.array([weights_by_slot.get((d['config'], a), mean) for a in d['agents']])
        for d in debates
    ]
    weights = [weights_by_debate[i] for i in row_debate]
    context = np.array([[z.shape[1], z.shape[0], (z >= 0).sum(), w.mean(),
                         w.std() if np.ptp(w) > 1e-12 else 0.]
                        for z, w in zip(paths, weights)])
    return weights, mean, context, np.column_stack((features[:, 0], context))


def trajectory_design(paths, weights, features, context):
    shape = (max(p.shape[0] for p in paths), max(p.shape[1] for p in paths))
    flat = np.full((len(paths), *shape), -2)
    slot = np.zeros((len(paths), shape[1]))
    for i, path in enumerate(paths):
        flat[i, :path.shape[0], :path.shape[1]] = path
        slot[i, :len(weights[i])] = weights[i]
    return np.column_stack((features, context, slot,
                            *[(flat == state).reshape(len(paths), -1) for state in (-1, 0, 1)]))


def weighted_round_design(paths, weights, features, context):
    """Retain per-round counts and weighted votes, without supporter identities."""
    rounds = max(p.shape[0] for p in paths)
    summary = np.full((len(paths), rounds, 3), -1.)
    for i, (path, competence) in enumerate(zip(paths, weights, strict=True)):
        votes = path == 1
        summary[i, :len(path)] = np.column_stack((
            votes.sum(axis=1), votes @ competence, (path >= 0).sum(axis=1),
        ))
    return np.column_stack((features, context, summary.reshape(len(paths), -1)))


def fit_score_weights(design, y, original_weights):
    def objective(parameters):
        logits = design @ parameters
        shift = parameters - original_weights
        loss = (np.logaddexp(0, logits) - y*logits).sum() + 5*(shift @ shift)
        gradient = design.T @ (expit(logits) - y) + 10*shift
        return loss, gradient

    result = minimize(objective, original_weights, jac=True, method='L-BFGS-B',
                      bounds=[(None, None)] + [(0, None)]*(design.shape[1]-1))
    if not result.success:
        raise RuntimeError(f'VORSA calibration did not converge: {result.message}')
    return result.x


def calibration_weights(debates, row_debate, paths, features, labels, train, hybrid=False):
    """Estimate weights using predictions on question groups withheld inside training."""
    groups = [debates[i]['group'] for i in row_debate[train]]
    fit_local, validation_local = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                                       .split(train, groups=groups))
    fit, validation = train[fit_local], train[validation_local]
    weights, _, context, contextual = fitted_context(debates, row_debate, paths, features, fit)
    if hybrid:
        raw = trajectory_design(paths, weights, features, context)
        base = logistic().fit(raw[fit], labels[fit]).decision_function(raw[validation])
    else:
        base = logistic().fit(contextual[fit], labels[fit]).decision_function(contextual[validation])
    full, _, timing = chain_evidence(paths, weights, fit, validation, labels, features[:, 0])
    design = np.column_stack((np.ones(len(validation)), base, timing, full-timing))
    focus = 0. if hybrid else 1.
    return fit_score_weights(design, labels[validation], np.array([0., 1., focus, focus]))


def score(debates, rows, paths, features, labels, row_debate, scheme, draws, calibrate=False, hybrid=False,
          collect_logits=None, *, retention_control=False, collect_pairs=None,
          collect_decisions=None):
    full_rows = []
    pairs = []
    calibration = []
    if retention_control:
        retained = np.full((len(paths), max(path.shape[0] for path in paths) - 1), -1.)
        for i, path in enumerate(paths):
            stays = (path[:-1] == 1) & (path[1:] == 1)
            retained[i, :len(stays)] = stays.sum(axis=1)
    for setting, train, test_debates in splits(debates, row_debate, scheme):
        test = np.flatnonzero(np.isin(row_debate, test_debates))
        if not len(test):
            raise ValueError(f'No recovered candidates for {scheme}, {setting}')
        tr_groups = {debates[i]['group'] for i in row_debate[train]}
        assert tr_groups.isdisjoint(debates[i]['group'] for i in test_debates)
        weights, mean, context, contextual = fitted_context(debates, row_debate, paths, features, train)
        base = logistic().fit(contextual[train], labels[train]).decision_function(contextual[test])
        conditional, joint, timing = chain_evidence(paths, weights, train, test, labels, features[:, 0])
        neutral = [np.full(len(w), mean) for w in weights]
        conditional_neutral, _, _ = chain_evidence(paths, neutral, train, test, labels, features[:, 0])
        neutral_base = logistic().fit(contextual[train, :4], labels[train]).decision_function(contextual[test, :4])
        scores = {name: logistic().fit(features[train][:, cols], labels[train]).decision_function(features[test][:, cols])
                  for name, cols in FEATURE_NAMES.items()}
        scores.update(context_support=base, pier=base+conditional, pier_joint=base+joint,
                      pier_timing=base+timing,
                      pier_no_competence=neutral_base+conditional_neutral)
        if calibrate:
            coef = calibration_weights(debates, row_debate, paths, features, labels, train)
            scores['pier_calibrated'] = coef[0] + coef[1]*base + coef[2]*timing + coef[3]*(conditional-timing)
            calibration.append({'setting': setting, 'coefficients': coef.tolist()})

        weighted_rounds = weighted_round_design(paths, weights, features, context)
        scores['competence_weighted_trajectory'] = logistic().fit(
            weighted_rounds[train], labels[train]).decision_function(weighted_rounds[test])
        if retention_control:
            retention_design = np.column_stack((weighted_rounds, retained))
            scores['competence_plus_retention'] = logistic().fit(
                retention_design[train], labels[train]).decision_function(retention_design[test])
        raw = trajectory_design(paths, weights, features, context)
        scores['trajectory_logistic'] = logistic().fit(raw[train], labels[train]).decision_function(raw[test])
        if hybrid:
            coef = calibration_weights(debates, row_debate, paths, features, labels, train, hybrid=True)
            design = np.column_stack((np.ones(len(test)), scores['trajectory_logistic'], timing, conditional-timing))
            scores['trajectory_logistic_pier'] = design @ coef
            calibration.append({'setting': setting, 'coefficients': coef.tolist()})
        boost = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=2, random_state=42)
        scores['trajectory_boost'] = boost.fit(raw[train], labels[train]).decision_function(raw[test])

        gate_values = override_scores(debates, rows, raw, labels, train, test, row_debate,
                                      scores['trajectory_boost'])
        local_by_debate = defaultdict(list)
        for local, candidate in enumerate(test):
            local_by_debate[row_debate[candidate]].append(local)
        for di in test_debates:
            debate = debates[di]
            local_indices = local_by_debate[di]
            gold = {rows[test[j]]['hypothesis'] for j in local_indices if labels[test[j]]}
            if collect_logits is not None:
                collect_logits(di, {
                    rows[test[j]]['hypothesis']: {name: float(values[j]) for name, values in scores.items()}
                    for j in local_indices
                })
            record = {'group': debate['group'], 'setting': debate.get('arm', setting), 'candidate': {},
                      'correct': {'final_plurality': int(majority(debate['buckets'][-1].values()) in gold),
                                  'round0_plurality': int(majority(debate['buckets'][0].values()) in gold),
                                  'free_mad': free_mad_expected_accuracy(debate['buckets'], gold)},
                      'confidence': {}, 'top3': {}}
            record['correct'].update(debate.get('extra_accuracy', {}))
            for name, values in scores.items():
                ranked = sorted(local_indices, key=lambda j: (values[j], features[test[j], 0],
                                str(rows[test[j]]['hypothesis'])), reverse=True)
                winner = ranked[0] if ranked else None
                record['top3'][name] = int(any(labels[test[j]] for j in ranked[:3]))
                record['correct'][name] = int(winner is not None and labels[test[winner]])
                record['confidence'][name] = float(expit(values[winner])) if winner is not None else -1.
                record['candidate'][name] = expit(values[local_indices]).tolist()
            gate_pick = max(local_indices, key=lambda j: (gate_values[j], features[test[j], 0],
                            str(rows[test[j]]['hypothesis'])), default=None)
            record['correct']['learned_override'] = int(gate_pick is not None and labels[test[gate_pick]])
            record['labels'] = labels[test[local_indices]].tolist()
            full_rows.append(record)
            if collect_decisions is not None:
                collect_decisions(di, record['correct'])
            for a, b in combinations(local_indices, 2):
                if labels[test[a]] == labels[test[b]] or features[test[a], 0] != features[test[b], 0]:
                    continue
                good, bad = (a, b) if labels[test[a]] else (b, a)
                same_counts = np.array_equal((paths[test[good]] == 1).sum(axis=1),
                                             (paths[test[bad]] == 1).sum(axis=1))
                votes = {name: float((1 + np.sign(v[good] - v[bad])) / 2) for name, v in scores.items()}
                pairs.append((debate['group'], votes, same_counts))
                if collect_pairs is not None:
                    collect_pairs(di, rows[test[good]]['hypothesis'], rows[test[bad]]['hypothesis'],
                                  same_counts, votes)
        print(scheme, setting, len(test_debates), flush=True)

    groups = [row['group'] for row in full_rows]
    correctness = {name: np.array([row['correct'][name] for row in full_rows])
                   for name in full_rows[0]['correct']}
    candidate_y = np.array([y for row in full_rows for y in row['labels']])
    candidate_groups = [r['group'] for r in full_rows for _ in r['labels']]
    prediction = {name: np.clip(np.array([p for r in full_rows for p in r['candidate'][name]]), 1e-10, 1-1e-10)
                  for name in full_rows[0]['candidate']}
    losses = {name: ((prob-candidate_y)**2, -np.where(candidate_y, np.log(prob), np.log1p(-prob)))
              for name, prob in prediction.items()}
    metric = {}
    for name, (brier, log_loss) in losses.items():
        order = sorted(range(len(full_rows)), key=lambda i: (-full_rows[i]['confidence'][name], i))
        matched = np.array([p[1][name] for p in pairs])
        metric[name] = {
            'accuracy': float(correctness[name].mean()),
            'brier': float(brier.mean()), 'log_loss': float(log_loss.mean()),
            'auc': float(roc_auc_score(candidate_y, prediction[name])) if len(set(candidate_y)) == 2 else None,
            'top3_accuracy': float(np.mean([row['top3'][name] for row in full_rows])),
            'gain_over_support': intervals(groups, correctness[name]-correctness['support'], draws),
            'brier_reduction': intervals(candidate_groups, losses['support'][0]-brier, draws),
            'log_loss_reduction': intervals(candidate_groups, losses['support'][1]-log_loss, draws),
            'matched_concordance': intervals([p[0] for p in pairs], matched, draws) if pairs else None,
            'risk_at_coverage': {str(c): float(1-correctness[name][order[:max(1, round(len(order)*c))]].mean())
                                 for c in (.25, .5, .75, 1.)},
        }
    same_count_pairs = [p for p in pairs if p[2]]
    result = {
        'debates': len(groups), 'items': len(set(groups)), 'candidates': len(candidate_y),
        'matched_pairs': len(pairs), 'models': metric,
        'same_round_count_pairs': len(same_count_pairs),
        'pier_assignment_contrast': intervals([p[0] for p in same_count_pairs],
                                              [p[1]['pier']-p[1]['pier_timing'] for p in same_count_pairs], draws)
        if same_count_pairs else None,
        'pier_accuracy_contrasts': {name: intervals(groups, correctness['pier']-ys, draws)
                                    for name, ys in correctness.items() if name != 'pier'},
        'pier_loss_contrasts': {
            name: {metric: intervals(candidate_groups, values[i]-losses['pier'][i], draws)
                   for i, metric in enumerate(('brier', 'log_loss'))}
            for name, values in losses.items() if name != 'pier'
        },
        'pier_matched_contrasts': {
            name: intervals([p[0] for p in pairs], [p[1]['pier']-p[1][name] for p in pairs], draws)
            for name in metric if name != 'pier' and pairs
        },
        'baseline_accuracy': {name: float(ys.mean()) for name, ys in correctness.items() if name not in metric},
        'by_setting': {name: {model: float(np.mean([r['correct'][model] for r in full_rows if r['setting'] == name]))
                              for model in correctness}
                       for name in sorted({r['setting'] for r in full_rows})},
    }
    if calibrate or hybrid:
        name = 'trajectory_logistic_pier' if hybrid else 'pier_calibrated'
        result['calibration_folds'] = calibration
        result['calibrated_accuracy_contrasts'] = {
            comparator: intervals(groups, correctness[name]-ys, draws)
            for comparator, ys in correctness.items() if comparator != name
        }
        result['calibrated_loss_contrasts'] = {
            comparator: {metric_name: intervals(candidate_groups, values[i]-losses[name][i], draws)
                         for i, metric_name in enumerate(('brier', 'log_loss'))}
            for comparator, values in losses.items() if comparator != name
        }
        result['calibrated_matched_contrasts'] = {
            comparator: intervals([p[0] for p in pairs], [p[1][name]-p[1][comparator] for p in pairs], draws)
            for comparator in metric if comparator != name and pairs
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scheme', choices=SCHEMES, help='Evaluate only the named archive split')
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--calibrate-pier', action='store_true', help='Fit exploratory component weights inside each training fold')
    variants.add_argument('--combine-logistic-pier', action='store_true',
                          help='Test whether conditional VORSA terms add to trajectory logistic regression')
    parser.add_argument('--exclude-truthfulqa', action='store_true',
                        help='Refit and evaluate archive splits without TruthfulQA')
    parser.add_argument('--live-plan', type=Path)
    parser.add_argument('--live-run', type=Path)
    parser.add_argument('--allow-archive-items', action='store_true',
                        help='Use a previously observed pilot descriptively without treating it as confirmation')
    parser.add_argument('--draws', type=int, default=4000)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if (args.live_plan or args.scheme or args.calibrate_pier or args.combine_logistic_pier
            or args.exclude_truthfulqa) and not args.out:
        parser.error('--out is required for a single split, live run, score variant, or benchmark exclusion')
    if args.draws < 1:
        parser.error('--draws must be positive')
    output = args.out or Path('results/tables/e36_conditional_provenance.json')
    if bool(args.live_plan) != bool(args.live_run):
        parser.error('--live-plan and --live-run must be supplied together')
    if args.live_plan and (args.scheme or args.exclude_truthfulqa):
        parser.error('--scheme and --exclude-truthfulqa apply only to archive runs')
    debates = load_debates(truthfulqa_references())
    if args.exclude_truthfulqa:
        debates = [d for d in debates if d['bench'] != 'truthfulqa']
    schemes = (args.scheme,) if args.scheme else SCHEMES
    if args.live_plan:
        plan = read_json(args.live_plan)
        manifest = read_json(args.live_run / 'run.json')
        if manifest['mock'] or manifest['plan_sha256'] != fingerprint(plan):
            parser.error('The live run must be real and must match the frozen plan')
        archive_items = {d['group'] for d in debates}
        external = []
        for trial in plan['trials']:
            if trial['sampling']:
                continue
            q = plan['questions'][trial['question']]
            group = f"{q['benchmark']}|{q['question_id']}"
            if group in archive_items and not args.allow_archive_items:
                parser.error(f'Question overlap with training archive: {group}')
            log = read_json(args.live_run / 'trials' / f"{trial['id']}.json")
            if log['trial'] != trial or len(log['rounds']) != plan['settings']['rounds']:
                parser.error(f"Trial does not match the plan: {trial['id']}")
            agents = tuple(str(i) for i in range(len(trial['assignments'])))
            roster = 'live|' + fingerprint(trial['assignments'])[:12]
            external.append({
                'arm': trial['arm'], 'config': roster, 'bench': q['benchmark'], 'group': group,
                'agents': agents,
                'buckets': [dict(zip(agents, (a['bucket'] for a in r), strict=True)) for r in log['rounds']],
                'labels': [dict(zip(agents, (a['correct'] for a in r), strict=True)) for r in log['rounds']],
            })
        target_groups = {d['group'] for d in external}
        debates = [d for d in debates if d['group'] not in target_groups] + external
        schemes = ('external',)
    rows = candidate_rows(debates)
    row_debate = np.array([r['di'] for r in rows])
    paths = [trajectory(debates[r['di']], r['hypothesis']) for r in rows]
    features = np.array([[r[k] for k in ('n_support', 'n_independent', 'persistence', 'first')] for r in rows])
    labels = np.array([r['correct'] for r in rows])
    report = {}
    for scheme in schemes:
        report[scheme] = score(debates, rows, paths, features, labels, row_debate, scheme, args.draws,
                               calibrate=args.calibrate_pier, hybrid=args.combine_logistic_pier)
        write_json(output, report)


if __name__ == '__main__':
    main()
