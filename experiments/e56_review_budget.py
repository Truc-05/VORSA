"""Stress-test frozen incident review queues and compare with uniform random review."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from experiments.e34_collective_reliability import fingerprint, read_json, seed_for, write_json
from experiments import e52_rcaeval_selective_debate as replay
from scripts.paper_palette import ARIAL_MATH, BRICK, NAVY, NEUTRAL, PEACH, SKY, format_paper_text

RE3 = Path('results/rcaeval/re3-external/transfer')
BUDGETS = (10, 20, 30, 40)
POLICIES = (replay.TELEMETRY, replay.FULL_VOTES, replay.FULL_PIER)
DISPLAY = (
    (replay.TELEMETRY, 'Telemetry'),
    (replay.FULL_VOTES, 'Full voting'),
    (replay.SELECTIVE_VOTES, 'Selective voting'),
    (replay.SELECTIVE_PIER, 'Selective VORSA'),
)


def summarize(source, reference):
    if reference['source_report_sha256'] != fingerprint(source):
        raise ValueError('The score report must match the frozen selective replay.')
    rows = sorted(source['per_incident'], key=lambda row: row['id'])
    ids = np.array([row['id'] for row in rows])
    n = len(rows)
    wrong = np.array([row['metrics_top1_wrong'] for row in rows], dtype=int)
    errors = int(wrong.sum())
    if len(set(ids)) != n or n != source['incidents'] or errors + source['metrics_top1_correct'] != n:
        raise ValueError('Incident IDs and diagnosis totals must match the score report.')
    scores = np.array([[row['scores'][policy] for row in rows] for policy in POLICIES])
    if not np.isfinite(scores).all():
        raise ValueError('Incident scores must be finite.')
    priority = np.array([seed_for(replay.PROTOCOL['random_gate_seed'], str(cid)) for cid in ids])
    result = {'incidents': n, 'incorrect_diagnoses': errors, 'budgets': {}}
    for fraction in BUDGETS:
        review, _, _ = replay.rank_and_route(*scores, priority, ids, review_budget=(fraction, 100))
        slots = len(review[replay.TELEMETRY])
        expected = slots * errors / n
        if fraction == 20:
            for name, indices in review.items():
                if list(ids[indices]) != reference['review_ids'][name]:
                    raise ValueError(f'20% queue changed for {name}.')
        metrics = {}
        for name, indices in review.items():
            caught = int(wrong[indices].sum())
            metrics[name] = {
                'errors_captured': caught,
                'review_precision': caught / slots,
                'error_capture_rate': caught / errors if errors else None,
                'lift_over_uniform': caught / expected if expected else None,
                'unreviewed_error_rate': (errors - caught) / (n - slots),
            }
        metrics['uniform_random_review'] = {
            'errors_captured': expected,
            'errors_captured_95_prediction_interval': hypergeom.ppf([.025, .975], n, errors, slots).astype(int).tolist(),
            'review_precision': errors / n,
            'error_capture_rate': slots / n if errors else None,
            'lift_over_uniform': 1 if errors else None,
            'unreviewed_error_rate': errors / n,
        }
        result['budgets'][str(fraction)] = {
            'review_slots': slots, 'unreviewed_coverage': (n - slots) / n, 'policies': metrics}
    return result


def plot(cohorts, basename):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'text.color': '#172334'})
    fig = plt.figure(figsize=(3.41, 1.38))
    axes = [fig.add_axes((left, .31, .356, .46)) for left in (.26, .632)]
    palette = LinearSegmentedColormap.from_list('risk', [NAVY, SKY, NEUTRAL, PEACH, BRICK])
    norm = Normalize(-20, 20)
    row_names = [name for _, name in DISPLAY]
    for index, (ax, (cohort, report)) in enumerate(zip(axes, cohorts.items(), strict=True)):
        budgets = [report['budgets'][str(budget)]['policies'] for budget in BUDGETS]
        random_risk = np.array([p['uniform_random_review']['unreviewed_error_rate'] for p in budgets])
        risk = np.array([[p[key]['unreviewed_error_rate'] for p in budgets] for key, _ in DISPLAY])
        difference = 100 * (risk - random_risk)
        ax.imshow(difference, cmap=palette, norm=norm, aspect='auto')
        for (row, col), value in np.ndenumerate(difference):
            number = '0.0' if abs(value) < .05 else f'{value:+.1f}'.replace('-', '−')
            rgb = np.array(palette(norm(value))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            luminance = linear @ [.2126, .7152, .0722]
            ax.text(col, row, number, ha='center', va='center', fontsize=7.3, weight='bold',
                    color='white' if luminance < .21 else '#172334')
        ax.set_xticks(range(len(BUDGETS)), [f'{budget}%' for budget in BUDGETS])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(DISPLAY)), row_names if index == 0 else [''] * len(DISPLAY))
        ax.set_xticks(np.arange(len(BUDGETS) + 1) - .5, minor=True)
        ax.set_yticks(np.arange(len(DISPLAY) + 1) - .5, minor=True)
        ax.grid(which='minor', color='white', lw=.75)
        ax.tick_params(which='both', length=0, pad=3, labelsize=7.1)
        ax.spines[:].set_visible(False)
        ax.add_patch(Rectangle((.5, -.5), 1, len(DISPLAY), fill=False, ec='#394d63', lw=.8,
                               clip_on=False, zorder=4))
        ax.get_xticklabels()[1].set_fontweight('bold')
        if index == 0:
            ax.get_yticklabels()[-1].set_fontweight('bold')
        bounds = ax.get_position()
        fig.text(bounds.x0, .989, f'{chr(97+index)}) {cohort} · n = {report["incidents"]}',
                 va='top', fontsize=8.7, weight='bold', color='black')

    fig.text(.011, .836, 'Review budget', fontsize=7.1, va='center', color='#47566a')
    fig.text(.625, .252, 'Risk difference vs. random review (pp)', fontsize=7.4,
             ha='center', va='top')
    scale = fig.add_axes((.47, .108, .31, .049))
    scale.imshow(np.linspace(-20, 20, 256)[None, :], cmap=palette, norm=norm,
                 aspect='auto', extent=(-20, 20, 0, 1))
    scale.set_axis_off()
    for x, label, color in ((.455, 'Lower', NAVY), (.795, 'Higher', BRICK)):
        fig.text(x, .132, label, ha='right' if x < .5 else 'left', va='center',
                 fontsize=6.9, color=color)
    for x, label in ((.47, '−20'), (.625, '0'), (.78, '+20')):
        fig.text(x, .074, label, ha='center', va='top', fontsize=6.5)
    with matplotlib.rc_context(ARIAL_MATH):
        format_paper_text(fig, scale=1.09)
        for suffix in ('.pdf', '.png'):
            fig.savefig(basename.with_suffix(suffix), dpi=300, facecolor='white',
                        bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/tables/e56_review_budgets.json'))
    parser.add_argument('--figure', type=Path, default=Path('figures/figA_review_risk_coverage'))
    args = parser.parse_args()
    cohorts = {name: summarize(read_json(root / 'eval-report.json'), read_json(root / report))
               for name, root, report in (
                   ('RE2', replay.ROOT, 'selective-replay.json'), ('RE3', RE3, 'selective-external.json'))}
    write_json(args.out, cohorts)
    plot(cohorts, args.figure)
    for name, result in cohorts.items():
        core = result['budgets']['20']
        print(name, core['review_slots'], {k: v['errors_captured'] for k, v in core['policies'].items()})


if __name__ == '__main__':
    main()
