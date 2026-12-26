"""Draw three alternatives for the first results figure without replacing paper assets."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

from scripts.plot_eaai_results import (
    BLUE, BRICK, GRID, NAVY, PEACH, ROSTERS, TASKS, PercentFormatter, plt, save,
)

ROOT = Path(__file__).resolve().parents[1]
POOLED = 'Pooled'
COLORS = mpl.colors.LinearSegmentedColormap.from_list(
    'correctness', ['#193b64', '#9bbcd9', '#fff2df', '#c94f35', '#901f20'],
)
GAINS = mpl.colors.LinearSegmentedColormap.from_list(
    'gain', ['#265989', '#e0edf5', '#fffdf8', '#f5c6a5', '#9f2722'],
)
MIN_CELL = 25
MIN_REFERENCE = 10


def report(name):
    return json.loads((ROOT / 'results' / 'tables' / f'{name}.json').read_text())


def panel(ax, letter, title, *, pad=11):
    ax.set_title(f'{letter}) {title}', loc='left', weight='bold', pad=pad, color='black')


def grid(ax, axis):
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(GRID)
    ax.grid(axis=axis, color=GRID, linewidth=.65)
    ax.set_axisbelow(True)


def matched_origin_gaps(strata):
    """Compare each opening count to other opening counts within the same stratum."""
    excess_correct = defaultdict(Counter)
    matched_counts = defaultdict(Counter)
    for (roster, _, total), cells in strata.items():
        stratum_size = sum(size for size, _ in cells.values())
        stratum_correct = sum(hits for _, hits in cells.values())
        for origin, (size, hits) in cells.items():
            reference_size = stratum_size - size
            if reference_size < MIN_REFERENCE:
                continue
            reference_rate = (stratum_correct - hits) / reference_size
            for group in (roster, POOLED):
                matched_counts[group][total, origin] += size
                excess_correct[group][total, origin] += hits - size * reference_rate
    return {
        group: {cell: 100 * excess_correct[group][cell] / size
                for cell, size in cells.items() if size >= MIN_CELL}
        for group, cells in matched_counts.items()
    }


def vote_cells(debates, n_candidates):
    from experiments.e33_provenance_audit import candidate_rows

    rows = candidate_rows(debates)
    if len(rows) != n_candidates:
        raise ValueError('Candidate records do not match the archived report')
    counts = {key: Counter() for key in (*ROSTERS, POOLED)}
    correct = {key: Counter() for key in counts}
    strata = defaultdict(dict)
    for row in rows:
        debate = debates[row['di']]
        cell = (row['n_support'], row['n_independent'])
        for group in (debate['config'], POOLED):
            counts[group][cell] += 1
            correct[group][cell] += row['correct']
        stratum = strata[debate['config'], debate['cell'], cell[0]]
        size, hits = stratum.get(cell[1], (0, 0))
        stratum[cell[1]] = (size + 1, hits + row['correct'])
    return counts, correct, matched_origin_gaps(strata)


def vote_surface(ax, counts, correct, ceiling, *, short=False, matched_colors=None,
                 show_axis_labels=True):
    cells = sorted(counts)
    x, y = np.array(cells).T
    n = np.array([counts[cell] for cell in cells])
    rates = np.array([correct[cell] for cell in cells]) / n
    matched = matched_colors is not None
    if not matched:
        color = [COLORS(rate) if size >= MIN_CELL else '#c3ccd2' for rate, size in zip(rates, n)]
        edge = 'white'
    else:
        color = [matched_colors.get(cell, '#9ba6af') for cell in cells]
        edge = '#344a60'
    ax.bar3d(x-.34, y-.34, np.zeros(len(x)), .69, .69, n/n.sum(),
             color=color, edgecolor=edge, linewidth=.47 if matched else .24, shade=False)
    ax.view_init(elev=27, azim=-64)
    ax.set_proj_type('ortho')
    aspect, zoom = ((1.37, .84, .72), 1.15) if matched else ((1.28, .84, .72), 1.02)
    ax.set_box_aspect(aspect, zoom=zoom)
    max_votes, max_origin = (int(x.max()), int(y.max())) if matched else (15, 5)
    ax.set(xlim=(.45, max_votes+.55), ylim=(-.44, max_origin+.48), zlim=(0, ceiling),
           xticks=[1, *range(3, max_votes+1, 3)], yticks=range(max_origin+1),
           zticks=np.arange(0, ceiling+1e-8, .10))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('#f5f8fa')
        axis.set_tick_params(labelsize=11.2 if matched else 8, pad=0, colors='black')
        if matched:
            axis.line.set(color='#344a60', linewidth=1.0)
            axis.pane.set(edgecolor='#7d8fa1', linewidth=.75)
            axis._axinfo['grid'].update(color='#d5dce2', linewidth=.55)
    ax.zaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if show_axis_labels:
        ax.set_xlabel('Total votes', labelpad=0, fontsize=11 if matched else 10, color='black')
        ax.set_ylabel('Round-zero votes' if matched else 'Opening votes', labelpad=-2 if matched else 0,
                      fontsize=11 if matched else 10, color='black')
    if short:
        ax.set_zlabel('Candidate share (%)' if matched else 'Candidates',
                      labelpad=1, color='black', fontsize=11 if matched else 10)


def correctness_key(fig, axis):
    fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 100), cmap=COLORS),
                 cax=axis, orientation='horizontal', ticks=[0, 25, 50, 75, 100],
                 label='Observed correctness (%)')


def six_surfaces(counts, correct, out, *, matched_gaps=None, stem=None):
    matched = matched_gaps is not None
    fig = plt.figure(figsize=(11.3, 6.3 if matched else 6.65))
    margins = (dict(left=.013, right=.987, top=.95, bottom=.16, wspace=.008, hspace=.11)
               if matched else dict(left=.02, right=.98, top=.95, bottom=.17, wspace=.06, hspace=.14))
    gs = fig.add_gridspec(2, 3, **margins)
    ceiling = np.ceil(max(max(c.values()) / c.total() for c in counts.values()) * 10) / 10
    if matched_gaps is not None:
        cap = np.ceil(max(abs(value) for cells in matched_gaps.values()
                          for value in cells.values()) / 10) * 10
        scale = mpl.colors.Normalize(-cap, cap)
    for i, (key, title) in enumerate({**ROSTERS, POOLED: POOLED}.items()):
        ax = fig.add_subplot(gs[i//3, i%3], projection='3d')
        colors = None if matched_gaps is None else {
            cell: COLORS(scale(gap)) for cell, gap in matched_gaps.get(key, {}).items()
        }
        show_share_label = i == 0 if matched else i % 3 == 0
        vote_surface(ax, counts[key], correct[key], ceiling, short=show_share_label,
                     matched_colors=colors, show_axis_labels=not matched or i >= 3)
        pos = gs[i//3, i%3].get_position(fig)
        n = counts[key].total()
        if matched:
            fig.text(pos.x0+.012, pos.y1+.012,
                     f'{chr(97+i)}) {title} · {n:,} candidates',
                     weight='bold', color='black', fontsize=13.2)
        else:
            fig.text(pos.x0, pos.y1+.012, f'{chr(97+i)}) {title}',
                     weight='bold', color='black')
            fig.text(pos.x1, pos.y1+.012, f'{n:,} candidates',
                     ha='right', fontsize=8.5, color='black')
    if matched_gaps is None:
        correctness_key(fig, fig.add_axes((.30, .112, .37, .021)))
        fig.text(.69, .123, 'Gray: fewer than 25 candidates', va='center', fontsize=9)
        stem = stem or 'overview_1_3d_by_ensemble'
    else:
        key_axis = fig.add_axes((.26, .068, .48, .026))
        colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=scale, cmap=COLORS), cax=key_axis,
                                orientation='horizontal', ticks=np.linspace(-cap, cap, 5))
        colorbar.set_label('Correctness gap at the same vote total (pp)', size=12, weight='bold')
        colorbar.outline.set(edgecolor='#344a60', linewidth=1)
        key_axis.tick_params(labelsize=10, pad=2)
        stem = stem or 'overview_1_3d_matched_correctness'
    save(fig, out, stem, paper_scale=1)


def benchmark_panels(replay, odds, scores, out):
    keys = [*TASKS, POOLED]
    fig, (availability, origin, accuracy) = plt.subplots(
        1, 3, figsize=(11.6, 4.25), gridspec_kw={'width_ratios': (1, 1, 1.38)},
        layout=None,
    )
    fig.subplots_adjust(left=.145, right=.985, top=.84, bottom=.16, wspace=.22)
    estimates = [replay['by_setting'][key] for key in TASKS] + [replay['pooled']]
    y = np.arange(len(keys))
    low = np.array([e['accuracy']['final_recall']*100 for e in estimates])
    high = np.array([e['accuracy']['history_recall']*100 for e in estimates])
    for ax in (availability, origin, accuracy):
        ax.set_ylim(len(keys)-.5, -.5)
    for ax in (availability, origin):
        ax.axhspan(6.5, 7.5, facecolor='#eaf0f5', zorder=0)
        grid(ax, 'x')
    availability.hlines(y, low, high, color='#8a9fb2', linewidth=2.5)
    availability.scatter(low, y, color=NAVY, s=34, label='Final pool', zorder=3)
    availability.scatter(high, y, color=BRICK, marker='D', s=35, label='History pool', zorder=3)
    availability.set(yticks=y, yticklabels=[*TASKS.values(), POOLED],
                     xlim=(64, 102), xlabel='Correct-answer recall (%)')
    availability.legend(loc='lower center', bbox_to_anchor=(.5, 1.005), ncol=2,
                        columnspacing=.9, frameon=False, fontsize=8.5)
    panel(availability, 'a', 'Answer availability', pad=29)
    for i, est in enumerate(odds):
        x, (lo, hi) = est
        origin.errorbar(x, i, xerr=[[x-lo], [hi-x]], color=BRICK if lo > 0 else BLUE,
                        marker='D' if i == 7 else 'o', markersize=5, capsize=3)
    origin.axvline(0, linestyle='--', color='#627588', linewidth=.9)
    origin.set(yticks=[], xlabel='Round-zero coefficient (95% CI)', xlim=(-.24, 1.67))
    panel(origin, 'b', 'Early support and correctness', pad=29)
    comparisons = ('final_plurality', 'support', 'trajectory_logistic', 'trajectory_boost')
    estimates = [scores['by_setting'][key] for key in TASKS]
    estimates += [{**scores['baseline_accuracy'], **{k: v['accuracy'] for k, v in scores['models'].items()}}]
    delta = np.array([[100*(row['pier']-row[baseline]) for baseline in comparisons]
                      for row in estimates])
    accuracy.imshow(delta, aspect='auto', cmap=GAINS,
                           norm=mpl.colors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=12))
    accuracy.set_xticks(range(4), ['Final\nvote', 'History\nsupport', 'Trajectory\nlogistic', 'Trajectory\nboosting'])
    accuracy.set_yticks([])
    accuracy.axhline(6.5, color=NAVY, linewidth=1.3)
    for i, row in enumerate(delta):
        for j, val in enumerate(row):
            label = f'{val:+.2f}' if abs(val) >= .005 else '0.00'
            accuracy.text(j, i, label, ha='center', va='center',
                          color='white' if val > 7.6 or val < -2.25 else 'black',
                          fontsize=9, weight='bold' if i == 7 else 'normal')
    panel(accuracy, 'c', 'VORSA top-1 gain (pp)', pad=29)
    save(fig, out, 'overview_2_benchmark_synthesis', paper_scale=1)


def hybrid(counts, correct, replay, associations, matches, scores, out):
    fig = plt.figure(figsize=(10.8, 7.35))
    gs = fig.add_gridspec(2, 2, left=.083, right=.98, top=.942, bottom=.09,
                          width_ratios=(1, 1), height_ratios=(1.13, 1),
                          wspace=.36, hspace=.56)
    surface = fig.add_subplot(gs[0, 0], projection='3d')
    pooled = counts[POOLED]
    vote_surface(surface, pooled, correct[POOLED], np.ceil(max(pooled.values())/pooled.total()*10)/10,
                 short=True)
    box = gs[0, 0].get_position(fig)
    fig.text(box.x0, box.y1+.01, f'a) Pooled votes · {pooled.total():,} candidates', weight='bold')
    cb = fig.add_axes((box.x0+.04, box.y0-.066, box.width*.66, .013))
    correctness_key(fig, cb)
    fig.text(cb.get_position().x1+.018, cb.get_position().y0+.006,
             'Gray: n < 25', va='center', fontsize=8)
    recall = fig.add_subplot(gs[0, 1])
    panel(recall, 'b', 'Correct answers recovered from history')
    grid(recall, 'x')
    r = [replay['by_setting'][key]['extinction'] for key in TASKS] + [replay['pooled']['extinction']]
    y = np.arange(len(r))
    recall.barh(y, [100*d['estimate'] for d in r],
                color=['#a9c6de']*7+[PEACH], edgecolor=[NAVY]*7+[BRICK])
    for i, d in enumerate(r):
        lo, hi = np.array(d['ci95'])*100
        x = d['estimate']*100
        recall.errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt='none', color=NAVY, capsize=2)
    recall.set(yticks=y, yticklabels=[*TASKS.values(), POOLED], xlim=(0, 20),
               xlabel='Recall gain (pp) with 95% CI')
    recall.invert_yaxis()
    origin = fig.add_subplot(gs[1, 0])
    panel(origin, 'c', 'Early support and correctness')
    grid(origin, 'x')
    origin.axvline(0, color='#627588', linestyle='--', linewidth=.9)
    for i, key in enumerate(ROSTERS):
        est = associations['origin_by_roster'][key]
        x, (lo, hi) = est['estimate'][0], est['ci'][0]
        origin.errorbar(x, i, xerr=[[x-lo], [hi-x]], marker='D' if lo > 0 else 'o',
                        color=BRICK if lo > 0 else BLUE, capsize=3)
    origin.set(yticks=np.arange(5), yticklabels=list(ROSTERS.values()),
               xlabel='Round-zero coefficient (95% CI)', xlim=(-.16, 1.43))
    origin.invert_yaxis()
    ranking = fig.add_subplot(gs[1, 1])
    panel(ranking, 'd', f'Ranking at equal support · {matches["pairs"]:,} pairs')
    grid(ranking, 'y')
    display = (scores['models']['support']['matched_concordance'],
               matches['concordance']['pier_timing'], matches['concordance']['pier'])
    x = np.arange(3)
    vals = 100*np.array([d['estimate'] for d in display])
    intervals = 100*np.array([d['ci95'] for d in display])
    ranking.bar(x, vals, width=.57, color=['#e6eef4', '#a9c6de', PEACH],
                edgecolor=[NAVY, NAVY, BRICK])
    ranking.errorbar(x, vals, yerr=[vals-intervals[:, 0], intervals[:, 1]-vals],
                     fmt='none', color=NAVY, capsize=3)
    for i, v in enumerate(vals):
        ranking.text(i, intervals[i, 1]+2, f'{v:.2f}', ha='center', weight='bold')
    ranking.set(xticks=x, xticklabels=['Total support', 'Round counts', 'VORSA'],
                ylim=(0, 78), yticks=[0, 25, 50, 75], ylabel='Concordance (%)')
    save(fig, out, 'overview_3_3d_and_findings', paper_scale=1)


def main():
    from experiments.e37_eaai_suite import suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'figures'/'overview-options')
    parser.add_argument('--matched-only', action='store_true',
                        help='Generate only the matched-correctness variant of option 1.')
    args = parser.parse_args()
    diagnostics = report('e37_archive_diagnostics')
    counts, correct, matched = vote_cells(
        suite(diagnostics['policy']), diagnostics['candidates'],
    )
    six_surfaces(counts, correct, args.out, matched_gaps=matched)
    if args.matched_only:
        return
    origin = report('e37_archive_benchmark_origin')['origin_by_benchmark']
    validation = report('e53_archive')
    scores = validation['leave_benchmark_out']
    replay = diagnostics['paired_replay']
    associations = diagnostics['associations']
    odds = [(origin[key]['origin_coefficient']['estimate'], origin[key]['origin_coefficient']['ci95'])
            for key in TASKS]
    pooled = associations['models']['matched']
    odds.append((pooled['estimate'][0], pooled['ci'][0]))
    six_surfaces(counts, correct, args.out)
    benchmark_panels(replay, odds, scores, args.out)
    hybrid(counts, correct, replay, associations, validation['matched_pairs']['all_equal_support'],
           scores, args.out)


if __name__ == '__main__':
    main()
