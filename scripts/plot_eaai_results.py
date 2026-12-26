"""Build the three manuscript result plates from the seven-benchmark reports."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.paper_palette import (
    ARIAL_MATH, BLUE, BRICK, DARK_BRICK, GRID, INK, NAVY, ORANGE, PALE_BLUE, PEACH, SKY,
    format_paper_text,
)

TASKS = {
    'gsm8k': 'GSM8K', 'aqua': 'AQuA', 'strategyqa': 'StrategyQA',
    'commonsenseqa': 'CommonsenseQA', 'bbh': 'BBH', 'mmlu': 'MMLU',
    'arc': 'ARC-Challenge',
}
ROSTERS = {
    'E_orig': 'Original', 'E_7b': '7B', 'E_mixed': 'Mixed',
    'E_strong': 'Strong', 'E_n5': 'Five agents',
}
TEAL = '#21756e'
GOLD = '#bb772d'
MUTED = '#536474'
ICE = '#edf3f7'


def save(fig, folder, stem, *, paper_scale=None):
    folder.mkdir(parents=True, exist_ok=True)
    options = {}
    with mpl.rc_context(ARIAL_MATH if paper_scale else {}):
        if paper_scale:
            format_paper_text(fig, paper_scale)
            options = {'bbox_inches': 'tight', 'pad_inches': .042}
        for suffix in ('pdf', 'png'):
            fig.savefig(folder / f'{stem}.{suffix}', dpi=300, facecolor='white', **options)
    plt.close(fig)

def title(ax, letter, name):
    ax.set_title(f'{letter}) {name}', loc='left', fontweight='bold', color='black', pad=13)


def cartesian(ax, *, dimension='x'):
    ax.set_axisbelow(True)
    ax.grid(axis=dimension, color=GRID, linewidth=.7)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#aabcc9')
    ax.tick_params(axis='y', length=0, pad=5)
    ax.tick_params(axis='x', length=3, color='#8398a8')


def interval(ax, y, result, color, *, factor=1, marker='o', annotate=False):
    estimate, lo, hi = np.array([result['estimate'], *result['ci95']]) * factor
    ax.errorbar(estimate, y, xerr=[[estimate-lo], [hi-estimate]], color=color, marker=marker,
                markeredgecolor='white', markeredgewidth=.7, markersize=6.7,
                capsize=2.5, linewidth=1.55, linestyle='none', zorder=3)
    if annotate:
        ax.annotate(f'{estimate:+.2f}', (hi, y), xytext=(5, 0), textcoords='offset points',
                    fontsize=8.6, color=color, va='center', fontweight='bold')


def benchmark_plot(replay, folder):
    """Show paired changes in top-1 for the three contrasts of the pool replay."""
    settings = [replay['by_setting'][task] for task in TASKS] + [replay['pooled']]
    labels = [*TASKS.values(), 'Pooled']
    panels = [
        ('Larger pool', 'support_history-vs-support_final', '#dce9f5', NAVY, ''),
        ('Provenance on history', 'provenance_history-vs-support_history', '#f8dfd9', BRICK, '//'),
        ('Pool × provenance', 'pool-by-provenance', '#f9e9ce', '#a35d22', '..'),
    ]
    all_ci = np.array([r['paired'][key]['ci95'] for _, key, *_ in panels for r in settings])*100
    bounds = np.floor(all_ci.min())-.75, np.ceil(all_ci.max())+1.38
    side, margin = 4.85, .055
    label_gutter = 1.84
    width, height = label_gutter + 3*side + 2*margin, side + 2*margin
    fig = plt.figure(figsize=(width, height))
    axes = []
    cards = []
    y = np.arange(len(labels))
    for i, (heading, key, fill, edge, pattern) in enumerate(panels):
        left = margin + label_gutter + i*side
        card = Rectangle((left/width, margin/height), side/width, side/height,
                         transform=fig.transFigure, facecolor='white', edgecolor='#aabcc9',
                         linewidth=.95, zorder=0)
        fig.add_artist(card)
        cards.append(card)
        shared_y = {'sharey': axes[0]} if axes else {}
        ax = fig.add_axes([(left+.48)/width, (margin+.60)/height, 3.77/width, 3.77/height],
                          **shared_y)
        axes.append(ax)
        fig.text((left+.24)/width, (margin+side-.24)/height, f'{chr(97+i)}) {heading}',
                 fontsize=18, fontweight='bold', color=NAVY, va='center')
        ax.axhspan(6.56, 7.44, color='#f0f4f8', zorder=0)
        cartesian(ax, dimension='both')
        ax.set_box_aspect(1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis='both', labelsize=14, length=0)
        ax.tick_params(axis='y', labelleft=False)
        ax.axvline(0, color=MUTED, linewidth=1, zorder=2)
        paired = [r['paired'][key] for r in settings]
        value = 100*np.array([r['estimate'] for r in paired])
        low, high = (100*np.array([r['ci95'] for r in paired])).T
        ax.barh(y, value, height=.57, color=fill, edgecolor=edge, hatch=pattern,
                linewidth=1.1, zorder=2)
        ax.errorbar(value, y, xerr=[value-low, high-value], fmt='none',
                    ecolor=INK, capsize=2.6, linewidth=1.1, zorder=3)
        for j, number in enumerate(value):
            label = '0.00' if abs(number) < .005 else f'{number:+.2f}'
            positive = number >= 0
            end = high[j] if positive else low[j]
            ax.annotate(label, (end, j), xytext=(5 if positive else -5, 0),
                        textcoords='offset points', ha='left' if positive else 'right',
                        va='center', color=edge, fontweight='bold' if j==7 else 'normal', fontsize=13)
        ax.set(yticks=y, yticklabels=labels, ylim=(7.56, -.55), xlim=bounds,
               xlabel='Top-1 change (points)')
        ax.xaxis.label.set_size(14)
        ax.set_xticks([-3, 0, 3, 5])
    fig.canvas.draw()
    shared_labels = []
    for row, label in zip(y, labels, strict=True):
        pixel_y = axes[0].transData.transform((0, row))[1]
        fig_y = fig.transFigure.inverted().transform((0, pixel_y))[1]
        shared_labels.append(fig.text(
            (margin+label_gutter-.085)/width, fig_y, label, ha='right', va='center',
            fontsize=14.5, fontweight='bold' if label=='Pooled' else 'normal', color=INK,
        ))
    fig.canvas.draw()
    if any(label.get_window_extent().x0 < 0 for label in shared_labels):
        raise RuntimeError('Shared benchmark labels must fit within the figure')
    for group in (cards, axes):
        sizes = [element.get_window_extent().size for element in group]
        if any(abs(w-h) > 1 for w, h in sizes) or not np.allclose(sizes, sizes[0], atol=1):
            raise RuntimeError(f'The benchmark cards and plotting areas must be equal squares: {sizes}')
    save(fig, folder, 'fig2_benchmarks')


def control_panel(ax, labels, results):
    cartesian(ax)
    ax.axhspan(-.42, .42, color='#fff0e5', zorder=0)
    ax.axvline(0, color=MUTED, lw=.85, ls=(0, (3, 3)))
    for i, result in enumerate(results):
        point, lo, hi = result['estimate'][0], *result['ci'][0]
        tone, fill = (BRICK, PEACH) if i == 0 else (NAVY, '#d8e5f1')
        ax.barh(i, hi-lo, left=lo, height=.30, color=fill, edgecolor=tone, linewidth=1.05, zorder=2)
        ax.scatter(point, i, marker='D', s=37, facecolor=tone, edgecolor='white', linewidth=.75, zorder=3)
        ax.text(1.20, i, f'{point:.3f}', color=tone, va='center', ha='right',
                fontweight='bold', fontsize=10.4)
    ax.set(yticks=range(len(labels)), yticklabels=labels,
           ylim=(len(labels)-.44, -.56), xlim=(-.07, 1.25), xlabel='Origin coefficient (log odds)')
    ax.set_xticks([0, .25, .50, .75])
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))
    ax.get_yticklabels()[0].set_fontweight('bold')


def ensemble_panel(ax, results):
    cartesian(ax, dimension='y')
    ax.axhline(0, color=MUTED, lw=.85)
    styles = (
        (NAVY, NAVY, ''),
        (SKY, BLUE, '//'),
        (BRICK, BRICK, ''),
        (PEACH, ORANGE, '//'),
        (PALE_BLUE, NAVY, '..'),
    )
    for i, (key, (fill, edge, pattern)) in enumerate(zip(ROSTERS, styles, strict=True)):
        point, lo, hi = results[key]['estimate'][0], *results[key]['ci'][0]
        ax.bar(i, point, width=.61, facecolor=fill, edgecolor=edge,
               hatch=pattern, linewidth=1.45, zorder=2)
        whisker_style = (0, (2.2, 1.7)) if lo <= 0 <= hi else '-'
        ax.vlines(i, lo, hi, color=INK, linewidth=1.4, linestyles=whisker_style, zorder=3)
        ax.hlines([lo, hi], i-.085, i+.085, color=INK, linewidth=1.4, zorder=3)
        ax.annotate(f'{point:.3f}', (i, hi), xytext=(0, 5), textcoords='offset points',
                    ha='center', va='bottom', color=edge, fontsize=10.1, fontweight='bold')
    ax.set(xticks=range(len(ROSTERS)), xticklabels=['Original', '7B', 'Mixed', 'Strong', 'Five\nagents'],
           ylim=(-.10, 1.46), xlim=(-.49, 4.49), yticks=[0, .4, .8, 1.2],
           ylabel='Origin coefficient (log odds)')
    ax.tick_params(axis='x', length=0, pad=6, labelsize=9.6)


@mpl.rc_context({'font.size': 13, 'axes.titlesize': 15, 'axes.labelsize': 13,
                 'xtick.labelsize': 12, 'ytick.labelsize': 12})
def provenance_plot(association, folder):
    fig = plt.figure(figsize=(12.25, 4.2), layout='constrained')
    gs = fig.add_gridspec(1, 3, width_ratios=(1.02, 1.23, 1.02))
    ax = fig.add_subplot(gs[0, 0])
    cells = association['matched_support_table']
    support = sorted({c['support'] for c in cells})
    origins = sorted({c['origins'] for c in cells})
    matrix = np.full((len(support), len(origins)), np.nan)
    palette = LinearSegmentedColormap.from_list('reliability', ['#fff4e9', PEACH, BRICK, DARK_BRICK])
    palette.set_bad('#eef2f5')
    for cell in cells:
        if cell['n'] < 25:
            continue
        i, j = support.index(cell['support']), origins.index(cell['origins'])
        matrix[i, j] = cell['rate']
        ax.text(j, i, f"{cell['rate']:.0%}", ha='center', va='center', fontsize=10,
                color='white' if cell['rate'] >= .51 else INK, fontweight='bold')
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap=palette, aspect='auto')
    ax.set_xticks(range(len(origins)), origins)
    ax.set_yticks(range(len(support)), support, fontsize=10.5)
    ax.set_xticks(np.arange(-.5, len(origins)), minor=True)
    ax.set_yticks(np.arange(-.5, len(support)), minor=True)
    ax.grid(which='minor', color='white', linewidth=.85)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set(xlabel='Round-zero supporters', ylabel='Cumulative votes')
    title(ax, 'a', 'Correctness')
    cbar = fig.colorbar(im, ax=ax, pad=.022, fraction=.048, ticks=[0, .5, 1], format=PercentFormatter(1))
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)

    models = association['models']
    specifications = [
        ('Pooled', 'matched'), ('Question effects', 'within_question_fixed_effects'),
        ('Task + roster', 'benchmark_and_roster_fixed_effects'), ('Agent slot', 'agent_slot_adjusted'),
        ('Debate horizon', 'realized_horizon'), ('Final support', 'matched_final_support'),
        ('Round-zero only', 'present_round_zero_only'),
    ]
    ax = fig.add_subplot(gs[0, 1])
    control_panel(ax, [label for label, _ in specifications], [models[key] for _, key in specifications])
    title(ax, 'b', 'Statistical controls')
    ax = fig.add_subplot(gs[0, 2])
    ensemble_panel(ax, association['origin_by_roster'])
    title(ax, 'c', 'By ensemble')
    save(fig, folder, 'fig4_matched_support', paper_scale=1.09)


def ranking_plot(by_split, folder):
    benchmark = by_split['Benchmark']
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.15), layout='constrained',
                             gridspec_kw={'width_ratios': (1.32, 1.50, .94)})
    baseline_names = {
        'pier_timing': 'Round counts', 'trajectory_logistic': 'Traj. logistic',
        'trajectory_boost': 'Traj. boosting', 'competence_weighted_trajectory': 'Weighted votes',
    }
    ax = axes[0]
    labels = ['Logistic', 'Boosting', 'Weighted']
    keys = ('trajectory_logistic', 'trajectory_boost', 'competence_weighted_trajectory')
    settings = [benchmark['by_setting'][task] for task in TASKS]
    pooled = [benchmark['pier_accuracy_contrasts'][k]['estimate'] for k in keys]
    gains = 100 * np.array([[r['pier'] - r[k] for k in keys] for r in settings] + [pooled])
    bound = max(2., np.max(np.abs(gains)))
    diverging = LinearSegmentedColormap.from_list('gains', [BRICK, '#f7f2e9', NAVY])
    ax.imshow(gains, cmap=diverging, norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), aspect='auto')
    for (i, j), gain in np.ndenumerate(gains):
        ax.text(j, i, ('0.0' if abs(gain) < .05 else f'{gain:+.1f}'), ha='center', va='center', fontsize=9, fontweight='bold',
                color='white' if abs(gain) > .57*bound else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=22, ha='right')
    ax.set_yticks(range(len(gains)), [*TASKS.values(), 'Pooled'])
    ax.axhline(len(gains)-1.5, lw=2, color='white')
    ax.set_xticks(np.arange(len(labels)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(gains)+1)-.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=.75)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_xlabel('VORSA top-1 gain (points)')
    title(ax, 'a', 'Accuracy by benchmark')

    ax = axes[1]
    cartesian(ax)
    ax.axvline(0, color=MUTED, lw=.9, ls=(0, (3, 3)))
    methods = [('pier_timing', -.19, TEAL, 'o'), ('trajectory_logistic', 0, NAVY, 's'),
               ('competence_weighted_trajectory', .19, GOLD, 'D')]
    for i, report in enumerate(by_split.values()):
        for key, offset, color, marker in methods:
            interval(ax, i+offset, report['pier_matched_contrasts'][key], color, factor=100, marker=marker)
    interval(ax, 3.32, benchmark['pier_assignment_contrast'], BRICK, factor=100, annotate=True)
    ax.axhline(2.67, color=GRID, lw=.9)
    ax.set(yticks=[0, 1, 2, 3.32],
           yticklabels=['Benchmark', 'Question', 'Roster + question', 'Same count path'],
           ylim=(3.83, -.55), xlim=(-5.6, 25), xlabel='VORSA concordance gain (points)')
    ax.set_xticks([0, 5, 10, 15, 20])
    title(ax, 'b', 'Ranking across holdouts')
    ax.legend(handles=[Line2D([], [], linestyle='', marker=marker, color=color, label=baseline_names[key])
                       for key, _, color, marker in methods], loc='upper center',
              bbox_to_anchor=(.49, -.19), ncol=3, frameon=False, fontsize=7.5,
              handlelength=1, columnspacing=.7)

    ax = axes[2]
    labels = {'support': 'Support', 'pier_timing': 'Counts', 'trajectory_logistic': 'Logistic',
              'trajectory_boost': 'Boosting', 'competence_weighted_trajectory': 'Weighted', 'pier': 'VORSA'}
    keys = ('brier', 'log_loss')
    values = np.array([[benchmark['models'][model][key] for key in keys] for model in labels])
    relative = (values-values.min(axis=0)) / np.ptp(values, axis=0)
    palette = LinearSegmentedColormap.from_list('loss', ['#d1e5e6', '#f8f6f1', PEACH])
    ax.imshow(relative, cmap=palette, vmin=0, vmax=1, aspect='auto')
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f'{value:.4f}', ha='center', va='center', fontsize=10,
                color=NAVY if relative[i, j] == 0 else INK,
                fontweight='bold' if relative[i, j] == 0 else 'normal')
    i = list(labels).index('pier')
    ax.add_patch(Rectangle((-.5, i-.5), 2, 1, fill=False, edgecolor=BRICK, linewidth=1.8, zorder=5))
    ax.set(xticks=[0, 1], xticklabels=['Brier', 'Log loss'],
           yticks=range(len(labels)), yticklabels=list(labels.values()))
    ax.set_xticks([-.5, .5, 1.5], minor=True)
    ax.set_yticks(np.arange(len(labels)+1)-.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('Lower is better')
    title(ax, 'c', 'Probability scores')
    save(fig, folder, 'fig5_pier_performance')


def trajectory_data(debates):
    transitions = Counter()
    losses = defaultdict(Counter)
    openings = defaultdict(Counter)
    for debate in debates:
        buckets = debate['buckets']
        gold = {row[a] for row, labels in zip(buckets, debate['labels'], strict=True)
                for a in row if labels[a] and row[a] is not None}
        votes = [sum(answer in gold for answer in round_.values()) for round_ in buckets]
        initial, revision, final = (votes[i] > 0 for i in (0, 1, -1))
        extinct = bool(any(votes) and not final)
        status = 'Final' if final else 'Lost' if extinct else 'Never'
        transitions[initial, revision, status] += 1
        if extinct:
            losses[debate['bench']]['Initially present' if initial else 'Appeared later'] += 1
        if initial:
            row = openings[len(debate['agents']), votes[0]]
            row['initial'] += 1
            row['extinct'] += extinct
    return transitions, losses, openings


def ribbon(ax, x0, x1, y0, y1, height, color):
    dx = (x1-x0)*.46
    points = [(x0, y0), (x0+dx, y0), (x1-dx, y1), (x1, y1), (x1, y1+height),
              (x1-dx, y1+height), (x0+dx, y0+height), (x0, y0+height), (x0, y0)]
    codes = [MplPath.MOVETO, *[MplPath.CURVE4]*3, MplPath.LINETO,
             *[MplPath.CURVE4]*3, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(points, codes), fc=color, ec='white', lw=.42, alpha=.78))


def transition_panel(ax, transitions):
    stage_order = (
        (True, False), (True, False), ('Final', 'Lost', 'Never'),
    )
    palette = {'Final': SKY, 'Lost': PEACH, 'Never': '#e1e8ef'}
    node = {True: NAVY, False: '#9babb9', 'Final': NAVY, 'Lost': BRICK, 'Never': '#9babb9'}
    xs = [0., 1., 2.]
    width = .065
    scale = .84 / sum(transitions.values())
    spans = {}
    for stage, categories in enumerate(stage_order):
        top = 1.
        for status in categories:
            flows = [k for k in transitions if k[stage] == status]
            flows.sort(key=lambda k: tuple(stage_order[j].index(k[j]) for j in (0, 1, 2) if j != stage))
            end = top
            for path in flows:
                height = transitions[path]*scale
                spans[stage, path] = end-height
                end -= height
            ax.add_patch(Rectangle((xs[stage]-width/2, end), width, top-end,
                                   fc=node[status], ec='none', zorder=4))
            total = sum(transitions[k] for k in flows)
            if stage == 2:
                ax.text(xs[stage]+.07, (end+top)/2, f'{total:,}', va='center', color=node[status],
                        fontweight='bold', fontsize=8.5)
            top = end-.043
    for path, n in transitions.items():
        for stage in (0, 1):
            ribbon(ax, xs[stage]+width/2, xs[stage+1]-width/2, spans[stage, path],
                   spans[stage+1, path], n*scale, palette[path[-1]])
    ax.set(xlim=(-.11, 2.38), ylim=(.035, 1.025), xticks=xs,
           xticklabels=['Round 0', 'Round 1', 'Outcome'], yticks=[])
    ax.tick_params(axis='x', length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles=[Patch(facecolor=palette[k], label=label) for k, label in
                       [('Final', 'Final'), ('Lost', 'Lost'), ('Never', 'Never seen')]],
              loc='upper center', bbox_to_anchor=(.5, -.13), frameon=False,
              fontsize=8.2, ncol=3, handlelength=1.0)
    title(ax, 'a', 'Routes through debate')


def trajectory_plot(transitions, losses, openings, folder):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.05), layout='constrained',
                             gridspec_kw={'width_ratios': (1.38, 1.13, 1.18)})
    transition_panel(axes[0], transitions)
    ax = axes[1]
    early = np.array([losses[t]['Initially present'] for t in TASKS])
    late = np.array([losses[t]['Appeared later'] for t in TASKS])
    y = np.arange(len(TASKS))
    cartesian(ax)
    ax.barh(y, early, color=BRICK, height=.60)
    ax.barh(y, late, left=early, color=PEACH, edgecolor=ORANGE, hatch='//', linewidth=.6, height=.60)
    for i, total in enumerate(early+late):
        ax.annotate(f'{total}', (total, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
    ax.set(yticks=y, yticklabels=list(TASKS.values()), ylim=(len(y)-.48, -.55),
           xlim=(0, 1.15*max(early+late)), xlabel='Extinction events')
    ax.legend(handles=[Patch(fc=BRICK, label='Present at round 0'),
                       Patch(fc=PEACH, ec=ORANGE, hatch='//', label='First appeared later')],
              loc='upper center', bbox_to_anchor=(.51, -.168), ncol=1,
              frameon=False, fontsize=8, handlelength=1.15)
    title(ax, 'b', 'When lost answers appeared')

    ax = axes[2]
    slots = (3, 5)
    columns = range(1, 6)
    values = np.full((len(slots), len(columns)), np.nan)
    for i, n in enumerate(slots):
        for j, votes in enumerate(columns):
            row = openings[n, votes]
            if row['initial']:
                values[i, j] = row['extinct']/row['initial']
    palette = LinearSegmentedColormap.from_list('extinction', ['#fff2e5', PEACH, BRICK])
    palette.set_bad(ICE)
    vmax = max(.25, np.nanmax(values))
    heat = ax.imshow(values, cmap=palette, vmin=0, vmax=vmax, aspect='auto')
    for (i, j), rate in np.ndenumerate(values):
        if np.isfinite(rate):
            n = openings[slots[i], columns[j]]['initial']
            ax.text(j, i-.09, f'{rate:.1%}', ha='center', va='center', fontweight='bold',
                    color='white' if rate > .66*vmax else INK, fontsize=9)
            ax.text(j, i+.11, f'{n:,}', ha='center', va='center',
                    color='white' if rate > .66*vmax else MUTED, fontsize=8)
    ax.set(xticks=range(5), xticklabels=columns, yticks=[0, 1], yticklabels=['3 agents', '5 agents'],
           xlabel='Correct votes at round 0')
    ax.set_xticks(np.arange(6)-.5, minor=True)
    ax.set_yticks(np.arange(3)-.5, minor=True)
    ax.grid(which='minor', color='white', lw=1)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(heat, ax=ax, pad=.025, fraction=.042, shrink=.8,
                        ticks=[0, .10, .20, .30], format=PercentFormatter(1))
    cbar.outline.set_visible(False)
    title(ax, 'c', 'Loss at each opening vote count')
    save(fig, folder, 'fig6_debate_trajectories', paper_scale=1.12)


def vote_count_data(debates):
    from experiments.e33_provenance_audit import candidate_rows

    counts = {roster: Counter() for roster in ROSTERS}
    pooled = Counter()
    for row in candidate_rows(debates):
        coordinates = row['n_support'], row['n_independent']
        counts[debates[row['di']]['config']][coordinates] += 1
        pooled[coordinates] += 1
    return {**counts, 'Pooled': pooled}


def vote_count_plot(counts, folder):
    fig = plt.figure(figsize=(11.3, 6.15))
    grid = fig.add_gridspec(2, 3, left=.003, right=.996, bottom=.073, top=.948,
                           wspace=.015, hspace=.062)
    names = {**ROSTERS, 'Pooled': 'Pooled'}
    # Fixed, distinct colors identify the integer origin count across every panel.
    colors = (NAVY, BRICK, ORANGE, BLUE, DARK_BRICK, PEACH)
    max_share = max(max(frequencies.values()) / frequencies.total()
                    for frequencies in counts.values())
    ceiling = float(np.ceil(max_share / .05) * .05)
    tick_values = np.arange(0, ceiling + 1e-8, .10)
    for i, (key, label) in enumerate(names.items()):
        ax = fig.add_subplot(grid[i//3, i%3], projection='3d')
        coordinates = sorted(counts[key])
        votes, origin = np.array(coordinates).T
        n = counts[key].total()
        heights = np.array([counts[key][cell] for cell in coordinates]) / n
        ax.bar3d(votes-.31, origin-.30, np.zeros_like(heights), .70, .68, heights,
                 color=[colors[j] for j in origin], edgecolor='white', linewidth=.28, shade=True)
        ax.set(xlim=(.4, 15.65), ylim=(-.45, 5.48), zlim=(0, ceiling*1.02),
               xticks=[1, 3, 6, 9, 12, 15], yticks=[0, 1, 2, 3, 4, 5], zticks=tick_values)
        ax.zaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_box_aspect((1.32, .85, .68), zoom=1.18)
        ax.set_proj_type('ortho')
        ax.view_init(elev=26, azim=-65)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor('#f7fafb')
            axis.pane.set_edgecolor(GRID)
            axis.set_tick_params(labelsize=9.4, pad=0)
        area = grid[i//3, i%3].get_position(fig)
        fig.text(area.x0+.009, area.y1+.012, f'{chr(97+i)}) {label}', color='black',
                 fontweight='bold', fontsize=14, ha='left', va='center')
        fig.text(area.x1-.014, area.y1+.012, f'n = {n:,}', color=BRICK if key == 'Pooled' else MUTED,
                 fontweight='bold', fontsize=10, ha='right', va='center')
    fig.text(.055, .038, 'Cumulative votes', fontsize=11, color='black', va='center')
    legend_items = [Patch(facecolor=color, label=str(i)) for i, color in enumerate(colors)]
    fig.legend(handles=[Line2D([], [], linestyle='None', label='Round-zero votes'), *legend_items],
               ncol=7, loc='lower center', bbox_to_anchor=(.61, .013), frameon=False,
               handlelength=1.30, columnspacing=1.26, handletextpad=.4, fontsize=10.5)
    save(fig, folder, 'fig3_vote_distribution_3d', paper_scale=1.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--ranking', type=Path, required=True)
    parser.add_argument('--question', type=Path)
    parser.add_argument('--joint', type=Path)
    parser.add_argument('--out', type=Path, default=Path('figures'))
    args = parser.parse_args()
    diagnostic = json.loads(args.diagnostics.read_text())
    reports = {
        'Benchmark': (args.ranking, 'leave_benchmark_out'),
        'Question': (args.question or args.ranking, 'suite_question_folds'),
        'Roster + question': (args.joint or args.ranking, 'leave_ensemble_and_question_out'),
    }
    if set(diagnostic['paired_replay']['by_setting']) != set(TASKS) or diagnostic['debates'] != 8420:
        parser.error('This figure set requires the seven-benchmark archive')
    by_split = {}
    for split, (path, key) in reports.items():
        report = json.loads(path.read_text())
        sizes = ('policy', 'debates', 'candidates', 'cell_sizes')
        if any(report[k] != diagnostic[k] for k in sizes):
            parser.error(f'{split} report must use the same archive and scoring policy as diagnostics')
        if key not in report:
            parser.error(f'{split} report lacks {key}. Supply the matching report file.')
        by_split[split] = report[key]
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 9.4, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42})
    benchmark_plot(diagnostic['paired_replay'], args.out)
    provenance_plot(diagnostic['associations'], args.out)
    ranking_plot(by_split, args.out)
    from experiments.e37_eaai_suite import suite

    debates = suite(diagnostic['policy'])
    transitions, losses, openings = trajectory_data(debates)
    pooled = diagnostic['paired_replay']['pooled']
    assert sum(transitions.values()) == diagnostic['debates']
    assert sum(v for k, v in transitions.items() if k[-1] == 'Lost') == pooled['lost_correct']
    assert sum(v for k, v in transitions.items() if k[-1] == 'Final') == round(
        pooled['accuracy']['final_recall']*diagnostic['debates'])
    trajectory_plot(transitions, losses, openings, args.out)
    from scripts.plot_results_overviews import six_surfaces, vote_cells

    counts, correct, matched = vote_cells(debates, diagnostic['candidates'])
    expected = {(cell['support'], cell['origins']): cell['n']
                for cell in diagnostic['associations']['matched_support_table']}
    if counts['Pooled'] != expected:
        raise ValueError('The pooled 3D counts must match the matched-support report')
    six_surfaces(counts, correct, args.out, matched_gaps=matched,
                 stem='fig3_vote_distribution_3d')


if __name__ == '__main__':
    main()
