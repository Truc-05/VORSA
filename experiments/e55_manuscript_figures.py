"""Build the composite framework, VORSA comparison, and incident review figures."""
from io import BytesIO
from itertools import product
from pathlib import Path

import pymupdf as fitz
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

from experiments.e34_collective_reliability import read_json
from scripts.plot_eaai_results import TASKS, save
from scripts.paper_palette import (
    ARIAL_MATH, BLUE, BRICK, NAVY, NEUTRAL, ORANGE, PALE_BLUE, PEACH, format_paper_text,
)

FIGURES = Path('figures')
RCA = Path('results/rcaeval/re2-incomplete/review-triage')
INK = '#202631'
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'font.size': 10})


def export(fig, name, above=None, *, tight=False, paper_scale=None):
    stream = BytesIO()
    with mpl.rc_context(ARIAL_MATH if paper_scale else {}):
        if paper_scale:
            format_paper_text(fig, paper_scale)
        fig.savefig(stream, format='pdf', facecolor='white',
                    bbox_inches='tight' if tight else None, pad_inches=.035)
    plt.close(fig)
    with fitz.open(stream=stream.getvalue(), filetype='pdf') as panel, fitz.open() as doc:
        width = panel[0].rect.width
        height = panel[0].rect.height
        if above:
            with fitz.open(FIGURES / (above + '.pdf')) as top:
                frame = top[0].rect
                offset = frame.height
                height *= frame.width / width
                width = frame.width
                page = doc.new_page(width=width, height=offset + height)
                page.show_pdf_page(fitz.Rect(0, 0, width, offset), top, 0)
        else:
            offset = 0
            page = doc.new_page(width=width, height=height)
        page.show_pdf_page(fitz.Rect(0, offset, width, offset + height), panel, 0)
        doc.save(FIGURES / (name + '.pdf'))
        page.get_pixmap(dpi=300, alpha=False).save(FIGURES / (name + '.png'))


def strip(title, height=1.05):
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes([.027, .05, .946, .9])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((.002, .02), .996, .96, boxstyle='round,pad=.002,rounding_size=.021',
                                facecolor='#eff4f7', edgecolor='#aec0cc', lw=.8))
    ax.text(.022, .77, title, weight='bold', fontsize=10, va='center', color=NAVY)
    return fig, ax


def framework():
    fig, ax = strip('Same vote count in each round', 1.40)
    for x, label in zip((.21, .34, .47), ('Round 0', 'Round 1', 'Round 2')):
        ax.text(x, .58, label, ha='center', fontsize=9)
    for row, sequence, color in [('A', (1, 1, 1), NAVY), ('B', (2, 3, 2), BRICK)]:
        y = .37 if row == 'A' else .15
        ax.text(.07, y, row, ha='center', va='center', weight='bold', color=color)
        ax.plot((.21, .34, .47), (y, y, y), lw=1, color=color, alpha=.65)
        for x, slot in zip((.21, .34, .47), sequence):
            ax.text(x, y, f'Agent {slot}', ha='center', va='center', color='white', fontsize=8,
                    bbox={'boxstyle': 'round,pad=.24', 'fc': color, 'ec': color})
    ax.text(.56, .37, 'A retains its supporter', color=NAVY, va='center', weight='bold')
    ax.text(.56, .15, 'B changes supporters', color=BRICK, va='center', weight='bold')
    ax.text(.82, .58, 'VORSA score', weight='bold', color=NAVY, fontsize=9)
    ax.text(.82, .28, 'Support magnitude\n+ vote timing\n+ supporter assignments', va='center', fontsize=9)
    export(fig, 'fig1_framework', 'fig2_workflow')


def ranking():
    reports = Path('results/tables')
    splits = {
        'Benchmark': ('benchmark', 'leave_benchmark_out'),
        'Question': ('question', 'suite_question_folds'),
        'Roster + question': ('joint', 'leave_ensemble_and_question_out'),
    }
    by_split = {label: read_json(reports / f'e37_archive_{file}.json')[key]
                for label, (file, key) in splits.items()}
    benchmark = by_split['Benchmark']
    keys = ('trajectory_logistic', 'trajectory_boost', 'competence_weighted_trajectory')
    gains = [[benchmark['by_setting'][task]['pier'] - benchmark['by_setting'][task][key]
              for key in keys] for task in TASKS]
    gains.append([benchmark['pier_accuracy_contrasts'][key]['estimate'] for key in keys])
    gains = 100 * np.array(gains)

    # Set type at the final column width so it does not shrink at inclusion time.
    fig = plt.figure(figsize=(3.41, 2.47))
    heatmap = fig.add_axes((.276, .232, .255, .595))
    forest = fig.add_axes((.555, .232, .428, .595))
    for x, title in ((.012, 'a) VORSA by task'), (.555, 'b) Ranking by holdout')):
        fig.text(x, .962, title, color='black', fontsize=9.2, weight='bold', va='top')

    palette = LinearSegmentedColormap.from_list('gain', [BRICK, NEUTRAL, NAVY])
    bound = max(2., np.max(np.abs(gains)))
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    heatmap.imshow(gains, cmap=palette, norm=norm, aspect='auto')
    for (row, col), value in np.ndenumerate(gains):
        label = '0.0' if abs(value) < .05 else f'{value:+.1f}'
        r, g, b, _ = palette(norm(value))
        brightness = .2126*r + .7152*g + .0722*b
        heatmap.text(col, row, label.replace('-', '−'), ha='center', va='center',
                     fontsize=7.7, weight='bold', color='white' if brightness < .51 else INK)
    heatmap.set_xticks(range(3), ('Log.', 'Boost', 'Wt.'))
    heatmap.xaxis.tick_top()
    heatmap.set_yticks(range(len(gains)), [*TASKS.values(), 'Pooled'])
    heatmap.axhline(6.5, color=NAVY, linewidth=.8)
    heatmap.set_xticks(np.arange(4) - .5, minor=True)
    heatmap.set_yticks(np.arange(len(gains) + 1) - .5, minor=True)
    heatmap.grid(which='minor', color='white', linewidth=.6)
    heatmap.tick_params(which='both', length=0, labelsize=7.7, pad=2.5)
    heatmap.get_yticklabels()[-1].set_fontweight('bold')
    heatmap.set_xlabel('Top-1 change (pp)', fontsize=7.9)
    heatmap.xaxis.set_label_coords(.38, -.13)
    heatmap.spines[['left', 'bottom']].set_visible(False)

    methods = (
        ('pier_timing', 'Round counts', BLUE, 'o'),
        ('trajectory_logistic', 'Traj. logistic', NAVY, 's'),
        ('competence_weighted_trajectory', 'Weighted votes', ORANGE, 'D'),
    )
    forest.set(xlim=(-5.2, 24.4), ylim=(5.85, -.25), yticks=[])
    forest.set_xticks([-5, 0, 5, 10, 15, 20])
    forest.set_axisbelow(True)
    forest.grid(axis='x', color='#e1e9ef', linewidth=.55)
    forest.axhspan(4.43, 5.85, color='#fbefea', zorder=0)
    forest.axvline(0, color='#52677a', linewidth=.65, linestyle=(0, (3, 2)))
    forest.spines['left'].set_visible(False)
    forest.spines['bottom'].set_color('#a1b1bd')
    forest.tick_params(axis='x', labelsize=7.6, length=2, pad=2)
    forest.set_xlabel('Concordance change (pp)', fontsize=7.9, labelpad=2)

    def draw_interval(row, result, color, marker):
        point, low, high = 100 * np.array([result['estimate'], *result['ci95']])
        forest.errorbar(point, row, xerr=[[point-low], [high-point]], fmt=marker,
                        markersize=3.8, markeredgecolor='white', markeredgewidth=.4,
                        color=color, linewidth=.85, capsize=1.6, zorder=3)

    for row, (label, report) in zip((.78, 2.25, 3.72), by_split.items(), strict=True):
        forest.text(-4.9, row-.56, label, va='center', fontsize=7.7, weight='bold', color=INK,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .6})
        for offset, (key, _, color, marker) in zip((-.22, 0, .22), methods, strict=True):
            draw_interval(row+offset, report['pier_matched_contrasts'][key], color, marker)
    assignment = benchmark['pier_assignment_contrast']
    forest.text(-4.9, 4.81, 'Same count path', va='center', fontsize=7.7, weight='bold', color=INK,
                bbox={'facecolor': '#fbefea', 'edgecolor': 'none', 'pad': .6})
    forest.text(23.8, 4.81, f"{100*assignment['estimate']:+.2f}", ha='right', va='center',
                fontsize=8.1, weight='bold', color=BRICK,
                bbox={'facecolor': '#fbefea', 'edgecolor': 'none', 'pad': .6})
    draw_interval(5.4, assignment, BRICK, 'o')
    fig.legend(handles=[Line2D([], [], linestyle='none', marker=marker, markersize=4.4,
                               color=color, label=label) for _, label, color, marker in methods],
               loc='lower center', bbox_to_anchor=(.5, .015), ncol=3, frameon=False,
               fontsize=7.7, handlelength=.8, handletextpad=.3, columnspacing=.9)
    save(fig, FIGURES, 'fig4_pier_comparison', paper_scale=1.09)


def engineering():
    re2 = read_json(RCA / 'selective-replay.json')
    re3 = read_json(Path('results/rcaeval/re3-external/transfer/selective-external.json'))
    random_gates = read_json(Path('results/tables/e58_random_gate_replay.json'))['cohorts']
    cohorts = ((re2, random_gates['RE2'], NAVY, ''), (re3, random_gates['RE3'], BRICK, '///'))
    policies = ('telemetry', 'telemetry_disagreement', 'telemetry_disagreement_pier',
                'selective_votes', 'selective_pier', 'matched_budget_random_pier')
    labels = ('Telemetry', 'Full votes', 'Full VORSA', 'Selective\nvotes',
              'Selective VORSA', 'Random gate\n+ VORSA')
    pos = list(range(len(policies)))
    fig = plt.figure(figsize=(9.6, 2.83))
    axes = [
        fig.add_axes((.150, .262, .255, .652)),
        fig.add_axes((.422, .262, .213, .652)),
        fig.add_axes((.747, .265, .250, .649)),
    ]
    for ax, metric, title, xmax, label_columns in (
        (axes[0], 'wrong_left_unreviewed', 'a) Errors outside review', 60, (48, 57.5)),
        (axes[1], 'simulated_model_calls', 'b) Scheduled model calls', 1840, (1400, 1765)),
    ):
        for j, (report, random_gate, color, pattern) in enumerate(cohorts):
            offset = (j - .5) * .35
            fill = color if not pattern else PEACH
            for i, policy in enumerate(policies):
                value = report['results'][policy][metric]
                display = f'{value:,}'
                if policy == 'matched_budget_random_pier' and metric == 'wrong_left_unreviewed':
                    value = random_gate['errors'] - random_gate['random_errors_captured_mean']
                    display = f'{value:.1f}'
                row = i + offset
                if value:
                    ax.barh(row, value, height=.33, facecolor=fill, edgecolor=color,
                            hatch=pattern, lw=.8)
                ax.text(label_columns[j], i, display, ha='center', va='center',
                        fontsize=9.6, color=color,
                        weight='bold' if policy == 'selective_pier' else 'normal')
        ax.set(xlim=(0, xmax), ylim=(5.58, -.58), yticks=pos, xticks=[])
        ax.set_yticklabels(labels if metric == 'wrong_left_unreviewed' else [], linespacing=1.0)
        ax.set_title(title, loc='left', fontsize=11.5, weight='bold', color='black', pad=6)
        ax.tick_params(axis='y', length=0, labelsize=9.8, pad=6)
        ax.spines[['left', 'bottom']].set_visible(False)
    effects = axes[2]
    contrasts = ('telemetry', 'selective_votes', 'telemetry_disagreement_pier')
    effects.axvline(0, color='#516779', lw=.9, zorder=2)
    for i in range(len(contrasts)):
        effects.axhline(i, color='#e7edf2', lw=.7, zorder=0)
    effects.grid(axis='x', color='#e7edf2', lw=.7)
    effects.set_axisbelow(True)
    for j, (report, _, color, pattern) in enumerate(cohorts):
        fill = PALE_BLUE if not pattern else PEACH
        for i, key in enumerate(contrasts):
            estimate = report['selective_pier_minus_comparator'][key]
            point = estimate['fewer_per_100_incidents']
            lo, hi = estimate['ci95_per_100_incidents']
            row = i + (j - .5) * .35
            effects.barh(row, point, height=.27, color=fill, edgecolor=color,
                         hatch=pattern, linewidth=.95, zorder=3)
            effects.errorbar(point, row, xerr=[[point - lo], [hi - point]],
                             fmt='none', ecolor='#344356', elinewidth=.9,
                             capsize=2.1, capthick=.8, zorder=4)
            label = f'{point:+.2f}' if point else '0.00'
            x = hi + .20 if point >= 0 else lo - .20
            effects.text(x, row, label, ha='left' if point >= 0 else 'right',
                         va='center', color=color, fontsize=9.5)
    effects.set(ylim=(2.54, -.54), xlim=(-4.5, 10.6), xticks=[-4, 0, 4, 8])
    effects.set_yticks(range(3), ['Telemetry', 'Selective\nvotes', 'Full VORSA'], linespacing=1.0)
    effects.tick_params(axis='y', length=0, labelsize=9.8, pad=3)
    effects.tick_params(axis='x', length=3, labelsize=9.7, pad=2, color='#516779')
    for spine in effects.spines.values():
        spine.set_visible(True)
        spine.set_color('#c6d3de')
        spine.set_linewidth(.65)
    effects.set_title('c) Selective VORSA vs. comparator', loc='left', fontsize=11.5, weight='bold', color='black', pad=6)
    effects.set_xlabel('Fewer errors per 100 incidents', fontsize=9.8, labelpad=3)
    fig.legend([Patch(facecolor=NAVY, edgecolor=NAVY), Patch(facecolor=PEACH, edgecolor=BRICK, hatch='///')],
               ['RE2   132 incidents · 26 review slots', 'RE3   60 incidents · 12 review slots'],
               loc='lower center', bbox_to_anchor=(.55, .007), ncol=2, frameon=False,
               fontsize=9.7, columnspacing=1.3, handletextpad=.5, borderaxespad=0)
    export(fig, 'fig5_incident_review', tight=True, paper_scale=1.10)


def supporter_assignments():
    """Draw the two illustrative trajectories from the methodology."""
    votes = (
        ('A', (0, 0, 0), NAVY, '#edf4f8', 'o'),
        ('B', (1, 2, 1), BRICK, '#fbefea', 's'),
    )
    fig = plt.figure(figsize=(9.6, 2.74))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 960), ylim=(0, 274))
    ax.set_axis_off()
    grid, muted = '#dfe6eb', '#4d5967'

    for x, name in ((17, 'Supporter trajectories'), (395, 'Vote summaries'), (624, 'VORSA evidence')):
        ax.text(x, 251, name, fontsize=13, fontweight='bold', va='center', color=INK)
    for x0, x1, color in ((17, 356, NAVY), (395, 589, muted), (624, 943, BRICK)):
        ax.hlines(233, x0, x1, color=color, linewidth=2)
    for x in (375, 605):
        ax.vlines(x, 20, 219, color=grid, linewidth=.8)

    rows = np.array([161, 127, 93])
    for x0, (name, path, color, pale, marker) in zip((86, 230), votes, strict=True):
        rounds = x0 + np.arange(3) * 39
        ax.text(rounds[1], 214, f'Candidate {name}', fontsize=11, weight='bold',
                color=color, ha='center', va='center')
        for t, x in enumerate(rounds):
            ax.text(x, 187, f'R{t}', fontsize=9.5, ha='center', va='center', color=muted)
            for i, y in enumerate(rows):
                ax.add_patch(FancyBboxPatch((x - 15, y - 13), 30, 26,
                                           boxstyle='round,pad=0,rounding_size=3',
                                           facecolor=pale if i == path[t] else '#f7f9fb',
                                           edgecolor=color if i == path[t] else grid,
                                           linewidth=1.1 if i == path[t] else .65))
                if i != path[t]:
                    ax.text(x, y, '0', fontsize=9, ha='center', va='center', color=muted)
        ax.plot(rounds, rows[list(path)], color=color, linewidth=1.25, zorder=2,
                linestyle='-' if name == 'A' else (0, (3, 2)), solid_capstyle='round')
        ax.scatter(rounds, rows[list(path)], c=color, marker=marker, s=144,
                   edgecolors='white', linewidth=.75, zorder=3)
        for t, x in enumerate(rounds):
            ax.text(x, rows[path[t]], '1', fontsize=8.5, color='white', ha='center', va='center', zorder=4)
        retained = tuple(int(left == right) for left, right in zip(path, path[1:]))
        ax.text(rounds[1], 56, rf'$(K_1,K_2) = {retained}$', fontsize=11, ha='center', color=color)
    for i, y in enumerate(rows, start=1):
        ax.text(18, y, f'Agent {i}', fontsize=9.5, va='center')
    ax.text(17, 24, r'$K_t$ counts supporters retained from round $t-1$.',
            fontsize=9.6, va='center', color=muted)

    for y, label, equation in (
        (141, 'Round-count sequence', r'$U_A = U_B = (1,1,1)$'),
        (73, 'Vote total', r'$S_A = S_B = 3$'),
    ):
        ax.add_patch(FancyBboxPatch((395, y), 194, 48, boxstyle='round,pad=0,rounding_size=4',
                                   facecolor='#f1f5f8', edgecolor=grid, linewidth=.8))
        ax.text(407, y + 34, label, fontsize=10, va='center', color=muted)
        ax.text(407, y + 14, equation, fontsize=13, va='center', color=INK)
    ax.annotate('', xy=(492, 123), xytext=(492, 139),
                arrowprops={'arrowstyle': '-|>', 'color': muted, 'lw': .9})
    ax.text(395, 43, 'Round counts alone give a tie.', fontsize=9.7,
            weight='bold', va='center', color=NAVY)

    for y, name, equation, status in (
        (196, 'Support magnitude', r'$\ell_S(S,C)$', 'Same'),
        (142, 'Vote timing', r'$\log[p_1(U\mid S,C)/p_0(U\mid S,C)]$', 'Same'),
        (88, 'Supporter assignments', r'$\log[p_1(Z\mid U,C)/p_0(Z\mid U,C)]$', 'Can differ'),
    ):
        is_assignment = status == 'Can differ'
        color = BRICK if is_assignment else NAVY
        fill = '#fbefea' if is_assignment else '#f4f7f9'
        ax.add_patch(FancyBboxPatch((624, y - 36), 319, 46, boxstyle='round,pad=0,rounding_size=4',
                                   facecolor=fill, edgecolor=grid, linewidth=.7))
        ax.text(636, y - 3, name, fontsize=10.5, weight='bold', va='center', color=INK)
        ax.text(636, y - 23, equation, fontsize=11.5, va='center', color=INK)
        ax.text(931, y - 13, status, fontsize=10.4, weight='bold', ha='right', va='center', color=color)
    ax.text(624, 24, 'The full score can distinguish the two paths.',
            fontsize=10.2, weight='bold', va='center', color=BRICK)
    save(fig, FIGURES, 'fig_vorsa_supporter_assignments')


RETENTION_GROUPS = (
    ((1, 1), "No switch", NAVY, r'$b+\lambda_1+\lambda_2$'),
    ((1, 0), "Switch at R2", BLUE, r'$b+\lambda_1$'),
    ((0, 1), "Switch at R1", BRICK, r'$b+\lambda_2$'),
    ((0, 0), "Switch at R1 and R2", ORANGE, r'$b$'),
)


def retention_key(history):
    return tuple(int(prior == current) for prior, current in zip(history, history[1:]))


def retention_history_figures(*, include_sankey=True):
    """Enumerate the supporters compatible with one vote in each of three rounds."""
    histories = tuple(product(range(3), repeat=3))
    groups = {key: tuple(h for h in histories if retention_key(h) == key)
              for key, *_ in RETENTION_GROUPS}
    retention_atlas(groups)
    if include_sankey:
        retention_sankey(histories, groups)


def draw_supporter_robot(ax, x, y, index):
    """Draw a numbered agent icon in figure coordinates."""
    outline, face = (
        (NAVY, PALE_BLUE),
        (BLUE, '#dbeaf5'),
        (BRICK, '#fde8da'),
    )[index]
    # Antenna, ears and shoulder sit beneath the face and the identity badge.
    antenna = (0, -7, 7)[index]
    ax.plot([x + antenna, x + antenna], [y + 13, y + 19], color=outline,
            lw=1.3, solid_capstyle='round', zorder=4)
    ax.add_patch(Circle((x + antenna, y + 20), 2.6, facecolor=outline, edgecolor='none', zorder=4))
    ax.add_patch(FancyBboxPatch((x - 23, y - 5), 46, 12, boxstyle='round,pad=0,rounding_size=4',
                               facecolor=face, edgecolor=outline, linewidth=1.05, zorder=4))
    ax.add_patch(FancyBboxPatch((x - 18, y - 12), 36, 27, boxstyle='round,pad=0,rounding_size=7',
                               facecolor=face, edgecolor=outline, linewidth=1.25, zorder=5))
    ax.add_patch(FancyBboxPatch((x - 12, y - 4), 24, 12, boxstyle='round,pad=0,rounding_size=5',
                               facecolor=outline, edgecolor='none', zorder=6))
    for dx in (-5, 5):
        ax.add_patch(Circle((x + dx, y + 2), 1.9, facecolor='white', edgecolor='none', zorder=7))
    ax.plot([x - 4, x + 4], [y - 8, y - 8], color=outline, lw=.85, zorder=7)
    ax.add_patch(Circle((x + 27, y - 8), 9, facecolor=outline, edgecolor='white', lw=.65, zorder=8))
    ax.text(x + 27, y - 8, str(index + 1), ha='center', va='center', fontsize=9,
            color='white', weight='bold', zorder=9)


def retention_atlas(groups):
    fig = plt.figure(figsize=(10, 3.18))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1000), ylim=(0, 318))
    ax.set_axis_off()
    muted, grid = '#566779', '#dbe4eb'
    boundaries = (104, 245, 438, 633, 984)
    centers = (190, 141, 92)
    ax.text(16, 292, 'Switches', color='black', weight='bold', fontsize=12.2, va='center')
    ax.text(16, 270, r'$(K_1,K_2)$', fontsize=13.5, color=muted, va='center')
    ax.text(16, 236, 'First vote', color='black', weight='bold', fontsize=11.7, va='center')
    ax.text(16, 30, 'VORSA\nscore', color='black', weight='bold', fontsize=11.4, va='center', linespacing=1.0)
    for i, center in enumerate(centers):
        draw_supporter_robot(ax, 49, center, i)
    for column, (key, title, color, score) in enumerate(RETENTION_GROUPS):
        x0, x1 = boundaries[column:column + 2]
        cx = (x0 + x1) / 2
        histories = groups[key]
        per_agent = len(histories) // len(centers)
        ax.text(cx, 292, title, ha='center', va='center', weight='bold', fontsize=14, color='black')
        ax.text(cx, 270, rf'$({key[0]},{key[1]})$', ha='center', va='center', fontsize=13, color=muted)
        ax.text(cx, 251, f'{len(histories)} histories', ha='center', va='center',
                fontsize=11.8, weight='bold', color=color)
        ax.add_patch(FancyBboxPatch((x0 + 6, 243), x1 - x0 - 12, 66,
                                    boxstyle='round,pad=0,rounding_size=5',
                                    facecolor=to_rgba(color, .12), edgecolor='none', zorder=0))
        ax.hlines([242, 60], x0 + 6, x1 - 6, color=color, lw=(1.5, 1.05))
        for center in centers:
            ax.add_patch(FancyBboxPatch((x0 + 6, center - 21), x1 - x0 - 12, 42,
                                        boxstyle='round,pad=0,rounding_size=4',
                                        facecolor=to_rgba(color, .10), edgecolor='none', zorder=0))
        ax.add_patch(FancyBboxPatch((x0 + 6, 15), x1 - x0 - 12, 32,
                                    boxstyle='round,pad=0,rounding_size=4',
                                    facecolor=to_rgba(color, .15), edgecolor='none', zorder=0))
        if column:
            ax.vlines(x0, 60, 240, color=grid, lw=.8)
        width = (x1 - x0 - 16) / per_agent
        for tile in range(per_agent):
            rounds = x0 + 8 + width * (tile + np.array([.15, .50, .85]))
            for r, x in enumerate(rounds):
                ax.text(x, 224, f'R{r}', ha='center', va='center', color=muted, fontsize=9.8)
            for first, center in enumerate(centers):
                history = tuple(h for h in histories if h[0] == first)[tile]
                levels = center + np.array([13, 0, -13])
                ax.hlines(levels, rounds[0], rounds[-1], color=grid, lw=.8, zorder=1)
                ax.scatter(np.tile(rounds, 3), np.repeat(levels, 3), s=3.3, color='#a9bac8', zorder=2)
                ax.plot(rounds, levels[list(history)], marker='o', markersize=4.8, lw=1.95,
                        color=color, markeredgecolor='white', markeredgewidth=.6, zorder=3)
        ax.text(cx, 31, score, ha='center', va='center', fontsize=16, color=color)
    save(fig, FIGURES, 'fig_vorsa_retention_atlas', paper_scale=1.07)


def retention_sankey(histories, groups):
    fig = plt.figure(figsize=(10, 3.48))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1000), ylim=(0, 348))
    ax.set_axis_off()
    muted = '#566779'
    stages = (
        (39, '27', 'Individual histories'),
        (315, '4', 'Retention patterns'),
        (619, '1', 'Round-count sequence'),
        (850, '1', 'Cumulative total'),
    )
    for x, number, title in stages:
        ax.text(x, 320, number, color=NAVY, fontsize=23, weight='bold', va='center')
        ax.text(x, 295, title, color=INK, fontsize=12.5, weight='bold', va='center')
    ax.hlines(281, 39, 962, color='#d9e3ed', lw=.95)
    ax.text(39, 269, 'First vote', color='black', weight='bold', fontsize=10.5, va='center')
    ax.text(39, 24, 'Flow width counts compatible histories.', color=muted, fontsize=10.4, va='center')
    ax.text(950, 24, 'Complete replies and equal competence', color=muted,
            fontsize=10.4, va='center', ha='right')

    def ribbon(x0, y0, x1, y1, width, color, alpha):
        mid = (x0 + x1) / 2
        points = [(x0, y0), (mid, y0), (mid, y1), (x1, y1),
                  (x1, y1 + width), (mid, y1 + width), (mid, y0 + width), (x0, y0 + width),
                  (x0, y0)]
        codes = [MplPath.MOVETO, *([MplPath.CURVE4] * 3), MplPath.LINETO,
                 *([MplPath.CURVE4] * 3), MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(points, codes), facecolor=color, edgecolor='none', alpha=alpha))

    unit, pitch = 4.45, 6.42
    flow_top = 256
    history_bottom = {h: flow_top - (i + 1) * pitch - (h[0] * 8)
                      for i, h in enumerate(histories)}
    keeper_bottom = {}
    top = flow_top
    for key, *_ in RETENTION_GROUPS:
        top -= len(groups[key]) * unit
        keeper_bottom[key] = top
        top -= 21

    merge_top = 221
    merge_bottom = merge_top - len(histories) * unit
    edge_x, keeper_x, label_end, count_x, total_x = 114, 315, 517, 659, 882
    merge_cursor = merge_top
    for key, _, color, score in RETENTION_GROUPS:
        members = groups[key]
        height = len(members) * unit
        bottom = keeper_bottom[key]
        for i, h in enumerate(members):
            y = history_bottom[h]
            ribbon(edge_x, y, keeper_x, bottom + height - (i + 1) * unit, unit, color, .34)
            ax.add_patch(Rectangle((edge_x - 10, y), 10, unit, color=color, lw=0, zorder=3))
        merge_cursor -= height
        ribbon(label_end, bottom, count_x, merge_cursor, height, color, .36)
        label_y = bottom + height / 2
        card_height = max(height, 34)
        ax.add_patch(FancyBboxPatch((keeper_x, label_y - card_height / 2),
                                    label_end - keeper_x, card_height,
                                    boxstyle='round,pad=0,rounding_size=4',
                                    facecolor=to_rgba(color, .068), edgecolor=to_rgba(color, .26),
                                    linewidth=.65, zorder=2))
        for x in (keeper_x, label_end - 4):
            ax.add_patch(Rectangle((x, bottom), 4, height, color=color, lw=0, zorder=3))
        ax.text(keeper_x + 12, label_y + 8, rf'$({key[0]},{key[1]})$  ·  {len(members)} histories',
                fontsize=11.5, weight='bold', va='center', color=color)
        ax.text(keeper_x + 12, label_y - 9, score, fontsize=12, va='center', color=INK)
    for i in range(3):
        strip = [history_bottom[h] for h in histories if h[0] == i]
        y = (min(strip) + max(strip) + unit) / 2
        draw_supporter_robot(ax, 53, y, i)
        ax.vlines(96, min(strip), max(strip) + unit, color='#a9bac8', lw=1)
    height = len(histories) * unit
    ribbon(count_x + 11, merge_bottom, total_x, merge_bottom, height, NAVY, .16)
    for x in (count_x, total_x):
        ax.add_patch(Rectangle((x, merge_bottom), 11, height, color=NAVY, lw=0, zorder=3))
    ax.text(count_x, 244, r'$U=(1,1,1)$', fontsize=15, color=NAVY, weight='bold')
    ax.text(total_x, 244, r'$S=3$', fontsize=15, color=NAVY, weight='bold')
    save(fig, FIGURES, 'fig_vorsa_retention_sankey')


if __name__ == '__main__':
    ranking()
    engineering()
    retention_history_figures(include_sankey=False)
