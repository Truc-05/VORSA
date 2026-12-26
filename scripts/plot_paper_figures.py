"""Render the graphical teaser and the recorded-debate workflow."""
import argparse
import json
from pathlib import Path
import re

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from matplotlib import font_manager

from scripts.paper_palette import BLUE as MEDIUM_BLUE, BRICK, NAVY, PALE_BLUE, PALE_WARM, PEACH, SKY

ROOT = Path(__file__).resolve().parents[1]
HAND = next((name for name in ('Chalkboard SE', 'Chalkboard', 'Bradley Hand')
             if name in font_manager.get_font_names()), 'DejaVu Sans')
INK = '#181a2f'
MUTED = '#475b70'
BLUE = '#dfeaf6'
PINK = '#fae5df'
LINE = '#bdcbd7'
WHITE = '#ffffff'


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, width), ylim=(0, height), aspect='equal')
    ax.set_axis_off()
    return fig, ax


def put(ax, x, y, word, size=9, *, color=INK, weight='normal', align='left', font=None):
    ax.text(x, y, word, ha=align, va='center', color=color, fontsize=size, fontweight=weight,
            fontfamily=font, linespacing=1.27, zorder=12)


def box(ax, x, y, w, h, fill=WHITE, edge='none', radius=0, z=2):
    patch = (FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                           fc=fill, ec=edge, lw=.85, zorder=z)
             if radius else Rectangle((x, y), w, h, fc=fill, ec=edge, lw=.85, zorder=z))
    if edge != 'none' and min(w, h) >= 14:
        patch.set_sketch_params(scale=.9, length=31, randomness=3.3)
    ax.add_patch(patch)


def stroke(ax, points, color, width=1, z=4):
    x, y = zip(*points)
    line, = ax.plot(x, y, color=color, lw=width, solid_capstyle='round', solid_joinstyle='round', zorder=z)
    line.set_sketch_params(scale=1.05, length=30, randomness=3.4)


def arrow(ax, x, y, end_x, end_y, color=NAVY):
    ax.add_patch(FancyArrowPatch((x, y), (end_x, end_y), arrowstyle='-|>',
                                 mutation_scale=11, color=color, linewidth=1.25, zorder=9))


def robot_face(ax, x, y, edge, radians=0):
    """A small embossed agent icon above a route or an agent row."""
    box(ax, x-10, y-6, 20, 15, WHITE, edge, radius=4, z=6)
    stroke(ax, [(x, y+9), (x+radians, y+13)], edge, .9, z=6)
    ax.add_patch(Circle((x+radians, y+14), 1.3, fc=edge, ec='none', zorder=7))
    for dx in (-4, 4):
        ax.add_patch(Circle((x+dx, y+2), 1.15, fc=edge, ec='none', zorder=7))
    stroke(ax, [(x-2, y-2), (x+2, y-2)], edge, .65, z=7)


def route_chip(ax, x, y, label, stroke_color, fill):
    box(ax, x-8.7, y-8.7, 17.4, 17.4, fill, stroke_color, radius=4, z=6)
    put(ax, x, y-.15, label, 9.4, color=stroke_color, weight='bold', align='center')


def sticker_path(ax, points, fill, border, z=5):
    sticker = Polygon(points, closed=True, facecolor=fill, edgecolor=border, linewidth=1,
                      joinstyle='round', zorder=z)
    sticker.set_sketch_params(scale=.76, length=32, randomness=3.1)
    ax.add_patch(sticker)


def freeway_sticker(ax, x, y):
    """Die-cut freeway vignette for the question on the prompt card."""
    outline = [(x, y+3), (x+4, y+48), (x+31, y+56), (x+125, y+52),
               (x+154, y+43), (x+151, y+4), (x+125, y-3), (x+23, y-5)]
    sticker_path(ax, [(a+2, b-3) for a, b in outline], '#d9cebd', '#d9cebd', z=3)
    sticker_path(ax, outline, '#fcf9ef', '#ae9a7d', z=4)
    box(ax, x+8, y+4, 137, 42, '#e4eef1', '#c5d3d6', radius=8, z=5)
    ax.add_patch(Circle((x+114, y+34), 7, fc='#f2c78b', ec='none', zorder=6))
    sticker_path(ax, [(x+10, y+10), (x+10, y+23), (x+30, y+26), (x+51, y+34),
                      (x+70, y+22), (x+92, y+30), (x+114, y+26), (x+142, y+19),
                      (x+142, y+9)], '#b9cba6', '#8eab8b', z=6)
    sticker_path(ax, [(x+22, y+8), (x+58, y+8), (x+93, y+25), (x+89, y+27), (x+66, y+18)],
                 '#485668', '#394857', z=7)
    for points in (((x+42, y+9), (x+57, y+14)), ((x+65, y+17), (x+73, y+20)),
                   ((x+78, y+22), (x+84, y+24))):
        stroke(ax, points, '#fff0bd', 1.1, z=8)
    for dx, dy in ((24, 15), (38, 20), (119, 15), (130, 18)):
        sticker_path(ax, [(x+dx-4, y+dy), (x+dx, y+dy+11), (x+dx+4, y+dy)],
                     '#4e7966', '#426954', z=7)
    sticker_path(ax, [(x+6, y+48), (x+21, y+53), (x+26, y+43), (x+11, y+38)], PEACH, '#c59d74', z=8)


def cart_sticker(ax, x, y):
    box(ax, x-18, y-17, 36, 34, '#fff5e6', '#c49a70', radius=8)
    stroke(ax, [(x-12, y+8), (x-8, y+8), (x-4, y-4), (x+9, y-4),
                (x+12, y+4), (x-7, y+4)], BRICK, 1.35, z=5)
    for dx in (-3, 7):
        ax.add_patch(Circle((x+dx, y-8), 1.7, fc=BRICK, ec='none', zorder=6))


def teaser():
    fig, ax = canvas(360, 360)
    box(ax, 8, 8, 344, 344, '#fffdf8', '#ddd2bf', radius=14)
    cart_sticker(ax, 38, 324)
    put(ax, 65, 330, 'Why is checkout slow?', 15.9, color='black', weight='bold', font=HAND)
    put(ax, 66, 309, 'Illustrative microservice incident', 8.45, color=MUTED)
    box(ax, 25, 263, 310, 31, PALE_WARM, radius=7)
    put(ax, 38, 279, 'Inventory times out', 8.9, color=BRICK, weight='bold')
    arrow(ax, 165, 279, 196, 279)
    put(ax, 210, 279, 'Checkout slows', 8.9, color=NAVY, weight='bold')

    put(ax, 25, 247, 'First guesses', 10.25, color='black', weight='bold', font=HAND)
    for x, label, edge, fill in [
        (29, 'Inventory', BRICK, PINK),
        (134, 'Checkout', NAVY, '#edf3fa'),
        (239, 'Checkout', NAVY, '#edf3fa'),
    ]:
        robot_face(ax, x+47, 208, edge)
        put(ax, x+47, 185, label, 9.1, color=edge, weight='bold', align='center')
    arrow(ax, 224, 208, 199, 208)
    arrow(ax, 121, 208, 99, 208)
    arrow(ax, 179, 174, 179, 154)
    put(ax, 194, 163, 'After debate', 8.5, color=MUTED)
    box(ax, 26, 113, 309, 36, PALE_BLUE, SKY, radius=7)
    put(ax, 181, 131, 'All three choose Checkout', 11.6,
        color=NAVY, weight='bold', align='center', font=HAND)

    for x, fill, edge, heading, result in [
        (26, '#f2f4f6', '#a5b2c0', 'Final vote only', 'Inventory is lost'),
        (186, '#fde6d2', '#c07848', 'Keep the history', 'Inventory stays'),
    ]:
        arrow(ax, x+74, 110, x+74, 97, BRICK if x==186 else NAVY)
        box(ax, x, 31, 149, 60, fill, edge, radius=8)
        put(ax, x+74.5, 72, heading, 9.3, color='black', weight='bold', align='center')
        put(ax, x+74.5, 50, result, 10.9, color=BRICK if x==186 else MUTED,
            align='center', font=HAND)
    return fig


def recorded_debate():
    path = ROOT/'data/debate_logs/commonsenseqa_seed43.jsonl'
    with path.open() as lines:
        debate = next(d for d in map(json.loads, lines) if d['question_id'] == 'commonsenseqa_56')
    agents = ('careful', 'skeptic', 'bigpicture')
    rounds = [
        [re.match(r'^\s*([A-E])\b', round_['answers'][agent]['answer'])[1] for agent in agents]
        for round_ in debate['rounds']
    ]
    question = debate['question'].splitlines()[0]
    quote = 'there are rural areas within Florida'
    if quote not in debate['rounds'][2]['answers']['careful']['reasoning']:
        raise ValueError('Expected quote missing from the archived reply')
    if rounds != [['B', 'B', 'B'], ['B', 'D', 'E'], ['D', 'D', 'D']]:
        raise ValueError('Unexpected vote sequence in the archived example')
    scored = json.loads((ROOT/'results/tables/e37_workflow_example.json').read_text())
    if (scored['question_id'] != debate['question_id'] or scored['seed'] != 43
            or scored['fit'] != 'leave_benchmark_out' or scored['ensemble'] != 'E_orig'
            or set(scored['pier_scores']) != {vote for row in rounds for vote in row}):
        raise ValueError('Workflow scores do not match the illustrated debate')
    return question, rounds, quote, scored['pier_scores']


def workflow():
    question, rounds, quote, scores = recorded_debate()
    fig, ax = canvas(900, 375)
    box(ax, 7, 14, 886, 353, '#fdfbf6', '#dfd5c3', radius=10)
    for y in range(24, 365, 17):
        ax.plot((15, 885), (y, y), color='#efebe1', linewidth=.5, zorder=2)
    for x, width, subtitle in [(21, 193, 'Input prompt'), (240, 256, 'Agent transcript'),
                              (534, 345, 'VORSA ranks the answers')]:
        stroke(ax, [(x, 350), (x+width, 350)], NAVY, 1.85)
        put(ax, x, 331, subtitle, 14.0, color=NAVY, weight='bold', font=HAND)

    box(ax, 24, 142, 190, 167, '#fffaf0', '#c3a581', radius=7)
    freeway_sticker(ax, 41, 254)
    put(ax, 33, 224, question.replace('traffic and', 'traffic\nand')
        .replace(', where', ',\nwhere'), 9.3, font='Georgia')
    put(ax, 33, 165, 'A  California     B  Countryside\nC  Big town        D  Florida\nE  America', 8.6, font='Georgia')
    box(ax, 24, 73, 190, 57, '#edf2f7', '#a8bbcf', radius=6)
    put(ax, 35, 117, 'Role instructions', 9.3, weight='bold', font=HAND)
    put(ax, 35, 101, '“Think step by step…”', 8.4, font='Georgia')
    put(ax, 35, 85, 'REASONING / ANSWER', 8.2, color=NAVY, weight='bold')
    stroke(ax, [(193, 115), (193, 125), (201, 125), (201, 108),
                (196, 108), (196, 121)], '#b28762', 1.5, z=6)
    arrow(ax, 217, 210, 236, 210)

    cols = (370, 420, 470)
    row_y = (235, 184, 133)
    answer_colors = {'B': (BRICK, PINK), 'D': (NAVY, BLUE), 'E': (MEDIUM_BLUE, PALE_BLUE)}
    for x, name in zip(cols, ('R0', 'R1', 'R2'), strict=True):
        put(ax, x, 278, name, 9.4, color=NAVY, weight='bold', align='center')
    for i, name in enumerate(('Careful', 'Skeptic', 'Big-picture')):
        y = row_y[i]
        box(ax, 241, y-17, 256, 35, '#f2f6fa' if i % 2 == 0 else '#fafbfd', LINE)
        robot_face(ax, 261, y-2, NAVY)
        put(ax, 282, y, name, 9.0, weight='bold')
        for x, vote in zip(cols, (row[i] for row in rounds), strict=True):
            route_chip(ax, x, y, vote, *answer_colors[vote])
    put(ax, 243, 88, 'At each revision: own reply + peer replies', 8.6, color=MUTED)
    arrow(ax, 501, 210, 529, 210)

    put(ax, 534, 285, 'Saved candidates', 10.1, weight='bold', font=HAND)
    for x, vote in zip((674, 703, 732), sorted(answer_colors), strict=True):
        route_chip(ax, x, 285, vote, *answer_colors[vote])
    put(ax, 534, 245, 'Equal totals, different trajectories', 9.3, color=NAVY, weight='bold')
    for k, candidate in enumerate(('B', 'D')):
        row = 200 - k*51
        edge, fill = answer_colors[candidate]
        route_chip(ax, 550, row+8, candidate, edge, fill)
        for j, round_ in enumerate(rounds):
            for i, vote in enumerate(round_):
                box(ax, 580+j*31, row+16-i*8, 18, 6,
                    edge if vote == candidate else '#edf2f6', LINE, radius=1.1, z=4)
            if k == 0:
                put(ax, 589+j*31, 231, f'R{j}', 7.7, color=MUTED, align='center')
        total = sum(round_.count(candidate) for round_ in rounds)
        put(ax, 688, row+8, f'{total} votes', 9.25, color=edge, weight='bold')
    put(ax, 789, 191, 'Filled tile =\none supporter', 8.35, color=MUTED, align='center')
    box(ax, 534, 94, 345, 32, BLUE, '#a6bed7', radius=4)
    put(ax, 547, 111, 'Support log odds + conditional path evidence', 9.1, weight='bold')
    arrow(ax, 707, 93, 707, 75)
    box(ax, 534, 30, 345, 41, '#edf3ee', '#9bb3a4', radius=4)
    ranked = sorted(scores, key=scores.get, reverse=True)
    for i, (x, candidate) in enumerate(zip((560, 668, 776), ranked, strict=True), 1):
        put(ax, x, 51, f'{i}.  {candidate}  {scores[candidate]:+.2f}', 9.8,
            color=NAVY if i == 1 else MUTED, weight='bold' if i == 1 else 'normal')

    box(ax, 24, 23, 473, 39, PINK, '#e0b7ab', radius=5)
    put(ax, 35, 43, 'Careful, Round 2', 9.1, color=BRICK, weight='bold')
    put(ax, 145, 43, f'“{quote}”', 9.1, font='Georgia')
    put(ax, 381, 43, 'ANSWER: D', 8.6, weight='bold', color=NAVY)
    return fig


def egg_basket(ax, x, y, count, edge, fill):
    """Sticker with one egg icon per egg in the question."""
    cols = 5
    n_rows = (count+cols-1)//cols
    rim = [(x-2, y+20), (x+3, y+2), (x+67, y+2), (x+73, y+20)]
    sticker_path(ax, [(a+1, b-2) for a, b in rim], '#dccdb5', '#dccdb5', z=4)
    for i in range(count):
        col, row = i % cols, i//cols
        cx = x+9+col*13
        cy = y+23+(n_rows-row-1)*10
        ax.add_patch(Ellipse((cx, cy), 10.6, 13.5, angle=11 if col%2 else -9,
                             facecolor='#fffaf0', edgecolor=edge, linewidth=.72, zorder=5))
    sticker_path(ax, rim, fill, edge, z=7)
    for dx in (8, 19, 30, 41, 52, 63):
        stroke(ax, [(x+dx, y+17), (x+dx+2, y+5)], edge, .52, z=8)
    stroke(ax, [(x-1, y+20), (x+72, y+20)], edge, 1.3, z=8)


def eggs_workflow():
    from textwrap import fill

    from experiments.e3_router import prep_log
    from src.agents.peer_agent import INIT_PROMPT, PERSONAS

    log = ROOT/'data/debate_logs/gen/E_mixed/gsm8k_seed45.jsonl'
    with log.open() as stream:
        debate = next(row for row in map(json.loads, stream) if row['question_id']=='gsm8k_1308')
    recovered = prep_log(debate, 'gsm8k')
    prompt = INIT_PROMPT.format(persona=PERSONAS['careful'], question=debate['question']).strip()
    persona, question, instruction = prompt.split('\n\n')
    fig, ax = canvas(1000, 470)
    box(ax, 8, 10, 984, 450, '#fffdf6', '#decfb6', radius=12)
    for x, right, label in ((25, 321, 'The full prompt'), (346, 594, 'Three agents debate'),
                            (623, 974, 'VORSA scoring and ranking')):
        put(ax, x, 433, label, 14, color='black', weight='bold', font=HAND)
        stroke(ax, [(x, 413), (right, 413)], '#9aafbf', .85)
    box(ax, 25, 43, 296, 355, '#f8f4e8', '#cdb99b', radius=9)
    put(ax, 39, 381, 'Careful agent  ·  Round 0', 9.4, color=NAVY, weight='bold')
    put(ax, 39, 346, fill(persona, width=51), 8.35, font='Georgia')
    stroke(ax, [(39, 309), (305, 309)], '#d1bd9e', .65)
    put(ax, 39, 274, fill(question, width=43), 9.0, font='Georgia', weight='bold')
    egg_basket(ax, 72, 177, 10, '#a05a32', '#efbd83')
    egg_basket(ax, 198, 177, 20, MEDIUM_BLUE, SKY)
    put(ax, 108, 161, '10 eggs', 8.5, color=BRICK, align='center', weight='bold')
    put(ax, 233, 161, 'Twice as many', 8.5, color=NAVY, align='center', weight='bold')
    box(ax, 36, 58, 274, 87, '#fffdf7', '#decaab', radius=5)
    put(ax, 44, 103, instruction, 8.2, color=INK, font='Georgia')
    stroke(ax, [(321, 279), (333, 279), (333, 381)], NAVY, 1.15)
    arrow(ax, 332, 381, 348, 381)

    box(ax, 346, 364, 248, 34, '#f8f4e8', '#cdb99b', radius=6)
    put(ax, 358, 381, 'R0', 9.4, color=NAVY, weight='bold')
    put(ax, 382, 381, 'Each agent answers on its own', 8.35)
    arrow(ax, 470, 363, 470, 350)

    box(ax, 346, 113, 248, 236, '#f3f6f9', '#aabed0', radius=9)
    put(ax, 358, 334, 'R1–R2  ·  Peer debate', 9.8, color='black', weight='bold', font=HAND)
    agent_cards = (
        (419, 278, 'Careful', 'Gemma 2 9B', MEDIUM_BLUE, '#dceaf5'),
        (353, 159, 'Skeptic', 'Phi-4-mini', NAVY, '#edf3fa'),
        (485, 159, 'Big-picture', 'Llama 3.2 3B', BRICK, '#faf0e7'),
    )
    for x, y, name, model, ink, tint in agent_cards:
        box(ax, x, y, 102, 42, tint, ink, radius=7)
        robot_face(ax, x+15, y+19, ink)
        put(ax, x+30, y+27, name, 8.65, color=ink, weight='bold')
        put(ax, x+30, y+13, model, 7.15, color=INK)

    peer_links = (
        ((423, 279), (366, 204), .17),
        ((517, 279), (574, 204), -.17),
        ((455, 180), (485, 180), 0),
    )
    for start, end, curvature in peer_links:
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle='<|-|>', connectionstyle=f'arc3,rad={curvature}',
            mutation_scale=10, color=NAVY, linewidth=1.5, zorder=9,
        ))
    put(ax, 470, 246, 'Answers + reasoning', 8.9, color=NAVY, weight='bold', align='center')
    put(ax, 470, 229, 'from the previous round', 8.15, align='center')
    put(ax, 470, 139, 'Each agent reviews its own reply and', 8.15, align='center')
    put(ax, 470, 124, 'both peer replies, then revises.', 8.15, align='center')
    arrow(ax, 470, 112, 470, 99)
    box(ax, 346, 43, 248, 55, '#fff1dc', '#d9b987', radius=7)
    put(ax, 359, 82, 'Save the transcript', 9.4, color='#865525', weight='bold', font=HAND)
    put(ax, 359, 62, 'Keep the answers and reasoning by round.', 7.9, color=MUTED)
    stroke(ax, [(596, 67), (609, 67), (609, 343), (618, 343)], NAVY, .9)
    arrow(ax, 617, 343, 623, 343, NAVY)

    box(ax, 625, 226, 347, 172, '#edf3fa', '#9db5ca', radius=9)
    put(ax, 642, 377, 'Recover the answer history', 10.8, color='black', weight='bold', font=HAND)
    columns = (772, 850, 928)
    for index, x in enumerate(columns):
        put(ax, x, 350, f'R{index}', 8.8, align='center', color=NAVY, weight='bold')
    colors = {'30': (NAVY, PALE_BLUE), '3': (BRICK, PINK), '—': (MUTED, WHITE)}
    for agent, name, y in zip(recovered['agents'], ('Careful', 'Skeptic', 'Big-picture'),
                              (326, 299, 272), strict=True):
        put(ax, 642, y, name, 8.5, weight='bold')
        for x, turn in zip(columns, recovered['B'], strict=True):
            answer = turn[agent]
            label = '—' if answer is None else f'{answer:g}'
            edge, tint = colors[label]
            box(ax, x-20, y-9, 40, 18, tint, edge, radius=4)
            put(ax, x, y, label, 8.5, color=edge, weight='bold', align='center')
    put(ax, 642, 246, 'Archived parser maps 3x to 3. Dash = unrecovered.', 7.7, color=MUTED)
    arrow(ax, 799, 225, 799, 213, NAVY)

    box(ax, 625, 43, 347, 167, '#fffaf1', '#cdb99b', radius=9)
    put(ax, 642, 190, 'Score each candidate', 10.6, color='black', weight='bold', font=HAND)
    for x, heading, evidence, tint, edge in (
        (641, 'Support log odds', 'Vote total and context', PALE_BLUE, MEDIUM_BLUE),
        (810, 'Conditional path', 'Timing and supporter IDs', PALE_WARM, BRICK),
    ):
        box(ax, x, 121, 146, 49, tint, edge, radius=6)
        put(ax, x+73, 153, heading, 9.6, align='center', weight='bold', color=edge)
        put(ax, x+73, 136, evidence, 8.0, align='center', color=INK)
    put(ax, 799, 145, '+', 12.3, align='center', weight='bold', color=NAVY)
    stroke(ax, [(714, 120), (714, 110), (883, 110), (883, 120)], NAVY, .9)
    arrow(ax, 799, 110, 799, 96, NAVY)
    box(ax, 641, 56, 315, 38, PALE_BLUE, MEDIUM_BLUE, radius=7)
    for y, w in ((81, 12), (75, 9), (69, 6)):
        box(ax, 655, y-1, w, 2, NAVY, radius=.7)
    put(ax, 805, 75, 'Rank candidates by combined score', 9.9, align='center', weight='bold', color=NAVY)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'figures')
    parser.add_argument('--only', choices=('fig0_teaser', 'fig1_workflow', 'fig1_workflow_eggs'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    drawings = {'fig0_teaser': teaser, 'fig1_workflow': workflow, 'fig1_workflow_eggs': eggs_workflow}
    for name, draw in drawings.items():
        if args.only and name != args.only:
            continue
        fig = draw()
        fig.savefig(args.out/f'{name}.pdf')
        fig.savefig(args.out/f'{name}.png', dpi=400)
        plt.close(fig)


if __name__ == '__main__':
    main()
