"""Recreates the user's screenshot (1250 x 640 px). Coordinates are read off the screenshot in pixels and converted to cm.
Two outputs from one geometry: TikZ for LaTeX and a matplotlib preview."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Circle
from matplotlib.path import Path as MPath

BLUE, YELLOW, GREY, INK, NAVY = '#07529A', '#EAB90C', '#909085', '#1A1A1A', '#14213D'
S = 84.0                                    # pixels per cm
P = lambda x, y: (x / S, (640 - y) / S)     # screenshot pixel -> cm, y upwards
BH = 55 / S                                 # box height

nodes, paths, labels = [], [], []

def node(x, y, w, text, kind):
    cx, cy = P(x, y)
    nodes.append(dict(x=cx, y=cy, w=w / S, text=text, kind=kind))

def path(pts, kind, curve=False):
    paths.append(dict(points=[P(*p) for p in pts], kind=kind, curve=curve))

def label(x, y, text, kind='note', anchor='center'):
    cx, cy = P(x, y)
    labels.append(dict(x=cx, y=cy, text=text, kind=kind, anchor=anchor))

YT, YG, YBASE, YFORK, YLONG = 222, 420, 98, 324, 580          # rows in pixels
T, B = 27.5, 27.5                                              # half box height in pixels
ROUNDS = [dict(tr=120, sft=344, ctl=240, grpo=450), dict(tr=628, sft=853, ctl=752, grpo=958)]
TR3 = 1138

node(168, YBASE, 310, 'Base model: Qwen3-4B', 'model')
for k, r in enumerate(ROUNDS, start=1):
    node(r['tr'], YT, 126, f'Traces {k}', 'model')
    node(r['sft'], YT, 114, f'SFT {k}', 'model')
    node(r['ctl'], YG, 145, f'Control {k}', 'control')
    node(r['grpo'], YG, 125, f'GRPO {k}', 'grpo')
    path([(r['tr'] + 63, YT), (r['sft'] - 57, YT)], 'flow')
    path([(r['sft'], YBASE), (r['sft'], YT - T)], 'flow')
    label(r['sft'] + 11, 155, 'start', anchor='west')
    path([(r['sft'], YT + B), (r['sft'], YFORK), (r['ctl'], YFORK), (r['ctl'], YG - T)], 'flow')
    path([(r['sft'], YFORK), (r['grpo'], YFORK), (r['grpo'], YG - T)], 'flow')
    label(r['sft'] + 11, 287, 'signal probe', anchor='west')
    path([(r['ctl'] + 72.5, YG), (r['grpo'] - 62.5, YG)], 'cmp2')
    label((r['ctl'] + 10 + r['grpo']) / 2, 401, 'a', 'tag')
    nxt = ROUNDS[k]['tr'] if k < len(ROUNDS) else TR3
    path([(r['grpo'] + 62.5, YG), (nxt, YG), (nxt, YT + B)], 'teacher')
node(TR3, YT, 130, 'Traces 3', 'faded')
label(641, 317, 'teacher:\nbest Dev\ncheckpoint', 'bluenote', anchor='west')

path([(120, YBASE + 23.5), (120, YT - T)], 'flow')
label(128, 155, 'writes', anchor='west')
path([(323, YBASE), (1175, YBASE)], 'line')
path([(1175, YBASE), (1235, YBASE)], 'tail')

path([(410, YG + B), (410, YLONG), (1235, YLONG)], 'long')
label(235, 553, 'GRPO without rounds:\nGRPO 1 continued on half B')
label(970, 608, '2 passes')
path([(968, YG + B), (968, YLONG - 8)], 'cmp2')
label(987, 520, 'd', 'tag')
path([(380, YT - T), (480, 118), (720, 118), (818, YT - T)], 'cmp1', curve=True)        # b: SFT 1 -> SFT 2
label(507, 132, 'b', 'tag')
path([(925, YG + B), (800, 542), (610, 542), (485, YG + B)], 'cmp1', curve=True)        # c: GRPO 2 -> GRPO 1
label(700, 503, 'c', 'tag')

for x, text in ((293, 'Round 1'), (787, 'Round 2'), (1145, 'Round 3 ...')):
    label(x, 43, text, 'title')
label(27, 228, 'Half A', 'row')
label(27, 413, 'Half B', 'row')
SEPS = [(P(546, 15), P(546, 628)), (P(1034, 15), P(1034, 628))]
DOT = P(968, YLONG)

# legend below the diagram, in screenshot pixels
LBOX = (P(40, 650), P(1240, 830))           # top-left, bottom-right
LCOLS = [(60, 'Boxes', [('model', 'model or traces'), ('control', 'matched SFT control'), ('grpo', 'GRPO'),
                        ('faded', 'traces of the next round')]),
         (400, 'Arrows', [('flow', 'training data or starting point'), ('teacher', 'teacher writes the next traces'),
                          ('long', 'GRPO without rounds'), ('sep', 'end of a round')]),
         (790, 'Comparisons', [('cmp2', 'compared models'), ('a', 'objective: GRPO $k$ vs. Control $k$'),
                               ('b', 'traces: SFT $k$ vs. SFT $k-1$'), ('c', 'round: GRPO $k$ vs. GRPO $k-1$'),
                               ('d', 'rounds vs. longer GRPO')])]
legend = []
for x, head, rows in LCOLS:
    legend.append(dict(x=x, y=675, sample='head', text=head))
    for i, (sample, text) in enumerate(rows, start=1):
        legend.append(dict(x=x, y=675 + 26 * i, sample=sample, text=text))
LBOXKINDS, LLINEKINDS = ('model', 'control', 'grpo', 'faded'), ('flow', 'teacher', 'long', 'cmp2')
SAMPLE_W, TEXT_DX = 60, 75                  # sample width and text offset in pixels


# ---------------------------------------------------------------- TikZ
def tikz():
    f = lambda v: f'{v:.2f}'.rstrip('0').rstrip('.')
    pt = lambda p: f'({f(p[0])},{f(p[1])})'
    out = ['% Requires \\usepackage{tikz} and \\usetikzlibrary{arrows.meta}',
           '% Colours: University of Bonn palette',
           '\\definecolor{bonnblue}{HTML}{07529A}',
           '\\definecolor{bonnyellow}{HTML}{EAB90C}',
           '\\definecolor{bonngrey}{HTML}{909085}',
           '\\definecolor{bonnnavy}{HTML}{14213D}',
           '\\begin{tikzpicture}[x=1cm, y=1cm, font=\\sffamily\\small, line cap=round, line join=round,',
           '    tip/.tip={Stealth[round, length=5pt, width=4pt]},',
           f'    box/.style={{draw=black!85, line width=0.6pt, rounded corners=3pt, minimum height={f(BH)}cm, inner sep=1pt, fill=white}},',
           '    model/.style={box},',
           '    faded/.style={box, dashed, draw=bonngrey, text=bonngrey},',
           '    control/.style={box, draw=bonngrey, fill=black!10},',
           '    grpo/.style={box, draw=bonnblue, line width=0.8pt, fill=bonnblue!8, text=bonnblue, font=\\sffamily\\small\\bfseries},',
           '    flow/.style={-tip, line width=0.7pt, black!85},',
           '    line/.style={line width=0.7pt, black!85},',
           '    tail/.style={line width=0.7pt, black!85, densely dashed},',
           '    teacher/.style={-tip, line width=0.9pt, bonnblue},',
           '    long/.style={-tip, line width=0.7pt, bonngrey, dashed},',
           '    cmp2/.style={tip-tip, bonngrey, line width=0.6pt},',
           '    cmp1/.style={-tip, bonngrey, line width=0.6pt},',
           '    note/.style={font=\\sffamily\\scriptsize, align=center, inner sep=1pt},',
           '    bluenote/.style={note, text=bonnblue},',
           '    tag/.style={font=\\sffamily\\scriptsize\\itshape, text=bonnnavy, inner sep=1pt},',
           '    roundsep/.style={bonngrey!55, line width=0.4pt}]']
    out.append('  % round boundaries')
    for a, b in SEPS:
        out.append(f'  \\draw[roundsep] {pt(a)} -- {pt(b)};')
    out.append('  % arrows')
    for p in paths:
        q = p['points']
        if p['curve']:
            out.append(f"  \\draw[{p['kind']}] {pt(q[0])} .. controls {pt(q[1])} and {pt(q[2])} .. {pt(q[3])};")
        else:
            out.append(f"  \\draw[{p['kind']}] " + ' -- '.join(pt(x) for x in q) + ';')
    out.append(f'  \\fill[bonnyellow] {pt(DOT)} circle (2.4pt);')
    out.append('  % models and traces')
    for n in nodes:
        out.append(f"  \\node[{n['kind']}, minimum width={f(n['w'])}cm] at ({f(n['x'])},{f(n['y'])}) {{{n['text']}}};")
    out.append('  % labels')
    for l in labels:
        text = l['text'].replace('\n', '\\\\').replace('...', '\\dots')
        at = f"({f(l['x'])},{f(l['y'])})"
        if l['kind'] == 'title':
            out.append(f'  \\node[font=\\sffamily\\bfseries, text=bonnnavy] at {at} {{{text}}};')
        elif l['kind'] == 'row':
            out.append(f'  \\node[font=\\sffamily\\footnotesize, text=bonnnavy, rotate=90] at {at} {{{text}}};')
        elif l['kind'] == 'tag':
            out.append(f'  \\node[tag] at {at} {{{text}}};')
        else:
            a = ', anchor=west, align=left' if l['anchor'] == 'west' else ''
            out.append(f"  \\node[{l['kind']}{a}] at {at} {{{text}}};")
    out.append('  % legend')
    out.append(f'  \\draw[roundsep, rounded corners=3pt] {pt(LBOX[0])} rectangle {pt(LBOX[1])};')
    for e in legend:
        x, y, s = e['x'], e['y'], e['sample']
        if s == 'head':
            out.append(f"  \\node[font=\\sffamily\\scriptsize\\bfseries, text=bonnnavy, anchor=west, inner sep=1pt] at {pt(P(x, y))} {{{e['text']}}};")
            continue
        mid = P(x + SAMPLE_W / 2, y)
        if s in LBOXKINDS:
            out.append(f'  \\node[{s}, minimum width={f(SAMPLE_W / S)}cm, minimum height=0.3cm] at {pt(mid)} {{}};')
        elif s in LLINEKINDS:
            out.append(f'  \\draw[{s}] {pt(P(x, y))} -- {pt(P(x + SAMPLE_W, y))};')
        elif s == 'sep':
            out.append(f'  \\draw[roundsep] {pt(P(x + SAMPLE_W / 2, y - 10))} -- {pt(P(x + SAMPLE_W / 2, y + 10))};')
        else:
            out.append(f'  \\node[tag] at {pt(mid)} {{{s}}};')
        out.append(f"  \\node[note, anchor=west] at {pt(P(x + TEXT_DX, y))} {{{e['text']}}};")
    out.append('\\end{tikzpicture}')
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- preview
SOFT, AXIS, RULE2, SEP = '#6B6B64', '#4A4A45', '#E3E3DE', '#BDBDB6'
BLUE_FILL, GREY_FILL = '#E6EEF7', '#F1F1EE'


def preview(*targets):
    checks = []
    plt.rcParams['svg.fonttype'] = 'path'
    plt.rcParams['pdf.fonttype'] = 42
    cm = 1 / 2.54
    plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                         'mathtext.bf': 'Arial:bold'})
    w, h, below = 1250 / S, 640 / S, 198 / S
    fig = plt.figure(figsize=(w * cm, (h + below) * cm), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(-below, h); ax.axis('off')
    for a, b in SEPS:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=SEP, lw=0.8, ls=(0, (2, 2)), zorder=1)
    look = dict(flow=(AXIS, '-', 0.9, '-|>'), line=(AXIS, '-', 0.9, '-'), tail=(AXIS, '--', 0.9, '-'), teacher=(BLUE, '-', 1.3, '-|>'),
                long=('#6A97C2', (0, (4, 2)), 1.3, '-|>'), cmp2=(GREY, '-', 0.7, '<|-|>'), cmp1=(GREY, '-', 0.7, '-|>'))
    for p in paths:
        col, ls, lw, arrow = look[p['kind']]
        q = p['points']
        if p['curve']:
            ax.add_patch(PathPatch(MPath(q, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]), fc='none', ec=col, lw=lw, zorder=2))
            ax.annotate('', xy=q[3], xytext=(q[3][0] + (q[2][0] - q[3][0]) * 0.08, q[3][1] + (q[2][1] - q[3][1]) * 0.08), zorder=2,
                        arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))
            continue
        xs, ys = zip(*q)
        ax.plot(xs if arrow == '-' else xs[:-1], ys if arrow == '-' else ys[:-1], color=col, ls=ls, lw=lw, zorder=2, solid_capstyle='round')
        if arrow != '-':
            ax.annotate('', xy=q[-1], xytext=q[-2], zorder=2,
                        arrowprops=dict(arrowstyle=arrow, color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.add_patch(Circle(DOT, 0.085, color=YELLOW, zorder=3))
    face = dict(model='white', faded='white', control=GREY_FILL, grpo=BLUE_FILL)
    edge = dict(model=AXIS, faded=GREY, control=GREY, grpo=BLUE)
    for n in nodes:
        k = n['kind']
        ax.add_patch(FancyBboxPatch((n['x'] - n['w'] / 2, n['y'] - BH / 2), n['w'], BH, zorder=4, boxstyle='round,pad=0,rounding_size=0.1',
                                    fc=face[k], ec=edge[k], ls='--' if k == 'faded' else '-', lw=1.4 if k == 'grpo' else 0.7))
        t = ax.text(n['x'], n['y'], n['text'], ha='center', va='center', fontsize=8, zorder=5, weight='bold' if k == 'grpo' else 'normal',
                color=dict(faded=GREY, grpo=BLUE, control=SOFT).get(k, INK))
        checks.append((t, n))
    for l in labels:
        kw = dict(va='center', zorder=5)
        if l['kind'] == 'title':
            ax.text(l['x'], l['y'], l['text'], ha='center', fontsize=9, weight='bold', color=INK, **kw)
        elif l['kind'] == 'row':
            ax.text(l['x'], l['y'], l['text'], ha='center', fontsize=8, rotation=90, color=AXIS, **kw)
        elif l['kind'] == 'tag':
            ax.text(l['x'], l['y'], l['text'], ha='center', fontsize=7, style='italic', color=SOFT, **kw)
        else:
            ax.text(l['x'], l['y'], l['text'], ha='left' if l['anchor'] == 'west' else 'center', fontsize=6.5, linespacing=1.05,
                    color=BLUE if l['kind'] == 'bluenote' else SOFT, **kw)
    (lx0, ly0), (lx1, ly1) = LBOX
    ax.add_patch(FancyBboxPatch((lx0, ly1), lx1 - lx0, ly0 - ly1, boxstyle='round,pad=0,rounding_size=0.1', fc='none', ec=RULE2,
                                lw=0.7, zorder=1))
    legend_texts = []
    for e in legend:
        x, y, s = e['x'], e['y'], e['sample']
        if s == 'head':
            ax.text(*P(x, y), e['text'], ha='left', va='center', fontsize=7, weight='bold', color=INK)
            continue
        mx, my = P(x + SAMPLE_W / 2, y)
        if s in LBOXKINDS:
            sh = 0.3
            ax.add_patch(FancyBboxPatch((mx - SAMPLE_W / S / 2, my - sh / 2), SAMPLE_W / S, sh, boxstyle='round,pad=0,rounding_size=0.07',
                                        fc=face[s], ec=edge[s], ls='--' if s == 'faded' else '-', lw=1.4 if s == 'grpo' else 0.7))
        elif s in LLINEKINDS:
            col, ls, lw, arrow = look[s]
            a, b = P(x, y), P(x + SAMPLE_W, y)
            ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle=arrow, color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))
        elif s == 'sep':
            ax.plot([mx, mx], [my - 10 / S, my + 10 / S], color=SEP, lw=0.8, ls=(0, (2, 2)))
        else:
            ax.text(mx, my, s, ha='center', va='center', fontsize=7, style='italic', color=SOFT)
        legend_texts.append(ax.text(*P(x + TEXT_DX, y), e['text'], ha='left', va='center', fontsize=6.8, color=AXIS))
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bad = False
    col_right = [P(LCOLS[1][0], 0)[0], P(LCOLS[2][0], 0)[0], lx1]
    for t in legend_texts:
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent())
        limit = next(r for r in col_right if r > x0) - 0.15
        print(f'  {t.get_text():<42} ends {x1 * S:6.0f}px, column limit {limit * S:6.0f}px, bottom {y0 * S:6.0f}px (frame {ly1 * S:.0f})')
        bad = bad or not (x1 <= limit and y0 >= ly1 + 0.05)
    assert not bad, 'legend text overflows'
    print('legend: all', len(legend_texts), 'entries inside their column and the legend frame')
    for t, n in checks:
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent())
        room = (n['w'] - (x1 - x0)) / 2
        print(f"{n['text']:<22} text {x1 - x0:.2f} cm, box {n['w']:.2f} cm, margin each side {room:.2f} cm")
        assert room >= 0.12, 'text overflows its box: ' + n['text']
    for target in targets:
        fig.savefig(target)


if __name__ == '__main__':
    preview(*sys.argv[1:])
    print('written', *sys.argv[1:])
