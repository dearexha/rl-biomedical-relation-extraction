"""Result figures, built only from the report archives in reports/.

Run from anywhere:
    python figures/fig_results_make.py            writes five figures (PDF and PNG), tab_res_formats.tex, tab_res_comparisons.tex
                                                  and fig_results_data.json
    python figures/fig_results_make.py --with-label-first   the same, with the label-first loop in fig_res_formats and tab_res_comparisons
    python figures/fig_results_make.py --check    loads, verifies and prints every number; writes nothing

Every score is read from a summary.json inside an archive. Every interval is recomputed from the rows.jsonl of
the two models with the paired document bootstrap of fresh_reasoning/evaluation.py (compare): 2,000 resamples of
the 100 Dev documents, random.Random(3407), 50th and 1950th sorted difference. Where a report archive already
contains the comparison, the script requires its own result to be identical to it.
"""
import argparse
import hashlib
import json
import random
import re
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / 'reports'
SEEDS = (3407, 3408)
QUARTERS = (171, 342, 513, 682)

ARCHIVES = dict(
    plateau='reason_plateau_report.tar.gz',         # continued GRPO and its control: final report of the plateau run (BAF, 30 Nov)
    r1_3407='reason_grpo2_report.tar.gz',           # GRPO 1 of seed 3407, the first pass
    r2_3407='reason_loop3_3407_report.tar.gz',      # round 2
    r2_3408='reason_loop3_3408_report.tar.gz',
    r3_3407='reason_loop_round3_3407_report.tar.gz',  # round 3
    r3_3408='reason_loop_round3_3408_report.tar.gz',
    direct='split_report.tar.gz',                   # direct format, run of 13 November
    lf='lf_dev_scores.tar.gz',                      # label-first loop (Bender, packed 29 Nov)
    formats='reason_formats_report.tar.gz',         # the three formats under SFT and the untrained model
    vote='vote1_report.tar.gz',                     # four direct models on all training pairs and their vote
)
EXTRA = dict(  # further members to read, besides the Dev and final folders
    direct={'frozen/manifest.json', 'frozen/dev.PubTator', 'grpo_nokl_vs_control_3407.json', 'grpo_nokl_vs_control_3408.json'},
    r2_3407={'sft2_vs_sft1.json', 'grpo2_vs_control2_at_682.json', 'grpo2_vs_grpo1_at_682.json', 'grpo2_at_682_vs_grpo1_at_1364.json', 'loop3_comparison.json'},
    r2_3408={'sft2_vs_sft1.json', 'grpo2_vs_control2_at_682.json', 'grpo2_vs_grpo1_at_682.json', 'loop3_comparison.json'},
    r3_3407={'sft_vs_previous_sft.json', 'grpo_vs_control_at_682.json', 'grpo_vs_previous_grpo_at_682.json', 'rounds_vs_plain_grpo_same_updates.json',
             'loopn_comparison.json'},
    r3_3408={'sft_vs_previous_sft.json', 'grpo_vs_control_at_682.json', 'grpo_vs_previous_grpo_at_682.json', 'rounds_vs_plain_grpo_same_updates.json',
             'loopn_comparison.json'},
    formats={'formats_comparison.json'},
    vote={'vote1_report.json'},
)

# The palette of the introduction figure (fig_intro_drawio.py): GRPO blue, SFT grey, navy, ink, yellow accent.
BLUE, GREY, YELLOW, INK, RULE, NAVY = '#07529A', '#909085', '#EAB90C', '#1A1A1A', '#D9D9D4', '#14213D'
BLUE_FILL, GREY_FILL = '#E6EEF7', '#F1F1EE'
MARKER = {3407: 'o', 3408: 's', 3409: 'D', 3410: 'D', 'vote': 'X'}
SPLITS = (('dev', 'Dev'), ('test', 'Test'), ('bc8', 'BioCreative VIII'))


# ---------------------------------------------------------------- loading

MODELS = {}   # (archive key, folder) -> dict(summary, counts, ident)
FILES = {}    # (archive key, member) -> parsed json or text


def load_archives():
    for key, name in ARCHIVES.items():
        path = REPORTS / name
        if not path.exists():
            raise SystemExit(f'Missing archive: {path}')
        rows, summaries = {}, {}
        with tarfile.open(path) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                full = member.name[2:] if member.name.startswith('./') else member.name
                folder, _, base = full.rpartition('/')
                last = folder.rpartition('/')[2]
                if (last.startswith('dev_') and base in ('summary.json', 'rows.jsonl')) or (last.startswith('final_') and base == 'summary.json'):
                    data = tar.extractfile(member).read()
                    if base == 'summary.json':
                        summaries[folder] = json.loads(data)
                    else:
                        rows[folder] = per_document(data)
                elif full in EXTRA.get(key, ()):
                    data = tar.extractfile(member).read().decode('utf-8')
                    FILES[key, full] = json.loads(data) if full.endswith('.json') else data
        for folder, summary in summaries.items():
            counts, ident = rows.get(folder, (None, None))
            MODELS[key, folder] = dict(summary=summary, counts=counts, ident=ident)
    missing = [(k, f) for k, fs in EXTRA.items() for f in fs if (k, f) not in FILES]
    if missing:
        raise SystemExit(f'Missing archive members: {missing}')


def per_document(data):
    """True positives, false positives and false negatives per document, and a hash of the pairs and gold labels."""
    counts, ident = {}, []
    for line in data.decode('utf-8').splitlines():
        r = json.loads(line)
        gold, pred = r['true_label'] == 'Relation', r['decision'] == 'Relation'
        c = counts.setdefault(r['doc_id'], [0, 0, 0])
        c[0] += gold and pred
        c[1] += (not gold) and pred
        c[2] += gold and (not pred)
        ident.append(f"{r['pair_id']}|{r['doc_id']}|{r['true_label']}")
    return counts, hashlib.sha256('\n'.join(sorted(ident)).encode()).hexdigest()


def f1_of(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def model(ref):
    if ref not in MODELS:
        raise SystemExit(f'Not in the archives: {ref}')
    return MODELS[ref]


def score(ref):
    s = model(ref)['summary']
    return dict(f1=100 * s['biored_f1'], precision=100 * s['precision'], recall=100 * s['recall'], TP=s['TP'], FP=s['FP'], FN=s['FN'],
                invalid=s['invalid'], source=f'{ARCHIVES[ref[0]]}:{ref[1]}/summary.json')


# ---------------------------------------------------------------- which model is where

def plain_grpo(seed, step):
    """GRPO 1 trained further on half B outside the loop. Seed 3407: pass 1 is the rerun run, later passes the plateau run."""
    if seed == 3407 and step <= 682:
        return 'r1_3407', 'dev_r_grpo_bal_3407' + ('' if step == 682 else f'_step_{step}')
    return 'plateau', f'dev_p_grpo_{seed}_step_{step}'


def plain_control(seed, step):
    return 'plateau', f'dev_p_control_{seed}_step_{step}'


def steps_of(ref_of, seed):
    steps, n = [], 0
    while True:
        block = [682 * n + q for q in QUARTERS if ref_of(seed, 682 * n + q) in MODELS]
        if not block:
            return steps
        steps += block
        n += 1


def quarter(key, stem, step):
    return key, stem + ('' if step == 682 else f'_step_{step}')


def loop_model(kind, seed, rnd):
    """SFT k, GRPO k at update 682 or Control k at update 682 of the reasoning-first loop, k = 2 or 3."""
    name = dict(sft=f'dev_think_{seed}_epoch_1', grpo=f'dev_l_grpo_{seed}', control=f'dev_l_control_{seed}')[kind]
    return f'r{rnd}_{seed}', name


def sft1(seed):
    """SFT 1 of the reasoning-first loop. Its rows are in no local archive; the round-2 report carries its summary."""
    s = FILES[f'r2_{seed}', 'sft2_vs_sft1.json']['left']
    return dict(f1=100 * s['biored_f1'], precision=100 * s['precision'], recall=100 * s['recall'], TP=s['TP'], FP=s['FP'], FN=s['FN'],
                invalid=s['invalid'], source=f"{ARCHIVES[f'r2_{seed}']}:sft2_vs_sft1.json (left)")


FORMATS = {  # panel -> parent, control and GRPO within the first pass
    'reasoning': dict(title='Reasoning-first', parent=sft1,
                      control=lambda s, q: plain_control(s, q), grpo=lambda s, q: plain_grpo(s, q)),
    'label_first': dict(title='Label-first', parent=lambda s: score(('lf', f'seed_{s}/round1/dev_label_first_{s}_epoch_1')),
                        control=lambda s, q: quarter('lf', f'seed_{s}/round1/dev_f_control_{s}', q),
                        grpo=lambda s, q: quarter('lf', f'seed_{s}/round1/dev_f_grpo_{s}', q)),
    'direct': dict(title='Direct (earlier GRPO settings)', parent=lambda s: score(('direct', f'dev_anneal_{s}')),
                   control=lambda s, q: quarter('direct', f'dev_continued_{s}', q),
                   grpo=lambda s, q: quarter('direct', f'dev_grpo_nokl_{s}', q)),
}


def direct_half_a(seed):
    """Direct SFT on half A, one epoch: the same pairs, order and seed as SFT 1."""
    return 'direct', f'dev_direct_{seed}_epoch_1'


def final_models():
    """Models that were scored on the test sets. Dev is the score of the frozen checkpoint named in the report."""
    rows = []
    vote = FILES['vote', 'vote1_report.json']['results']
    rows.append(dict(label='Direct: vote of four', kind='sft', gap=False, points={'vote': dict(
        {split: 100 * vote[split]['vote']['biored_f1'] for split, _ in SPLITS}, step=None, source=f"{ARCHIVES['vote']}:vote1_report.json")}))
    members = {}
    for seed in (3407, 3408, 3409, 3410):
        name = f'A1_{seed}'
        point = {split: 100 * vote[split]['members'][name]['biored_f1'] for split, _ in SPLITS}
        for split in ('test', 'bc8'):   # the report against the evaluation folders of the same archive
            if abs(score(('vote', f'final_{split}_{name}'))['f1'] - point[split]) > 1e-9:
                raise SystemExit(f'Vote report and final_{split}_{name} disagree')
        members[seed] = dict(point, step=None, source=f"{ARCHIVES['vote']}:vote1_report.json, final_*_{name}/summary.json")
    rows.append(dict(label='Direct: single models', kind='sft', gap=True, points=members))
    for rnd in (2, 3):
        for kind, label in (('sft', f'SFT {rnd}'), ('control', f'Control {rnd}'), ('grpo', f'GRPO {rnd}')):
            points = {}
            for s in SEEDS:
                key = f'r{rnd}_{s}'
                comp = FILES[key, 'loop3_comparison.json' if rnd == 2 else 'loopn_comparison.json']
                name = dict(sft='sft2' if rnd == 2 else 'sft', control='l_control', grpo='l_grpo')[kind]
                frozen = comp['final_models'][name]
                dev_ref = loop_model('sft', s, rnd) if kind == 'sft' else quarter(key, f'dev_{name}_{s}', frozen['step'])
                if abs(score(dev_ref)['f1'] - 100 * frozen['dev']['biored_f1']) > 1e-9:
                    raise SystemExit(f'Frozen model and Dev folder disagree: {key} {name}')
                points[s] = dict(dev=score(dev_ref)['f1'], test=score((key, f'final_test_{name}'))['f1'], bc8=score((key, f'final_bc8_{name}'))['f1'],
                                 step=frozen['step'], source=f'{ARCHIVES[key]}:{dev_ref[1]}, final_test_{name}, final_bc8_{name}')
            rows.append(dict(label=label, kind=kind, gap=kind == 'grpo' and rnd == 2, points=points))
    return rows


def format_table():
    """The three formats under SFT on half A and the untrained model, as registered in the format report (Dev)."""
    f = FILES['formats', 'formats_comparison.json']
    rows = [dict(label='Untrained model, direct prompt', f1={SEEDS[0]: 100 * f['zero_shot']['biored_f1']}, delta={}, single=True)]
    for name, label in (('direct', 'Direct'), ('label_first', 'Label-first'), ('think', 'Reasoning-first')):
        delta = {}
        for s in SEEDS:
            c = f['deltas'].get(f'{name}_minus_direct_{s}')
            if c:
                delta[s] = (100 * c['delta'], 100 * c['document_bootstrap_95'][0], 100 * c['document_bootstrap_95'][1])
        rows.append(dict(label=label, f1={s: 100 * f['dev'][f'{name}_{s}']['biored_f1'] for s in SEEDS}, delta=delta, single=False))
    for s in SEEDS:   # the format report against the runs it imports
        if abs(rows[1]['f1'][s] - score(direct_half_a(s))['f1']) > 1e-9 or abs(rows[3]['f1'][s] - sft1(s)['f1']) > 1e-9:
            raise SystemExit('Format report disagrees with the direct run or the round-2 report')
    return rows


def format_table_tex(rows):
    lines = ['\\begin{tabular}{@{}lrrrr@{}}', '  \\toprule',
             '  & \\multicolumn{2}{c}{Dev F1} & \\multicolumn{2}{c}{Difference to direct} \\\\',
             '  \\cmidrule(lr){2-3}\\cmidrule(l){4-5}',
             '  Output format & ' + ' & '.join(f'Seed {s}' for s in SEEDS) + ' & ' + ' & '.join(f'Seed {s}' for s in SEEDS) + ' \\\\', '  \\midrule']
    for r in rows:
        if r['single']:
            lines.append(f"  {r['label']} & \\multicolumn{{2}}{{c}}{{{list(r['f1'].values())[0]:.2f}}} & -- & -- \\\\")
            lines.append('  \\midrule')
            continue
        delta = [('$%+.2f$ [$%+.2f$, $%+.2f$]' % r['delta'][s]) if s in r['delta'] else '--' for s in SEEDS]
        lines.append(f"  {r['label']} & " + ' & '.join(f"{r['f1'][s]:.2f}" for s in SEEDS) + ' & ' + ' & '.join(delta) + ' \\\\')
    return '\n'.join(lines + ['  \\bottomrule', '\\end{tabular}', ''])


# ---------------------------------------------------------------- paired document bootstrap

def dev_frame():
    manifest = FILES['direct', 'frozen/manifest.json']
    docs = sorted(set(re.findall(r'^(\d+)\|t\|', FILES['direct', 'frozen/dev.PubTator'], re.M)))
    unreachable = {}
    for key in manifest['scope']['dev']['unreachable']:
        unreachable[key[0]] = unreachable.get(key[0], 0) + 1
    return docs, unreachable


def check_rows(ref, docs, unreachable):
    m = model(ref)
    if m['counts'] is None:
        raise SystemExit(f'No rows.jsonl for {ref}')
    if not set(m['counts']) <= set(docs):
        raise SystemExit(f'Unknown documents in {ref}')
    tp, fp, fn = (sum(c[i] for c in m['counts'].values()) for i in range(3))
    fn += sum(unreachable.values())
    s = m['summary']
    if (tp, fp, fn) != (s['TP'], s['FP'], s['FN']):
        raise SystemExit(f'rows.jsonl and summary.json disagree for {ref}')
    return m


def compare(left, right, docs, unreachable):
    """right minus left, as in evaluation.compare. Returns difference and interval in F1 points."""
    l, r = check_rows(left, docs, unreachable), check_rows(right, docs, unreachable)
    if l['ident'] != r['ident']:
        raise SystemExit(f'Different pairs or gold labels: {left} and {right}')
    zero = [0, 0, 0]
    rng = random.Random(3407)
    deltas = []
    for _ in range(2000):
        chosen = rng.choices(docs, k=len(docs))
        u = sum(unreachable.get(d, 0) for d in chosen)
        totals = []
        for side in (r, l):
            tp = fp = fn = 0
            for d in chosen:
                c = side['counts'].get(d, zero)
                tp += c[0]
                fp += c[1]
                fn += c[2]
            totals.append(f1_of(tp, fp, fn + u))
        deltas.append(totals[0] - totals[1])
    deltas.sort()
    return dict(delta=r['summary']['biored_f1'] - l['summary']['biored_f1'], low=deltas[49], high=deltas[1949])


def comparison(left, right, frame, reported=None, from_report=False):
    """One row of the difference figure. `reported` names the comparison file of a report archive, if there is one."""
    if from_report:   # rows of one model are not local: take the registered result
        rep = FILES[reported]
        result = dict(delta=rep['delta'], low=rep['document_bootstrap_95'][0], high=rep['document_bootstrap_95'][1])
        origin = f'{ARCHIVES[reported[0]]}:{reported[1]} (not recomputed)'
    else:
        result = compare(left, right, *frame)
        origin = 'recomputed from rows.jsonl'
        if reported:
            rep = FILES[reported]
            same = all(abs(a - b) < 1e-12 for a, b in ((rep['delta'], result['delta']), (rep['document_bootstrap_95'][0], result['low']),
                                                       (rep['document_bootstrap_95'][1], result['high'])))
            if not same:
                raise SystemExit(f'Recomputed interval differs from {reported}')
            origin += f', identical to {ARCHIVES[reported[0]]}:{reported[1]}'
    return dict(delta=100 * result['delta'], low=100 * result['low'], high=100 * result['high'], origin=origin,
                left=left and f'{ARCHIVES[left[0]]}:{left[1]}', right=right and f'{ARCHIVES[right[0]]}:{right[1]}')


def all_comparisons(frame):
    groups = []

    def add(title, rows):
        groups.append(dict(title=title, rows=[dict(label=label, seeds={s: make(s) for s in SEEDS}) for label, make in rows]))

    add('GRPO minus its matched SFT control, reasoning-first', [
        ('Round 1', lambda s: comparison(plain_control(s, 682), plain_grpo(s, 682), frame)),
        ('Round 2', lambda s: comparison(loop_model('control', s, 2), loop_model('grpo', s, 2), frame, (f'r2_{s}', 'grpo2_vs_control2_at_682.json'))),
        ('Round 3', lambda s: comparison(loop_model('control', s, 3), loop_model('grpo', s, 3), frame, (f'r3_{s}', 'grpo_vs_control_at_682.json'))),
    ])
    add('GRPO minus its matched SFT control, other formats', [
        ('Label-first', lambda s: comparison(FORMATS['label_first']['control'](s, 682), FORMATS['label_first']['grpo'](s, 682), frame)),
        ('Direct (earlier settings)', lambda s: comparison(FORMATS['direct']['control'](s, 682), FORMATS['direct']['grpo'](s, 682), frame,
                                                           ('direct', f'grpo_nokl_vs_control_{s}.json'))),
    ])
    add('SFT of a round minus SFT of the previous round', [
        ('Round 2', lambda s: comparison(None, None, frame, (f'r2_{s}', 'sft2_vs_sft1.json'), from_report=True)),
        ('Round 3', lambda s: comparison(loop_model('sft', s, 2), loop_model('sft', s, 3), frame, (f'r3_{s}', 'sft_vs_previous_sft.json'))),
    ])
    add('GRPO of a round minus GRPO of the previous round', [
        ('Round 2', lambda s: comparison(plain_grpo(s, 682), loop_model('grpo', s, 2), frame, (f'r2_{s}', 'grpo2_vs_grpo1_at_682.json'))),
        ('Round 3', lambda s: comparison(loop_model('grpo', s, 2), loop_model('grpo', s, 3), frame, (f'r3_{s}', 'grpo_vs_previous_grpo_at_682.json'))),
    ])
    add('GRPO of a round minus continued GRPO, equal updates', [
        ('Round 2 (1,364 updates)', lambda s: comparison(plain_grpo(s, 1364), loop_model('grpo', s, 2), frame,
                                                         ('r2_3407', 'grpo2_at_682_vs_grpo1_at_1364.json') if s == 3407 else None)),
        ('Round 3 (2,046 updates)', lambda s: comparison(plain_grpo(s, 2046), loop_model('grpo', s, 3), frame,
                                                         (f'r3_{s}', 'rounds_vs_plain_grpo_same_updates.json'))),
    ])
    return groups


# ---------------------------------------------------------------- the numbers of every figure

def collect():
    frame = dev_frame()
    if len(frame[0]) != 100:
        raise SystemExit(f'Expected 100 Dev documents, found {len(frame[0])}')
    data = dict(long={}, formats={}, differences=all_comparisons(frame), final=final_models(), format_table=format_table())
    for s in SEEDS:
        data['long'][s] = dict(
            sft1=sft1(s), direct=score(direct_half_a(s)),
            grpo={step: score(plain_grpo(s, step)) for step in steps_of(plain_grpo, s)},
            control={step: score(plain_control(s, step)) for step in steps_of(plain_control, s)},
            rounds={1: score(plain_grpo(s, 682)), 2: score(loop_model('grpo', s, 2)), 3: score(loop_model('grpo', s, 3))})
    data['loop'] = {s: {1: dict(sft=sft1(s), control=score(plain_control(s, 682)), grpo=score(plain_grpo(s, 682)), plain=score(plain_grpo(s, 682))),
                        **{k: dict(sft=score(loop_model('sft', s, k)), control=score(loop_model('control', s, k)),
                                   grpo=score(loop_model('grpo', s, k)), plain=score(plain_grpo(s, 682 * k))) for k in (2, 3)}}
                    for s in SEEDS}
    data['loop_curves'] = {s: {1: dict(sft=sft1(s), grpo={q: score(plain_grpo(s, q)) for q in QUARTERS},
                                       control={q: score(plain_control(s, q)) for q in QUARTERS}),
                               **{k: dict(sft=score(loop_model('sft', s, k)),
                                          grpo={q: score(quarter(f'r{k}_{s}', f'dev_l_grpo_{s}', q)) for q in QUARTERS},
                                          control={q: score(quarter(f'r{k}_{s}', f'dev_l_control_{s}', q)) for q in QUARTERS})
                                  for k in (2, 3)}}
                           for s in SEEDS}
    for name, f in FORMATS.items():
        data['formats'][name] = {s: dict(parent=f['parent'](s), grpo={q: score(f['grpo'](s, q)) for q in QUARTERS},
                                         control={q: score(f['control'](s, q)) for q in QUARTERS}) for s in SEEDS}
    return data


def report(data):
    for s in SEEDS:
        d = data['long'][s]
        print(f"\nSeed {s}: reasoning-first, Dev F1 by update   [SFT 1 {d['sft1']['f1']:.2f}   {d['sft1']['source']}]")
        for arm in ('grpo', 'control'):
            print(f'  {arm:8s}', '  '.join(f"{step}: {v['f1']:.2f}" for step, v in d[arm].items()))
            print('           sources:', sorted({v['source'].split(':')[0] for v in d[arm].values()}))
        print('  loop    ', '  '.join(f"GRPO {k} at 682: {v['f1']:.2f}" for k, v in d['rounds'].items()))
        print(f"  direct SFT on half A: {d['direct']['f1']:.2f}   {d['direct']['source']}")
    for name, per_seed in data['formats'].items():
        print(f"\nFormat panel: {FORMATS[name]['title']}")
        for s, d in per_seed.items():
            print(f"  {s}  parent {d['parent']['f1']:.2f}   GRPO " + ' '.join(f"{v['f1']:.2f}" for v in d['grpo'].values())
                  + '   control ' + ' '.join(f"{v['f1']:.2f}" for v in d['control'].values()))
            print(f"        {d['parent']['source']} | {d['grpo'][682]['source']} | {d['control'][682]['source']}")
    print('\nDifferences on Dev at update 682 (right minus left), 95% paired document bootstrap')
    for g in data['differences']:
        print(' ', g['title'])
        for row in g['rows']:
            for s, c in row['seeds'].items():
                print(f"    {row['label']:26s} {s}  {c['delta']:+6.2f} [{c['low']:+6.2f}, {c['high']:+6.2f}]   {c['origin']}")
    print('\nFinal models: Dev / Test / BioCreative VIII   (checkpoint = the frozen best Dev checkpoint)')
    for row in data['final']:
        for who, p in row['points'].items():
            step = '' if p['step'] is None else f"checkpoint {p['step']}"
            print(f"  {row['label']:22s} {who!s:5s} {p['dev']:6.2f} {p['test']:6.2f} {p['bc8']:6.2f}   {step:15s} {p['source']}")
    print(f"\nFormats under SFT on half A (Dev)   {ARCHIVES['formats']}:formats_comparison.json")
    for r in data['format_table']:
        print(f"  {r['label']:32s}", '  '.join(f'{s}: {v:.2f}' for s, v in r['f1'].items()),
              '  ', '  '.join(f'{s}: {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]' for s, d in r['delta'].items()))


# ---------------------------------------------------------------- drawing
#
# Every figure is drawn at the width of the text block (WIDTH inches) and included with
# \includegraphics[width=\textwidth]{...}, so the font sizes below are the sizes on the page.
# Lines are labelled at their ends instead of in a legend wherever there is room.

WIDTH = 6.0


def style(plt):
    # Typography and strokes of the introduction figure (draw.io: Helvetica, rendered as Arial; outlines about 0.7).
    # Full frame and a light grid on both axes, as in the result figures of comparable theses.
    plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.bf': 'Arial:bold',
                         'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'axes.titlepad': 7, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                         'legend.fontsize': 8.5, 'pdf.fonttype': 42, 'svg.fonttype': 'path', 'axes.spines.top': True,
                         'axes.spines.right': True, 'axes.edgecolor': '#4A4A45', 'axes.linewidth': 0.7,
                         'xtick.color': '#4A4A45', 'ytick.color': '#4A4A45', 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
                         'xtick.major.size': 3, 'ytick.major.size': 3, 'axes.labelcolor': INK, 'text.color': INK,
                         'axes.grid': True, 'axes.grid.axis': 'both', 'grid.color': '#E3E3DE', 'grid.linewidth': 0.5,
                         'axes.axisbelow': True, 'legend.frameon': False, 'lines.solid_capstyle': 'round',
                         'lines.solid_joinstyle': 'round'})


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    return [json_ready(v) for v in value] if isinstance(value, (list, tuple)) else value


def end_label(ax, x, y, text, colour=INK, dy=0, size=8.5, weight='normal'):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords='offset points', ha='left', va='center', fontsize=size, color=colour, weight=weight,
                annotation_clip=False)


def update_axis(ax, last, step=682, label='Updates on half B (one pass = 682 updates)'):
    ticks = list(range(0, last + 1, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{x:,}' for x in ticks])
    ax.set_xlim(-40, last + 40)
    if label:
        ax.set_xlabel(label)


def curve(d, arm, metric='f1'):
    return [0] + list(d[arm]), [d['sft1'][metric]] + [v[metric] for v in d[arm].values()]


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def seed_band(ax, series, colour, lw=1.8, ms=3.8, z=3, show_alone=True):
    """Mean of the seeds as a bold line with a marker at every scored checkpoint, and every seed as a thin light line
    behind it. Where only one seed has scores (the other stopped by its plateau rule), that seed continues as a thin
    dashed line with open markers, unless show_alone is False: then the arm ends with its last mean point.
    series: {seed: (xs, ys)}. Returns (x, y) of the last mean point and, if any, the seed that continues alone with its end."""
    vals = {s: dict(zip(xs, ys)) for s, (xs, ys) in series.items()}
    common = sorted(set.intersection(*(set(v) for v in vals.values())))
    mid = [mean(v[x] for v in vals.values()) for x in common]
    for v in vals.values():
        xs = [x for x in sorted(v) if x <= common[-1]]
        ax.plot(xs, [v[x] for x in xs], color=colour, lw=0.7, alpha=0.45, zorder=z - 1)
    ax.plot(common, mid, color=colour, lw=lw, marker='o', ms=ms, mfc=colour, mec='white', mew=0.6, zorder=z)
    alone = None
    for s, v in vals.items():
        tail = [x for x in sorted(v) if x >= common[-1]]
        if len(tail) > 1 and show_alone:
            ax.plot(tail, [v[x] for x in tail], color=colour, lw=lw * 0.7, ls=(0, (3, 1.5)), marker='o', ms=ms * 0.85, mfc='white',
                    mec=colour, mew=0.9, zorder=z)
            alone = (s, tail[-1], v[tail[-1]])
    return (common[-1], mid[-1]), alone


def seed_dots(ax, x, values, colour, vertical=True, ms=3.6, z=5):
    """The single seeds of one point as small dots (two seeds give no meaningful spread estimate)."""
    if vertical:
        ax.plot([x] * len(values), values, ls='', marker='o', ms=ms, mfc=colour, mec='white', mew=0.5, alpha=0.75, zorder=z)
    else:
        ax.plot(values, [x] * len(values), ls='', marker='o', ms=ms, mfc=colour, mec='white', mew=0.5, alpha=0.9, zorder=z)


def band_note(ax, x, y, ha='left'):
    ax.text(x, y, 'bold line: mean of the two seeds   thin lines: single seeds', fontsize=7.5, color='#6B6B64', ha=ha, va='center')


def draw_long_shared(plt, Line2D, data):
    """The same figure with one x axis for both panels (the loop panel then runs to 4,774 like the upper one)."""
    return draw_long(plt, Line2D, data, shared_x=True)


def draw_long(plt, Line2D, data, shared_x=False):
    """RQ3: continued GRPO (upper panel) and the loop (lower panel) on one axis of cumulative GRPO updates on half B."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 6.8), sharey=True)   # own x axis per panel: the loop ends at 2,046
    long, curves = data['long'], data['loop_curves']
    last = max(max(long[s]['grpo']) for s in SEEDS)
    soft = '#6B6B64'
    for ax in (top, bottom):
        ax.set_ylabel('Dev F1')
        ax.set_ylim(33, 72)
        ax.tick_params(axis='x', labelbottom=True)   # tick values on both panels: they share one axis

    # (a) GRPO 1 and its control trained further, pass after pass
    ends = {}
    for arm, colour, lw in (('grpo', BLUE, 2.0), ('control', GREY, 1.5)):
        ends[arm] = seed_band(top, {s: curve(long[s], arm) for s in SEEDS}, colour, lw=lw)
    top.text(last, 64.5, 'GRPO', fontsize=9, color=BLUE, weight='bold', ha='right', va='center')
    # the control label sits just right of where the grey line ends (the single seed that ran longest, else the mean)
    (cx, cy), alone = ends['control']
    if alone:
        cx, cy = alone[1], alone[2]
    top.text(cx + 80, cy, 'SFT control', fontsize=9, color=soft, weight='bold', ha='left', va='center')
    top.set_title('(a) Continued training on half B: GRPO and its SFT control')
    top.set_xlabel('Training updates on half B (one pass = 682 updates)')

    # (b) every round starts again from its own SFT model and gets 682 updates
    rounds = sorted(curves[SEEDS[0]])
    plain_mean = {}
    for step in long[SEEDS[0]]['grpo']:
        if step <= 682 * rounds[-1] and all(step in long[s]['grpo'] for s in SEEDS):
            plain_mean[step] = mean(long[s]['grpo'][step]['f1'] for s in SEEDS)
    start = mean(long[s]['sft1']['f1'] for s in SEEDS)
    bottom.plot([0] + list(plain_mean), [start] + list(plain_mean.values()), color=BLUE, lw=1.3, ls=(0, (4, 2)), alpha=0.6, zorder=2)
    for k in rounds:
        offset = 682 * (k - 1)
        if k > 1:
            bottom.axvline(offset, color='#BDBDB6', lw=0.8, ls=(0, (2, 2)), zorder=1)
        for arm, colour, lw in (('grpo', BLUE, 2.0), ('control', GREY, 1.5)):
            series = {s: ([offset] + [offset + q for q in QUARTERS], [curves[s][k]['sft']['f1']] + [curves[s][k][arm][q]['f1'] for q in QUARTERS])
                      for s in SEEDS}
            seed_band(bottom, series, colour, lw=lw)
        sft = [curves[s][k]['sft']['f1'] for s in SEEDS]
        bottom.plot(offset, mean(sft), ls='', marker='o', ms=7.5, mfc='white', mec=GREY, mew=1.4, zorder=6)
        bottom.annotate(f'SFT {k}', (offset, min(sft)), xytext=(6, -10), textcoords='offset points', ha='left', va='center', fontsize=8.5, color=soft)
        bottom.text(offset + 341, 69.5, f'Round {k}', ha='center', va='center', fontsize=9, color=INK, weight='bold')
    end = 682 * rounds[-1]
    x = end + 90   # labels in the empty region right of round 3, each at the height where its lines end
    bottom.text(x, plain_mean[end] + 2.2, 'Continued GRPO\n(mean of seeds)', fontsize=8.5, color=BLUE, alpha=0.85, ha='left', va='center',
                linespacing=1.0)
    bottom.text(x, mean(curves[s][rounds[-1]]['grpo'][682]['f1'] for s in SEEDS) - 1.5, 'GRPO\n(per round)', fontsize=9, color=BLUE,
                weight='bold', ha='left', va='center', linespacing=1.0)
    bottom.text(x, mean(curves[s][rounds[-1]]['control'][682]['f1'] for s in SEEDS) - 1.5, 'SFT control\n(per round)', fontsize=9, color=soft,
                weight='bold', ha='left', va='center', linespacing=1.0)
    loop_last = last if shared_x else 682 * (rounds[-1] + 1)   # own axis: one pass of room right of round 3 for the labels
    bottom.text(loop_last, 35.0, 'round 4 not run', fontsize=7.5, color='#8A8A85', style='italic', ha='right', va='center')
    bottom.set_title('(b) The loop: iterative training with SFT restarts')
    update_axis(top, last, label=None)
    update_axis(bottom, loop_last, label='Cumulative training updates on half B (one pass = one round = 682 updates)')
    fig.tight_layout(h_pad=1.4)
    return fig


def draw_pr(plt, Line2D, data):
    """Precision and recall over the updates, for continued GRPO and its control."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    long = data['long']
    last = max(max(long[s]['grpo']) for s in SEEDS)
    for ax, metric, title in zip(axes, ('precision', 'recall'), ('(a) Precision', '(b) Recall')):
        for arm, colour, lw in (('grpo', BLUE, 1.8), ('control', GREY, 1.4)):
            seed_band(ax, {s: curve(long[s], arm, metric) for s in SEEDS}, colour, lw=lw, ms=3.2)
        ax.set_title(title)
        update_axis(ax, last, step=1364, label=None)
    axes[0].set_ylabel('Dev, %')
    axes[0].set_ylim(20, 92)
    fig.supxlabel('Updates on half B', fontsize=9, y=0.12)
    handles = [Line2D([], [], color=BLUE, lw=1.8, marker='o', ms=3.5, mec='white', label='Continued GRPO'),
               Line2D([], [], color=GREY, lw=1.4, marker='o', ms=3.5, mec='white', label='Matched SFT control'),
               Line2D([], [], color=GREY, lw=0.7, alpha=0.6, label='single seeds')]
    fig.legend(handles=handles, loc='lower center', ncol=3, columnspacing=1.8, handlelength=2.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def draw_pr_simple(plt, Line2D, data):
    """Precision and recall as before the style of the other figures was changed: one thin line per seed and arm, no
    markers, no mean, left and bottom axes only, horizontal grid only."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True)
    long = data['long']
    last = max(max(long[s]['grpo']) for s in SEEDS)
    for ax, metric, title in zip(axes, ('precision', 'recall'), ('Precision', 'Recall')):
        for s in SEEDS:
            for arm, colour in (('grpo', BLUE), ('control', GREY)):
                xs, ys = curve(long[s], arm, metric)
                ax.plot(xs, ys, color=colour, lw=1.5, zorder=3)
        ax.set_title(title)
        update_axis(ax, last, step=1364, label=None)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False, axis='x')
    axes[0].set_ylabel('Dev, %')
    axes[0].set_ylim(20, 90)
    fig.supxlabel('Updates on half B', fontsize=9, y=0.11)
    handles = [Line2D([], [], color=BLUE, lw=1.8, label='Continued GRPO'), Line2D([], [], color=GREY, lw=1.8, label='Matched SFT control')]
    fig.legend(handles=handles, loc='lower center', ncol=2, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def draw_test(plt, Line2D, data):
    """The gap to the direct models: final models on the test set and on BioCreative VIII."""
    keep = ['Direct: vote of four', 'Direct: single models', 'GRPO 3', 'Control 3', 'SFT 3']
    names = {'Direct: vote of four': 'Direct, vote of four', 'Direct: single models': 'Direct, single models', 'GRPO 3': 'Reasoning-first, GRPO 3',
             'Control 3': 'Reasoning-first, control 3', 'SFT 3': 'Reasoning-first, SFT 3'}
    colour = {'Direct: vote of four': NAVY, 'Direct: single models': NAVY, 'GRPO 3': BLUE, 'Control 3': GREY, 'SFT 3': GREY_FILL}
    rows = sorted((r for r in data['final'] if r['label'] in keep), key=lambda r: keep.index(r['label']))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    for ax, (split, title) in zip(axes, (('test', '(a) Test'), ('bc8', '(b) BioCreative VIII'))):
        for i, r in enumerate(rows):
            values = [p[split] for p in r['points'].values()]
            m = mean(values)
            ax.barh(-i, m, height=0.6, color=colour[r['label']], edgecolor=GREY if r['label'] == 'SFT 3' else 'none', lw=0.8, zorder=2)
            if len(values) > 1:
                seed_dots(ax, -i, values, '#B9B9B2' if r['label'] in ('Direct: vote of four', 'Direct: single models', 'GRPO 3') else INK,
                          vertical=False, ms=3.4)
            ax.text(max(values) + 1.5, -i, f'{m:.1f}', va='center', ha='left', fontsize=8.5, color=INK)
        ax.set_title(title)
        ax.set_xlim(0, 94)
        ax.set_xticks(range(0, 91, 20))
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('F1')
    axes[0].set_yticks([-i for i in range(len(rows))])
    axes[0].set_yticklabels([names[r['label']] for r in rows])
    axes[0].set_ylim(-len(rows) + 0.4, 0.6)
    fig.tight_layout()
    return fig


def draw_loop(plt, Line2D, data):
    """RQ1 and RQ3 in one chart: SFT, control and GRPO of every round, and continued GRPO after the same updates."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    loop = data['loop']
    rounds = (1, 2, 3)
    arms = (('plain', BLUE, '--', 'o', 'white'), ('grpo', BLUE, '-', 'o', BLUE), ('control', GREY, '-', 's', GREY), ('sft', GREY, ':', 'o', 'white'))
    means = {arm: [mean(loop[s][k][arm]['f1'] for s in SEEDS) for k in rounds] for arm, *_ in arms}
    ax.fill_between(rounds, means['control'], means['grpo'], color=BLUE_FILL, lw=0, zorder=1)
    for k, lo, hi in zip(rounds, means['control'], means['grpo']):
        last_round = k == rounds[-1]
        ax.text(k + (-0.08 if last_round else 0.08), (lo + hi) / 2, f'+{hi - lo:.1f}', ha='right' if last_round else 'left', va='center',
                fontsize=9.5, color=BLUE, weight='bold', zorder=6)
    offsets = dict(plain=0.035, grpo=-0.035, control=0.035, sft=-0.035)   # whiskers side by side where the means are close
    for arm, colour, ls, marker, face in arms:
        if arm == 'plain':   # equal to GRPO 1 in round 1, so only its line and the markers of rounds 2 and 3
            ax.plot(rounds, means[arm], color=colour, lw=1.4, ls=ls, zorder=3)
            ax.plot(rounds[1:], means[arm][1:], ls='', marker=marker, ms=6.5, mfc=face, mec=colour, mew=1.3, zorder=4)
            for k in rounds[1:]:
                seed_dots(ax, k + offsets[arm], [loop[s][k][arm]['f1'] for s in SEEDS], colour, z=2)
            continue
        ax.plot(rounds, means[arm], color=colour, lw=2.0, ls=ls, zorder=3)
        ax.plot(rounds, means[arm], ls='', marker=marker, ms=6.5, mfc=face, mec=colour, mew=1.3, zorder=4)
        for k in rounds:
            seed_dots(ax, k + offsets[arm], [loop[s][k][arm]['f1'] for s in SEEDS], colour, z=2)
    x = rounds[-1] + 0.12
    labels = (('plain', 'Continued GRPO,\nsame number of updates', BLUE, 'normal', 8), ('grpo', 'GRPO of the round', BLUE, 'bold', -4),
              ('control', 'SFT control of the round', '#55554F', 'bold', 6), ('sft', 'SFT model of the round', '#55554F', 'normal', -8))
    for arm, text, colour, weight, dy in labels:
        ax.annotate(text, (x, means[arm][-1]), xytext=(4, dy), textcoords='offset points', ha='left', va='center', fontsize=9, color=colour,
                    weight=weight, linespacing=1.0, annotation_clip=False)
    ax.annotate('large markers: mean of the two seeds\nsmall dots: single seeds', (x, 36), xytext=(4, 0), textcoords='offset points', ha='left',
                va='center', fontsize=7.5, color='#6B6B64', linespacing=1.1, annotation_clip=False)
    ax.set_xticks(rounds)
    ax.set_xticklabels([f'Round {k}\n{682 * k:,} updates' for k in rounds], linespacing=1.15)
    ax.set_xlim(0.85, 3.1)
    ax.set_ylim(33, 70)
    ax.set_ylabel('Dev F1')
    fig.subplots_adjust(left=0.1, right=0.64, bottom=0.17, top=0.97)   # the line labels sit in the right margin
    return fig


def draw_formats(plt, Line2D, data):
    """RQ2: where GRPO and its control end after one pass, per format, from the SFT model they start from."""
    order = [n for n in ('reasoning', 'label_first', 'direct') if n in data['formats']]
    names = dict(reasoning='Reasoning-first\n(round 1)', label_first='Label-first\n(round 1)', direct='Direct\n(earlier GRPO settings)')
    fig, ax = plt.subplots(figsize=(WIDTH, 0.95 * len(order) + 1.3))
    untrained = [r for r in data['format_table'] if r['single']][0]
    zero = list(untrained['f1'].values())[0]
    ax.axvline(zero, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(zero + 0.6, len(order) - 0.45, f'untrained model ({zero:.1f})', fontsize=8.5, color=INK, va='center')
    for y, name in zip(range(len(order) - 1, -1, -1), order):
        per_seed = data['formats'][name]
        parents = [d['parent']['f1'] for d in per_seed.values()]
        start = mean(parents)
        for arm, colour, lane, va in (('grpo', BLUE, 0.15, 'bottom'), ('control', GREY, -0.15, 'top')):
            values = [d[arm][682]['f1'] for d in per_seed.values()]
            end = mean(values)
            ax.annotate('', xy=(end, y + lane), xytext=(start, y + lane),
                        arrowprops=dict(arrowstyle='-|>', color=colour, lw=1.8, mutation_scale=11, shrinkA=0, shrinkB=0), zorder=3)
            seed_dots(ax, y + lane, values, colour, vertical=False, ms=3.2)
            ax.text(end, y + lane + (0.14 if va == 'bottom' else -0.14), f'{end:.1f}', ha='center', va=va, fontsize=8.5,
                    color=BLUE if arm == 'grpo' else '#55554F', weight='bold' if arm == 'grpo' else 'normal')
        ax.plot(start, y, ls='', marker='o', ms=8, mfc='white', mec=GREY, mew=1.5, zorder=4)
        ax.text(start - 1.0, y, f'{start:.1f}', ha='right', va='center', fontsize=8.5, color='#55554F')
    ax.set_yticks(range(len(order) - 1, -1, -1))
    ax.set_yticklabels([names[n] for n in order], linespacing=1.1)
    ax.tick_params(axis='y', length=0)
    ax.grid(False, axis='y')
    ax.set_ylim(-0.65, len(order) - 0.25)
    ax.set_xlim(25, 88)
    ax.set_xlabel('Dev F1 (arrows end at the mean of the two seeds; dots: single seeds)')
    handles = [Line2D([], [], ls='', marker='o', ms=7, mfc='white', mec=GREY, mew=1.5, label='SFT model (start)'),
               Line2D([], [], color=GREY, lw=1.8, label='SFT control after one pass'),
               Line2D([], [], color=BLUE, lw=1.8, label='GRPO after one pass')]
    fig.legend(handles=handles, loc='lower center', ncol=3, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def comparisons_tex(groups):
    """All differences with their intervals, for the table that replaces the interval figures."""
    def num(v):
        return f'$-${abs(v):.2f}' if v < 0 else f'{v:.2f}'

    def cell(c):
        sign = '$-$' if c['delta'] < 0 else '$+$'
        return f"{sign}{abs(c['delta']):.2f} [{num(c['low'])}, {num(c['high'])}]"

    lines = [r'\begin{tabular}{@{}lllc@{}}', r'  \toprule', r'  Comparison & Seed 3407 & Seed 3408 & Consistent \\', r'  \midrule']
    for g in groups:
        title = g['title']
        if title.endswith('other formats') and all(r['label'].startswith('Direct') for r in g['rows']):
            title = 'GRPO minus its matched SFT control, direct format'
        lines.append(r'  \multicolumn{4}{@{}l}{\emph{' + title + r'}} \\')
        for r in g['rows']:
            c = [r['seeds'][s] for s in SEEDS]
            same = all(x['low'] > 0 for x in c) or all(x['high'] < 0 for x in c)
            lines.append(r'  \quad ' + f"{r['label']} & {cell(c[0])} & {cell(c[1])} & {'yes' if same else 'no'}" + r' \\')
    return '\n'.join(lines + [r'  \bottomrule', r'\end{tabular}', ''])


FIGURES = dict(fig_res_loop=draw_loop, fig_res_long=draw_long, fig_res_formats=draw_formats, fig_res_pr=draw_pr, fig_res_pr_simple=draw_pr_simple)
# draw_test (fig_res_test, final models against the direct models) is not built: left out for now.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='verify and print the numbers, build the figures in memory, write nothing')
    parser.add_argument('--with-label-first', action='store_true', help='include the label-first loop in fig_res_formats and tab_res_comparisons')
    args = parser.parse_args()
    load_archives()
    data = collect()
    report(data)
    if not args.with_label_first:
        del data['formats']['label_first']
        for group in data['differences']:
            group['rows'] = [row for row in group['rows'] if row['label'] != 'Label-first']
        data['differences'] = [g for g in data['differences'] if g['rows']]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style(plt)
    locked = []
    for name, draw in FIGURES.items():
        fig = draw(plt, Line2D, data)
        if not args.check:
            for target, options in ((HERE / f'{name}.pdf', {}), (HERE / f'{name}.png', dict(dpi=220))):
                try:
                    fig.savefig(target, **options)
                    print('wrote', target)
                except PermissionError:
                    locked.append(target.name)
                    print('NOT WRITTEN (open in another program):', target)
        plt.close(fig)
    table = format_table_tex(data['format_table'])
    if not args.check:
        (HERE / 'tab_res_formats.tex').write_text(table)
        (HERE / 'tab_res_comparisons.tex').write_text(comparisons_tex(data['differences']))
        print('wrote', HERE / 'tab_res_comparisons.tex')
        (HERE / 'fig_results_data.json').write_text(json.dumps(json_ready(data), indent=1))
        print('wrote', HERE / 'tab_res_formats.tex')
        print('wrote', HERE / 'fig_results_data.json')
    if locked:
        raise SystemExit(f'Close these files and run again: {locked}')


if __name__ == '__main__':
    main()
