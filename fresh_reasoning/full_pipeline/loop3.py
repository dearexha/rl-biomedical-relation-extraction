"""Second round of the reasoning loop on half A (loop 2', registered 2026-11-22).

One run per seed. The first round is imported, never retrained: SFT 1 on half A (stage-0 explanations) and the
seed's first GRPO run on half B. The teacher is that GRPO run's checkpoint with the highest Dev F1 among updates
171/342/513/682. It answers the pairs of half A; where it is right its explanation replaces the stage-0 one.
SFT 2 restarts from the original model on these explanations of half A, with everything else as in SFT 1, so half B
stays held out. A signal probe gates GRPO 2 on half B and yields the targets of its matched SFT control. The final
models are frozen from Dev, then evaluated once on Test and BC8.

Seed 3407: SFT 1 from loop part 1, GRPO 1 = the GRPO rerun, teacher samples of half A imported from loop part 2.
Seed 3408: SFT 1 and pass 1 of GRPO from the plateau run; the teacher samples of half A are drawn here.
"""
import json
import shutil
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import compare, completed
from .data import checked
from .loop2 import bookkeeping, same_data, union_trace

KINDS = ('l_grpo', 'l_control')
MODELS = ('sft2',) + KINDS
FINAL_KEYS = ('TP', 'FP', 'FN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')
FIRST_RUN = {3407: ('grpo_rerun', 'r_grpo_bal'), 3408: ('plateau', 'p_grpo')}
SFT1_RUN = {3407: 'part1', 3408: 'plateau'}


# ---- pure logic (covered by loop3_checks) ----

def best_step(f1, last):
    """Highest Dev F1 among scored checkpoints up to `last`; the earliest on ties; None if nothing is scored."""
    steps = [s for s in f1 if s <= last]
    return min(steps, key=lambda s: (-f1[s], s)) if steps else None


def first_round_dev(run_dir, kind, seed, step, last):
    """Dev folder of one checkpoint of a first-round trajectory, in the naming of the run that scored it."""
    if kind == 'r_grpo_bal':
        return run_dir / (f'dev_{kind}_{seed}' if step == last else f'dev_{kind}_{seed}_step_{step}')
    return run_dir / f'dev_{kind}_{seed}_step_{step}'


def first_round_control_dev(runs, seed, step):
    """Dev folder of the first-round matched control at a scored point (part 1 for 3407, the plateau run for 3408)."""
    if seed == 3407:
        return runs['part1'] / (f'dev_r_control_{seed}' if step == 682 else f'dev_r_control_{seed}_step_{step}')
    return runs['plateau'] / f'dev_p_control_{seed}_step_{step}'


def sft1_rows(rows_a, traces):
    """SFT targets of half A for a trace set, in frozen order."""
    by = {t['pair_id']: t for t in traces}
    require([t['pair_id'] for t in traces] == [r['pair_id'] for r in rows_a], 'Traces do not cover half A exactly, in order')
    return [dict(r, reasoning=by[r['pair_id']]['reasoning'], trace_source=by[r['pair_id']]['source']) for r in rows_a]


def same_except_explanations(a, b):
    """Two target lists differ only in the explanation text and its source label."""
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ('reasoning', 'trace_source')} for r in rows]
    return strip(a) == strip(b)


def dev_points(run, seed, kind, checkpoints):
    """step -> Dev folder (or None if skipped after a behaviour stop) of one continuation in this run."""
    out = {}
    for step in checkpoints:
        folder = run / (f'dev_{kind}_{seed}' if step == checkpoints[-1] else f'dev_{kind}_{seed}_step_{step}')
        if (folder / 'completed.json').exists():
            out[step] = folder
        else:
            require((run / (folder.name + '_skipped.json')).exists(), f'Dev evaluation missing for {kind} step {step}')
            out[step] = None
    return out


# ---- stages ----

def policy(run):
    from .rlcore import reason_policy
    rp = reason_policy(run)
    require(rp.get('experiment') == 'loop3', 'Not a loop-3 run')
    return rp


def imported(run):
    receipt = load(run / 'loop3_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def source_runs(run):
    receipt = imported(run)
    return {name: Path(path) for name, path in receipt['runs'].items()}


def teacher_adapter(run):
    receipt = imported(run)
    require(artifacts(run / 'teacher/adapter') == receipt['teacher']['adapter'], 'Teacher adapter changed')
    return run / 'teacher/adapter'


def journal(folder, run_manifest):
    from .convert import journal_reference
    return journal_reference(folder, run_manifest)


def loop3_import(run):
    from .rlcore import part_rows
    from .train import epoch_folder, verify_epoch
    request = load(run / 'request.json')
    plateau = Path(request['recover_from'])
    require(not (run / 'loop3_import.json').exists(), 'Preserve existing import')
    fm, _ = checked(run)
    rp = policy(run)
    seed = rp['seed']
    require(seed == request['seed'] and seed in FIRST_RUN, 'Unregistered seed for loop 3')
    pi = load(plateau / 'plateau_import.json')
    runs = dict(part1=Path(pi['part1_run']), grpo_rerun=Path(pi['grpo_rerun']), part2=Path(pi['part2_run']), plateau=plateau)
    manifests = {}
    for name, source in runs.items():
        m = load(source / 'frozen/manifest.json')
        for file, digest in m['files'].items():
            require(sha(source / 'frozen' / file) == digest, f'{name} run input changed: {file}')
        require(same_data(fm, m), f'New freeze differs from the {name} data; stop')
        require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs: ' + name)
        require(load(run / 'split.json')['documents'] == load(source / 'split.json')['documents'], 'Document split differs: ' + name)
        manifests[name] = sha(source / 'frozen/manifest.json')
    rows_a = part_rows(run, 'A')

    # Stage-0 explanations of half A: SFT 1's targets, and the explanations a pair keeps where the teacher fails.
    part1 = runs['part1']
    m0 = load(part1 / 'traces/stage0_A/manifest.json')
    require(sha(part1 / 'traces/stage0_A/traces.json') == m0['traces_sha256'], 'Part-1 stage-0 traces changed')
    traces0 = load(part1 / 'traces/stage0_A/traces.json')
    folder0 = run / 'traces/stage0_A'
    require(not folder0.exists(), 'Preserve existing traces')
    save(folder0 / 'traces.json', traces0)
    save(folder0 / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder0 / 'traces.json'),
         imported_from=str(part1 / 'traces/stage0_A'), source_traces_sha256=m0['traces_sha256'], origin=m0['origin'], stats=m0['stats'],
         acceptance=m0['acceptance']))
    expected_sft1 = sft1_rows(rows_a, traces0)

    # SFT 1 of this seed: trained on exactly these targets, in this order.
    sft1_run = runs[SFT1_RUN[seed]]
    ep1 = epoch_folder(sft1_run, 'think', seed, 1)
    proof1 = load(ep1 / 'completed.json')
    verify_epoch(sft1_run / f'train_think_{seed}', 1, proof1['signature'])
    sig1 = proof1['signature']
    require(sig1['arm'] == 'think' and sig1['seed'] == seed and sig1['targets'] == sha(sft1_run / 'targets_reason/manifest.json'),
            'SFT 1 was not trained on its run\'s reasoning targets')
    require(load(sft1_run / 'targets_reason/train.json') == expected_sft1, 'SFT 1 targets are not the stage-0 explanations of half A')
    sft1 = dict(run=str(sft1_run), adapter=proof1['adapter'], order_sha256=sha(ep1 / 'order.json'), training_signature=sig1,
                dev=journal(sft1_run / f'dev_think_{seed}_epoch_1', fm))

    # Teacher: best Dev checkpoint of the seed's first GRPO run on the registered grid.
    source_name, kind = FIRST_RUN[seed]
    first = runs[source_name]
    if seed == 3408:
        require((first / f'plateau_{kind}_{seed}_pass_1.json').exists(),
                'Pass 1 of the seed\'s first GRPO run is not decided yet; submit this seed after it')
    train1 = first / f'train_{kind}_{seed}'
    require(load(train1 / 'signature.json')['parent'] == proof1['adapter'], 'First GRPO run was not trained from this SFT 1')
    points, last = rp['teacher']['points'], rp['teacher']['points'][-1]
    scored = {}
    for step in points:
        folder = first_round_dev(first, kind, seed, step, last)
        if (folder / 'completed.json').exists():
            scored[step] = journal(folder, fm)
        else:
            require((first / (folder.name + '_skipped.json')).exists(), f'First-round checkpoint {step} is neither scored nor skipped')
    step = best_step({s: j['biored_f1'] for s, j in scored.items()}, last)
    require(step is not None, 'No scored checkpoint in the first GRPO run')
    export = train1 / 'exports' / f'step_{step}'
    proof = load(export / 'completed.json')
    require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'Teacher checkpoint changed')
    require(not (run / 'teacher').exists(), 'Preserve existing teacher')
    shutil.copytree(export / 'adapter', run / 'teacher/adapter')
    require(artifacts(run / 'teacher/adapter') == proof['adapter'], 'Teacher copy differs')
    teacher = dict(rule=rp['teacher']['rule'], step=step, source=str(export), adapter=proof['adapter'], scored=scored,
                   dev=scored[step], first_run=source_name, first_kind=kind)

    # Schedule of half B: the one the first GRPO run used, so GRPO 2 sees the same prompts in the same order.
    require(load(run / 'schedules' / f'B_{seed}.json') == load(first / 'schedules' / f'B_{seed}.json'), 'Half-B schedule differs from the first GRPO run')

    # Seed 3407: the teacher's samples of half A were drawn in loop part 2 with this teacher; import them.
    distilled = None
    if seed == 3407:
        part2 = runs['part2']
        r2, d2 = load(part2 / 'loop2_import.json'), load(part2 / 'distill_A.json')
        require(r2['teacher']['step'] == step and r2['teacher']['adapter'] == proof['adapter'] and d2['teacher'] == proof['adapter'],
                'Loop part 2 distilled with another teacher')
        require(d2['groups_sha256'] == sha(part2 / 'distill_A_groups.json') and d2['part'] == 'A', 'Part-2 distillation output changed')
        groups = load(part2 / 'distill_A_groups.json')
        require([g['pair_id'] for g in groups] == [r['pair_id'] for r in rows_a], 'Part-2 distillation does not cover half A exactly')
        require(all(len(g['samples']) == rp['distillation']['samples'] for g in groups), 'Part-2 distillation drew another number of samples')
        save(run / 'distill_A_groups.json', groups)
        n = sum(len(g['samples']) for g in groups)
        save(run / 'distill_A.json', dict(part='A', pairs=len(rows_a), groups_sha256=sha(run / 'distill_A_groups.json'), sources=sources(),
             data=sha(run / 'frozen/manifest.json'), teacher=proof['adapter'], imported_from=str(part2 / 'distill_A_groups.json'),
             source_receipt=d2, invalid_sample_fraction=d2['invalid_sample_fraction'],
             predicted_relation_share=d2['predicted_relation_share'], mean_sample_tokens=d2['mean_sample_tokens'], samples=n))
        distilled = dict(imported_from=str(part2), source_groups_sha256=d2['groups_sha256'])

    save(run / 'loop3_import.json', dict(protocol=rp['protocol'], seed=seed, runs={k: str(v) for k, v in runs.items()},
        sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'), frozen_manifests=manifests,
        stage0_A=dict(sha256=sha(folder0 / 'traces.json'), source_sha256=m0['traces_sha256'], stats=m0['stats']),
        sft1=sft1, teacher=teacher, distillation_imported=distilled, half_b_schedule_sha256=sha(run / 'schedules' / f'B_{seed}.json'),
        data_files_identical=True, split_identical=True, nothing_retrained=True))
    print('LOOP3_IMPORT', json.dumps(dict(seed=seed, teacher_step=step, teacher_dev={s: round(j['biored_f1'], 4) for s, j in scored.items()},
          distillation='imported' if distilled else 'drawn here')), flush=True)


def distill(run):
    """The teacher answers every pair of half A 8 times at temperature 1 (skipped where the samples were imported)."""
    from .reason_stages import make_sampler
    from .rlcore import part_rows
    checked(run)
    rp = policy(run)
    receipt = run / 'distill_A.json'
    if receipt.exists():
        print('DISTILL imported or done', flush=True)
        return
    seed, rows = rp['seed'], part_rows(run, 'A')
    spec = rp['distillation']
    sample, _ = make_sampler(run, seed, teacher_adapter(run))
    groups = sample(rows, 'think', spec['samples'], stream=spec['stream'], pair_seeds=spec['pair_seeds'])
    require([g['pair_id'] for g in groups] == [r['pair_id'] for r in rows], 'Distillation covers the wrong pairs')
    save(run / 'distill_A_groups.json', groups)
    n = sum(len(g['samples']) for g in groups)
    save(receipt, dict(part='A', pairs=len(rows), groups_sha256=sha(run / 'distill_A_groups.json'), sources=sources(),
         data=sha(run / 'frozen/manifest.json'), teacher=imported(run)['teacher']['adapter'],
         invalid_sample_fraction=sum(s['decision'] is None for g in groups for s in g['samples']) / n,
         predicted_relation_share=sum(s['decision'] == 'Relation' for g in groups for s in g['samples']) / n,
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / n, samples=n))
    print('DISTILL A', len(rows), flush=True)


def merge(run):
    """Union of explanations on half A, bookkeeping, SFT 2 targets, prompt-length audit."""
    from transformers import AutoTokenizer
    from .. import gpu
    from ..targets import encode, prompt
    from .rlcore import part_rows
    checked(run)
    rp = policy(run)
    receipt = imported(run)
    rows = part_rows(run, 'A')
    require(sha(run / 'traces/stage0_A/traces.json') == receipt['stage0_A']['sha256'], 'Stage-0 traces changed')
    traces0 = load(run / 'traces/stage0_A/traces.json')
    earlier = {t['pair_id']: t for t in traces0}
    d = load(run / 'distill_A.json')
    require(d['sources'] == sources() and d['data'] == sha(run / 'frozen/manifest.json') and d['teacher'] == receipt['teacher']['adapter'] and
            d['groups_sha256'] == sha(run / 'distill_A_groups.json'), 'Distillation output changed')
    groups = {g['pair_id']: g for g in load(run / 'distill_A_groups.json')}
    require(set(groups) == set(earlier) == {r['pair_id'] for r in rows}, 'Explanations do not cover half A exactly')
    traces = [union_trace(r, groups[r['pair_id']]['samples'], earlier[r['pair_id']]) for r in rows]
    stats = bookkeeping(rows, groups, earlier)
    stats['trace_sources'] = {label: {src: sum(t['source'] == src and r['true_label'] == label for r, t in zip(rows, traces))
                              for src in sorted({t['source'] for t in traces})} for label in ('Relation', 'No_Relation')}
    folder, targets = run / 'traces/union_A', run / 'targets_reason'
    require(not folder.exists() and not targets.exists(), 'Preserve existing union traces and targets')
    save(folder / 'traces.json', traces)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder / 'traces.json'),
         origin='Teacher (best-Dev checkpoint of the first GRPO run) where it solves the pair; otherwise the stage-0 explanation', stats=stats,
         acceptance='Label match and format only; no check that the reasoning is supported by the document'))
    train = sft1_rows(rows, traces)
    require(same_except_explanations(train, sft1_rows(rows, traces0)), 'SFT 2 targets differ from SFT 1 targets beyond the explanations')
    save(targets / 'train.json', train)
    save(targets / 'manifest.json', dict(sources=sources(), files=artifacts(targets), frozen_sha256=sha(run / 'frozen/manifest.json'),
         trace_set='union_A', traces_sha256=sha(folder / 'traces.json'), split_part='A', gold_labels=True))
    tok = AutoTokenizer.from_pretrained(gpu.locked(run / 'models.json', 'student'), local_files_only=True)
    evaluated = [r for split in ('dev', *rp['final']['splits']) for r in load(run / f'frozen/{split}.json')]
    lengths = [len(encode(r, tok, 'think', 4096)['input_ids']) for r in train]
    prompts = [len(tok.encode(prompt(r, tok, 'think'), add_special_tokens=False)) for r in load(run / 'frozen/train.json') + evaluated]
    require(max(prompts) + rp['sampling']['max_new_tokens'] <= 4096, 'Reasoning prompt exceeds context')
    save(run / 'token_audit_think.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
         targets=sha(targets / 'manifest.json'), train_pairs=len(train), max_train_tokens=max(lengths), max_prompt_tokens=max(prompts)))
    save(run / 'distill1.json', dict(stats, sources=sources(), teacher_step=receipt['teacher']['step'],
         stopping_rule='The loop continues only if newly solved pairs exceed lost pairs; recorded, not a gate in this package'))
    print('UNION_TRACES_A', stats['total'], stats['trace_sources'], flush=True)


def probe(run):
    """Signal probe of SFT 2 on held-out half B: gates GRPO 2 and yields the control's targets (as before GRPO 1)."""
    from .reason_stages import make_sampler, reward_groups, write_traces
    from .rlcore import parent_adapter, part_rows
    from .split_stages import group_summary
    checked(run)
    rp = policy(run)
    seed = rp['seed']
    out = run / 'probe_B.json'
    if out.exists():
        require(load(out)['passed'], 'Signal probe failed earlier; redesign instead of rerunning')
        return
    n = rp['sampling']['group_size']
    rows = part_rows(run, 'B')
    sample, _ = make_sampler(run, seed, parent_adapter(run, seed, 'think'))
    # Same streams as the probes of half B before GRPO 1 (3: samples, 4: hinted), positional seeds.
    groups = sample(rows, 'think', n, stream=3)
    summary = group_summary(reward_groups(groups), rp['probe']['min_mixed_group_fraction'], rp['phases']['l_grpo']['prompts_per_update'])
    solved = {g['pair_id'] for g in groups if any(s['decision'] == g['true_label'] for s in g['samples'])}
    unsolved = [r for r in rows if r['pair_id'] not in solved]
    hinted = sample(unsolved, 'think', rp['sampling']['hinted_samples'], hinted=True, stream=4) if unsolved else []
    _, stats = write_traces(run, rp['phases']['l_control']['traces'], rows, groups, hinted, 'SFT 2 of this seed (one epoch on the union explanations of half A)')
    invalid = sum(s['decision'] is None for g in groups for s in g['samples'])
    save(out, dict(summary, part='B', seed=seed, seen_in_sft=False, invalid_sample_fraction=invalid / (len(groups) * n),
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / (len(groups) * n), trace_stats=stats,
         sources=sources(), data=sha(run / 'frozen/manifest.json'),
         note='Eight samples per prompt at temperature 1 from SFT 2; Dev is not used.'))
    print('SIGNAL_PROBE', seed, {k: summary[k] for k in ('prompts', 'mixed_groups', 'mixed_group_fraction', 'unanimous_wrong', 'passed')}, flush=True)
    require(summary['passed'], 'Too few mixed reward groups on held-out prompts: GRPO 2 has no signal; stop and redesign')


def sft2_entry(run, seed):
    from .split_stages import scores
    from .train import epoch_folder, verify_epoch
    ep = epoch_folder(run, 'think', seed, 1)
    _, proof = verify_epoch(run / f'train_think_{seed}', 1, load(ep / 'completed.json')['signature'])
    folder = run / f'dev_think_{seed}_epoch_1'
    return dict(step=None, adapter=str(ep / 'adapter'), files=proof['adapter'], dev_folder=str(folder), dev=scores(folder), order_sha256=sha(ep / 'order.json'))


def continuation_points(run, seed, kind):
    """step -> (export adapter, Dev folder, scores) of every scored checkpoint of GRPO 2 or its control."""
    from .rlcore import phase
    from .split_stages import scores
    ph = phase(run, seed, kind)
    train = run / f'train_{kind}_{seed}'
    out = {}
    for step, folder in dev_points(run, seed, kind, ph['checkpoints']).items():
        if folder is None:
            continue
        export = train / 'exports' / f'step_{step}'
        proof = load(export / 'completed.json')
        require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], f'{kind} checkpoint changed')
        out[step] = (export / 'adapter', folder, scores(folder))
    return out


def finals(run):
    rp = policy(run)
    seed = rp['seed']
    out = dict(sft2=sft2_entry(run, seed))
    for kind in KINDS:
        points = continuation_points(run, seed, kind)
        last = rp['phases'][kind]['checkpoint_steps'][-1]
        step = best_step({s: p[2]['biored_f1'] for s, p in points.items()}, last)
        entry = dict(step=step, adapter=None, files=None, dev_folder=None, dev=None)
        if step is not None:
            adapter, folder, dev = points[step]
            entry.update(adapter=str(adapter), files=artifacts(adapter), dev_folder=str(folder), dev=dev)
        out[kind] = entry
    return out


def freeze(run):
    """Fix the final models from Dev before any Test or BC8 inference."""
    checked(run)
    rp = policy(run)
    out = run / 'loop3_freeze.json'
    require(not out.exists(), 'Preserve the existing freeze receipt')
    require(not any(run.glob('final_*/rows.jsonl')), 'Test/BC8 inference before the freeze receipt; stop')
    receipt = imported(run)
    models = finals(run)
    # SFT 2 saw the pairs of half A in exactly the order SFT 1 saw them.
    require(models['sft2']['order_sha256'] == receipt['sft1']['order_sha256'], 'SFT 2 training order differs from SFT 1')
    tested = [name for name in MODELS if models[name]['dev']]
    save(out, dict(protocol=rp['protocol'], seed=rp['seed'], rule=rp['final'], models=models, tested=tested,
         frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
         scope={k: load(run / 'frozen/manifest.json')['scope'][k] for k in rp['final']['splits']}, sources=sources()))
    print('LOOP3_FREEZE', {n: (m['step'], round(m['dev']['biored_f1'], 4) if m['dev'] else None) for n, m in models.items()}, flush=True)


def final_folder(run, model, split):
    return run / f'final_{split}_{model}'


def final_eval(run, model, split):
    from .evaluate import generate
    checked(run)
    rp = policy(run)
    receipt = load(run / 'loop3_freeze.json')
    require(receipt['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json') and split in rp['final']['splits'] and model in MODELS,
            'Freeze changed, unknown split or unknown model')
    if model not in receipt['tested']:
        save(run / f'final_{split}_{model}_skipped.json', dict(model=model, reason='No scored checkpoint (behaviour stop)'))
        print('FINAL_SKIPPED', model, split, flush=True)
        return
    entry = receipt['models'][model]
    adapter = Path(entry['adapter'])
    require(artifacts(adapter) == entry['files'], 'Frozen final adapter changed')
    generate(run, adapter, final_folder(run, model, split), split, rp['seed'], 'think',
             dict(model=model, step=entry['step'], freeze_sha256=sha(run / 'loop3_freeze.json')))


def report(run):
    from .split_stages import grpo_diagnostics, scores
    checked(run)
    rp, receipt = policy(run), imported(run)
    frozen = load(run / 'loop3_freeze.json')
    require(not (run / 'loop3_comparison.json').exists(), 'Preserve the existing report')
    seed = rp['seed']
    models = finals(run)
    require({n: (m['step'], m['dev']) for n, m in models.items()} == {n: (m['step'], m['dev']) for n, m in frozen['models'].items()},
            'Final models changed after the freeze')
    runs = source_runs(run)
    fm = load(run / 'frozen/manifest.json')
    equivalent = sorted(set(receipt['frozen_manifests'].values()))
    for entry in [receipt['sft1']['dev']] + list(receipt['teacher']['scored'].values()):
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Imported Dev journal changed')
    comparisons, references = {}, {}

    def paired(name, left, right):
        compare(run / 'frozen', Path(left), Path(right), run / f'{name}.json', equivalent)
        comparisons[name] = {k: load(run / f'{name}.json')[k] for k in ('delta', 'document_bootstrap_95')}

    def reference(name, folder):
        """A Dev journal of a source run, if it exists now (later checkpoints of the plateau run may not)."""
        if (Path(folder) / 'completed.json').exists():
            references[name] = journal(folder, fm)
            return Path(folder)
        references[name] = None
        return None

    source_name, kind1 = FIRST_RUN[seed]
    grpo = {s: p for s, p in continuation_points(run, seed, 'l_grpo').items()}
    control = {s: p for s, p in continuation_points(run, seed, 'l_control').items()}
    sft2 = Path(models['sft2']['dev_folder'])
    paired('sft2_vs_sft1', receipt['sft1']['dev']['folder'], sft2)
    paired('sft2_vs_teacher', receipt['teacher']['dev']['folder'], sft2)
    if seed == 3407:
        old = reference('sft2_all_pairs_part2', runs['part2'] / f'dev_think_{seed}_epoch_1')
        if old:
            paired('sft2_half_a_vs_sft2_all_pairs', old, sft2)
    for name, kind in (('grpo2', 'l_grpo'), ('control2', 'l_control')):
        if models[kind]['dev']:
            paired(f'{name}_final_vs_sft2', sft2, models[kind]['dev_folder'])
    if models['l_grpo']['dev'] and models['l_control']['dev']:
        paired('grpo2_final_vs_control2_final', models['l_control']['dev_folder'], models['l_grpo']['dev_folder'])
    last = rp['phases']['l_grpo']['checkpoint_steps'][-1]
    if last in grpo and last in control:
        paired('grpo2_vs_control2_at_682', control[last][1], grpo[last][1])
    grpo1 = reference('grpo1_at_682', first_round_dev(runs[source_name], kind1, seed, last, last))
    if grpo1 and last in grpo:
        paired('grpo2_vs_grpo1_at_682', grpo1, grpo[last][1])
    control1 = reference('control1_at_682', first_round_control_dev(runs, seed, last))
    if control1 and last in control:
        paired('control2_vs_control1_at_682', control1, control[last][1])
    # The same number of GRPO updates spent on continuing GRPO 1 (plateau run, end of pass 2) instead of a second round.
    plateau1364 = reference('grpo1_at_1364_plateau', runs['plateau'] / f'dev_p_grpo_{seed}_step_1364')
    if plateau1364 and last in grpo:
        paired('grpo2_at_682_vs_grpo1_at_1364', plateau1364, grpo[last][1])
    final = {}
    for name in frozen['tested']:
        final[name] = {}
        for split in rp['final']['splits']:
            _, summary, sig = completed(final_folder(run, name, split), split)
            require(summary['official_reconciled'] and sig['freeze_sha256'] == sha(run / 'loop3_freeze.json'), 'Unregistered or unreconciled final evaluation')
            final[name][split] = {k: summary[k] for k in FINAL_KEYS}
    train = run / f'train_l_grpo_{seed}'
    stop = train / 'behaviour_stop.json'
    save(run / 'loop3_comparison.json', dict(protocol=rp['protocol'], question=rp['question'], seed=seed, teacher=receipt['teacher'],
        distillation=load(run / 'distill1.json'), distillation_imported=receipt['distillation_imported'], probe_B=load(run / 'probe_B.json'),
        dev=dict(sft1=scores(Path(receipt['sft1']['dev']['folder'])), teacher=receipt['teacher']['dev'], sft2=models['sft2']['dev'],
                 grpo2_checkpoints={str(s): p[2] for s, p in sorted(grpo.items())}, control2_checkpoints={str(s): p[2] for s, p in sorted(control.items())}),
        final_models={n: {k: m[k] for k in ('step', 'dev')} for n, m in models.items()}, tested=frozen['tested'], final=final,
        comparisons=comparisons, references=references, same_order_as_sft1=models['sft2']['order_sha256'] == receipt['sft1']['order_sha256'],
        grpo2_diagnostics=grpo_diagnostics(train), grpo2_behaviour_stop=load(stop) if stop.exists() else None,
        policy_references=rp['references'], rubric=rp['rubric'], test_inference=True,
        limits='One seed per run. The teacher was trained by GRPO on half B, so its explanations of half A may carry what it learned there; '
               'SFT 2 never sees a half-B document. Final checkpoints are chosen on Dev among four points, so their Dev scores are optimistic; '
               'Test and BC8 were run once per frozen model and chose nothing. GRPO 2 uses 8 samples per forward pass (same gradient as 1, '
               'different rounding); seed 3407\'s first GRPO run used 1. Explanations are accepted on label match and format only. '
               'Earlier, different models were evaluated on Test.'))
    files = [p for p in run.glob('*.json') if not p.name.endswith('_groups.json')]
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets_reason/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'final_*/summary.json',
                    'final_*/completed.json', 'final_*/rows.jsonl', 'final_*/signature.json', 'train_*/completed.json',
                    'train_l_*/reference.json', 'train_l_*/steps/*.json', 'train_think_*/epochs/epoch_1/order.json',
                    'traces/*/manifest.json', '*tests.log'):
        files += sorted(run.glob(pattern))
    archive = run / f'reason_loop3_{seed}_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('LOOP3', seed, {n: (m['step'], round(m['dev']['biored_f1'], 4) if m['dev'] else None) for n, m in models.items()},
          '\nTEST/BC8', {n: {s: round(v['biored_f1'], 4) for s, v in f.items()} for n, f in final.items()},
          '\nCOMPARISONS', {k: round(v['delta'], 4) for k, v in comparisons.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
