"""Further rounds of the reasoning loop on half A: round 3, 4, ... (registered 2026-11-24).

One run per seed and round. Round k repeats loop 3 (round 2) one round later, with nothing else changed:
the teacher is the checkpoint of GRPO k-1 with the highest Dev F1 among updates 171/342/513/682; it answers the pairs of
half A; where it is right its explanation replaces the one the pair had in round k-1. SFT k restarts from the original
model on these explanations of half A. A signal probe gates GRPO k on half B and yields the targets of its matched SFT
control. The final models are frozen from Dev, then evaluated once on Test and BC8.

The previous round is imported, never retrained: the loop-3 run for round 3, the round k-1 run of this module after that.
After the report a registered rule decides whether another round may be submitted.
"""
import json
import shutil
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import compare, completed
from .data import checked
from .loop2 import same_data
from .loop3 import FINAL_KEYS, best_step, dev_points, same_except_explanations, sft1_rows

KINDS = ('l_grpo', 'l_control')
MODELS = ('sft',) + KINDS


# ---- pure logic (covered by loopn_checks) ----

def solved_before(source):
    """A pair counts as solved earlier if its explanation was a model's own correct answer, not a hinted one or a placeholder."""
    return 'hinted' not in source and 'placeholder' not in source


def carried_trace(row, teacher_samples, earlier):
    """The teacher's first valid gold-correct sample; else the explanation the pair had in the previous round, so no pair is lost."""
    for s in teacher_samples:
        if s['decision'] == row['true_label']:
            return dict(pair_id=row['pair_id'], reasoning=s['reasoning'], source='teacher')
    source = earlier['source']
    return dict(pair_id=row['pair_id'], reasoning=earlier['reasoning'], source=source if source.startswith('earlier_') else 'earlier_' + source)


def bookkeeping(rows, groups, earlier):
    """Solved by this teacher and before / newly solved / lost / never solved, per gold label."""
    out = {label: dict(both=0, newly_solved=0, lost=0, never=0) for label in ('Relation', 'No_Relation')}
    for r in rows:
        now = any(s['decision'] == r['true_label'] for s in groups[r['pair_id']]['samples'])
        before = solved_before(earlier[r['pair_id']]['source'])
        out[r['true_label']]['both' if now and before else 'newly_solved' if now else 'lost' if before else 'never'] += 1
    total = {k: sum(v[k] for v in out.values()) for k in ('both', 'newly_solved', 'lost', 'never')}
    return dict(pairs=len(rows), by_label=out, total=total, teacher_solved=total['both'] + total['newly_solved'],
                loop_continues=total['newly_solved'] > total['lost'])


def decide(round_number, now, before, rule):
    """Registered stopping rule: another round only if GRPO at the last update gained at least `min_gain` over the previous round."""
    gain = None if now is None or before is None else now - before
    if gain is None:
        reason = 'GRPO of this round has no score at the last update (behaviour stop)'
    elif gain < rule['min_gain']:
        reason = 'plateau: the gain over the previous round is below the registered minimum'
    elif round_number >= rule['cap']:
        reason = 'cap: the last registered round'
    else:
        reason = None
    return dict(round=round_number, grpo_at_last_update=now, previous_round=before, gain=gain, min_gain=rule['min_gain'], cap=rule['cap'],
                another_round=reason is None, reason=reason)


def previous_kind(prev):
    """What the run of the previous round is: (round number, its import receipt, name of its SFT model in its freeze)."""
    if (prev / 'loopn_import.json').exists():
        receipt = load(prev / 'loopn_import.json')
        return receipt['round'], receipt, 'sft'
    require((prev / 'loop3_import.json').exists(), 'The previous round must be a loop-3 run or a round of this module')
    return 2, load(prev / 'loop3_import.json'), 'sft2'


# ---- stages ----

def policy(run):
    from .rlcore import reason_policy
    rp = reason_policy(run)
    require(rp.get('experiment') == 'loopn', 'Not a further loop round')
    return rp


def round_of(run):
    return load(run / 'reason.json')['round']


def imported(run):
    receipt = load(run / 'loopn_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def teacher_adapter(run):
    receipt = imported(run)
    require(artifacts(run / 'teacher/adapter') == receipt['teacher']['adapter'], 'Teacher adapter changed')
    return run / 'teacher/adapter'


def journal(folder, run_manifest):
    from .convert import journal_reference
    return journal_reference(folder, run_manifest)


def loopn_import(run):
    from .rlcore import part_rows
    from .train import epoch_folder, verify_epoch
    request = load(run / 'request.json')
    prev = Path(request['recover_from'])
    require(not (run / 'loopn_import.json').exists(), 'Preserve existing import')
    fm, _ = checked(run)
    rp = policy(run)
    seed, k = rp['seed'], round_of(run)
    prev_round, prev_receipt, _ = previous_kind(prev)
    require(seed == request['seed'] == prev_receipt['seed'] and k == request['round'] == prev_round + 1 and
            rp['rounds']['first'] <= k <= rp['rounds']['cap'], 'The previous run is not round k-1 of this seed, or the round is not registered')
    if prev_round > 2:
        require(load(prev / 'loopn_decision.json')['another_round'], 'The registered rule ended the loop after the previous round')
    require((prev / ('loop3_comparison.json' if prev_round == 2 else 'loopn_comparison.json')).exists(), 'The previous round has no report yet')
    m = load(prev / 'frozen/manifest.json')
    for file, digest in m['files'].items():
        require(sha(prev / 'frozen' / file) == digest, 'Previous round input changed: ' + file)
    require(same_data(fm, m), 'New freeze differs from the data of the previous round; stop')
    require(load(run / 'models.json') == load(prev / 'models.json'), 'Student model lock differs from the previous round')
    require(load(run / 'split.json')['documents'] == load(prev / 'split.json')['documents'], 'Document split differs from the previous round')
    rows_a = part_rows(run, 'A')

    # Explanations of half A after the previous round: SFT k-1's targets, and what a pair keeps where this teacher fails.
    m0 = load(prev / 'traces/union_A/manifest.json')
    require(sha(prev / 'traces/union_A/traces.json') == m0['traces_sha256'], 'Explanations of the previous round changed')
    earlier = load(prev / 'traces/union_A/traces.json')
    folder0 = run / 'traces/previous_A'
    require(not folder0.exists(), 'Preserve existing traces')
    save(folder0 / 'traces.json', earlier)
    save(folder0 / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder0 / 'traces.json'),
         imported_from=str(prev / 'traces/union_A'), source_traces_sha256=m0['traces_sha256'], origin=m0['origin'], stats=m0['stats'],
         acceptance=m0['acceptance']))
    expected_targets = sft1_rows(rows_a, earlier)

    # SFT k-1: trained on exactly these targets, in this order.
    ep = epoch_folder(prev, 'think', seed, 1)
    proof_sft = load(ep / 'completed.json')
    verify_epoch(prev / f'train_think_{seed}', 1, proof_sft['signature'])
    sig = proof_sft['signature']
    require(sig['arm'] == 'think' and sig['seed'] == seed and sig['targets'] == sha(prev / 'targets_reason/manifest.json'),
            'The previous SFT was not trained on its run\'s reasoning targets')
    require(load(prev / 'targets_reason/train.json') == expected_targets, 'The previous SFT targets are not the previous explanations of half A')
    previous_sft = dict(run=str(prev), adapter=proof_sft['adapter'], order_sha256=sha(ep / 'order.json'), training_signature=sig,
                        dev=journal(prev / f'dev_think_{seed}_epoch_1', fm))

    # GRPO k-1 and its control on the registered grid; the teacher is the best Dev checkpoint of GRPO k-1.
    train_prev = prev / f'train_l_grpo_{seed}'
    require(load(train_prev / 'signature.json')['parent'] == proof_sft['adapter'], 'The previous GRPO was not trained from the previous SFT')
    points, last = rp['teacher']['points'], rp['teacher']['points'][-1]
    scored = {}
    for kind in KINDS:
        scored[kind] = {}
        for step in points:
            folder = prev / (f'dev_{kind}_{seed}' if step == last else f'dev_{kind}_{seed}_step_{step}')
            if (folder / 'completed.json').exists():
                scored[kind][step] = journal(folder, fm)
            else:
                require((prev / (folder.name + '_skipped.json')).exists(), f'Previous checkpoint {kind} {step} is neither scored nor skipped')
    grpo_prev = scored['l_grpo']
    step = best_step({s: j['biored_f1'] for s, j in grpo_prev.items()}, last)
    require(step is not None, 'No scored checkpoint in the previous GRPO run')
    export = train_prev / 'exports' / f'step_{step}'
    proof = load(export / 'completed.json')
    require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'Teacher checkpoint changed')
    require(not (run / 'teacher').exists(), 'Preserve existing teacher')
    shutil.copytree(export / 'adapter', run / 'teacher/adapter')
    require(artifacts(run / 'teacher/adapter') == proof['adapter'], 'Teacher copy differs')
    teacher = dict(rule=rp['teacher']['rule'], round=prev_round, step=step, source=str(export), adapter=proof['adapter'], scored=grpo_prev,
                   dev=grpo_prev[step])

    # Schedule of half B: the one every earlier GRPO run of this seed used.
    require(load(run / 'schedules' / f'B_{seed}.json') == load(prev / 'schedules' / f'B_{seed}.json'), 'Half-B schedule differs from the previous round')

    # Dev F1 of every earlier round, for the report: SFT, GRPO and control at the scored points.
    entry = dict(sft=previous_sft['dev']['biored_f1'], grpo={str(s): j['biored_f1'] for s, j in grpo_prev.items()},
                 control={str(s): j['biored_f1'] for s, j in scored['l_control'].items()})
    if prev_round == 2:
        history = {'1': dict(sft=prev_receipt['sft1']['dev']['biored_f1'], control=None,
                             grpo={str(s): j['biored_f1'] for s, j in prev_receipt['teacher']['scored'].items()})}
        plateau, manifests = prev_receipt['runs']['plateau'], sorted(set(prev_receipt['frozen_manifests'].values()))
    else:
        history, plateau, manifests = dict(prev_receipt['history']), prev_receipt['plateau_run'], list(prev_receipt['frozen_manifests'])
    history[str(prev_round)] = entry
    manifests = sorted(set(manifests) | {sha(prev / 'frozen/manifest.json')})

    save(run / 'loopn_import.json', dict(protocol=rp['protocol'], seed=seed, round=k, previous_run=str(prev), previous_round=prev_round,
        plateau_run=plateau, sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
        frozen_manifests=manifests, previous_A=dict(sha256=sha(folder0 / 'traces.json'), source_sha256=m0['traces_sha256'], stats=m0['stats']),
        previous_sft=previous_sft, teacher=teacher, previous_control=scored['l_control'], history=history,
        half_b_schedule_sha256=sha(run / 'schedules' / f'B_{seed}.json'), data_files_identical=True, split_identical=True, nothing_retrained=True))
    print('LOOPN_IMPORT', json.dumps(dict(seed=seed, round=k, teacher_step=step, teacher_dev={s: round(j['biored_f1'], 4) for s, j in grpo_prev.items()})), flush=True)


def distill(run):
    """The teacher answers every pair of half A 8 times at temperature 1."""
    from .reason_stages import make_sampler
    from .rlcore import part_rows
    checked(run)
    rp = policy(run)
    receipt = run / 'distill_A.json'
    if receipt.exists():
        print('DISTILL done', flush=True)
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
    """Union of explanations on half A, bookkeeping, SFT k targets, prompt-length audit."""
    from transformers import AutoTokenizer
    from .. import gpu
    from ..targets import encode, prompt
    from .rlcore import part_rows
    checked(run)
    rp = policy(run)
    receipt = imported(run)
    rows = part_rows(run, 'A')
    require(sha(run / 'traces/previous_A/traces.json') == receipt['previous_A']['sha256'], 'Previous explanations changed')
    traces0 = load(run / 'traces/previous_A/traces.json')
    earlier = {t['pair_id']: t for t in traces0}
    d = load(run / 'distill_A.json')
    require(d['sources'] == sources() and d['data'] == sha(run / 'frozen/manifest.json') and d['teacher'] == receipt['teacher']['adapter'] and
            d['groups_sha256'] == sha(run / 'distill_A_groups.json'), 'Distillation output changed')
    groups = {g['pair_id']: g for g in load(run / 'distill_A_groups.json')}
    require(set(groups) == set(earlier) == {r['pair_id'] for r in rows}, 'Explanations do not cover half A exactly')
    traces = [carried_trace(r, groups[r['pair_id']]['samples'], earlier[r['pair_id']]) for r in rows]
    stats = bookkeeping(rows, groups, earlier)
    stats['trace_sources'] = {label: {src: sum(t['source'] == src and r['true_label'] == label for r, t in zip(rows, traces))
                              for src in sorted({t['source'] for t in traces})} for label in ('Relation', 'No_Relation')}
    folder, targets = run / 'traces/union_A', run / 'targets_reason'
    require(not folder.exists() and not targets.exists(), 'Preserve existing union traces and targets')
    save(folder / 'traces.json', traces)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder / 'traces.json'),
         origin='Teacher (best-Dev checkpoint of the previous round\'s GRPO) where it solves the pair; otherwise the explanation of the previous round',
         stats=stats, acceptance='Label match and format only; no check that the reasoning is supported by the document'))
    train = sft1_rows(rows, traces)
    require(same_except_explanations(train, sft1_rows(rows, traces0)), 'SFT targets differ from the previous round beyond the explanations')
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
    save(run / 'distill1.json', dict(stats, sources=sources(), teacher_step=receipt['teacher']['step'], teacher_round=receipt['teacher']['round'],
         note='Recorded: newly solved against lost pairs. The registered stopping rule of the loop is the Dev gain of GRPO, decided after the report.'))
    print('UNION_TRACES_A', stats['total'], stats['trace_sources'], flush=True)


def probe(run):
    """Signal probe of SFT k on held-out half B: gates GRPO k and yields the control's targets."""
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
    # Same streams as the probes of half B in every earlier round (3: samples, 4: hinted), positional seeds.
    groups = sample(rows, 'think', n, stream=3)
    summary = group_summary(reward_groups(groups), rp['probe']['min_mixed_group_fraction'], rp['phases']['l_grpo']['prompts_per_update'])
    solved = {g['pair_id'] for g in groups if any(s['decision'] == g['true_label'] for s in g['samples'])}
    unsolved = [r for r in rows if r['pair_id'] not in solved]
    hinted = sample(unsolved, 'think', rp['sampling']['hinted_samples'], hinted=True, stream=4) if unsolved else []
    _, stats = write_traces(run, rp['phases']['l_control']['traces'], rows, groups, hinted,
                            f'SFT {round_of(run)} of this seed (one epoch on the union explanations of half A)')
    invalid = sum(s['decision'] is None for g in groups for s in g['samples'])
    save(out, dict(summary, part='B', seed=seed, seen_in_sft=False, invalid_sample_fraction=invalid / (len(groups) * n),
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / (len(groups) * n), trace_stats=stats,
         sources=sources(), data=sha(run / 'frozen/manifest.json'),
         note='Eight samples per prompt at temperature 1 from the SFT model of this round; Dev is not used.'))
    print('SIGNAL_PROBE', seed, {k: summary[k] for k in ('prompts', 'mixed_groups', 'mixed_group_fraction', 'unanimous_wrong', 'passed')}, flush=True)
    require(summary['passed'], 'Too few mixed reward groups on held-out prompts: GRPO has no signal; stop and redesign')


def sft_entry(run, seed):
    from .split_stages import scores
    from .train import epoch_folder, verify_epoch
    ep = epoch_folder(run, 'think', seed, 1)
    _, proof = verify_epoch(run / f'train_think_{seed}', 1, load(ep / 'completed.json')['signature'])
    folder = run / f'dev_think_{seed}_epoch_1'
    return dict(step=None, adapter=str(ep / 'adapter'), files=proof['adapter'], dev_folder=str(folder), dev=scores(folder), order_sha256=sha(ep / 'order.json'))


def continuation_points(run, seed, kind):
    """step -> (export adapter, Dev folder, scores) of every scored checkpoint of GRPO k or its control."""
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
    out = dict(sft=sft_entry(run, seed))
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
    out = run / 'loopn_freeze.json'
    require(not out.exists(), 'Preserve the existing freeze receipt')
    require(not any(run.glob('final_*/rows.jsonl')), 'Test/BC8 inference before the freeze receipt; stop')
    receipt = imported(run)
    models = finals(run)
    # SFT k saw the pairs of half A in exactly the order every earlier SFT of this seed saw them.
    require(models['sft']['order_sha256'] == receipt['previous_sft']['order_sha256'], 'SFT training order differs from the previous round')
    tested = [name for name in MODELS if models[name]['dev']]
    save(out, dict(protocol=rp['protocol'], seed=rp['seed'], round=round_of(run), rule=rp['final'], models=models, tested=tested,
         frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
         scope={k: load(run / 'frozen/manifest.json')['scope'][k] for k in rp['final']['splits']}, sources=sources()))
    print('LOOPN_FREEZE', {n: (m['step'], round(m['dev']['biored_f1'], 4) if m['dev'] else None) for n, m in models.items()}, flush=True)


def final_folder(run, model, split):
    return run / f'final_{split}_{model}'


def final_eval(run, model, split):
    from .evaluate import generate
    checked(run)
    rp = policy(run)
    receipt = load(run / 'loopn_freeze.json')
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
             dict(model=model, step=entry['step'], freeze_sha256=sha(run / 'loopn_freeze.json')))


def report(run):
    from .split_stages import grpo_diagnostics, scores
    checked(run)
    rp, receipt = policy(run), imported(run)
    frozen = load(run / 'loopn_freeze.json')
    require(not (run / 'loopn_comparison.json').exists(), 'Preserve the existing report')
    seed, k = rp['seed'], round_of(run)
    models = finals(run)
    require({n: (m['step'], m['dev']) for n, m in models.items()} == {n: (m['step'], m['dev']) for n, m in frozen['models'].items()},
            'Final models changed after the freeze')
    fm = load(run / 'frozen/manifest.json')
    # JSON turned the checkpoint steps into strings.
    grpo_prev = {int(s): j for s, j in receipt['teacher']['scored'].items()}
    control_prev = {int(s): j for s, j in receipt['previous_control'].items()}
    for entry in [receipt['previous_sft']['dev']] + list(grpo_prev.values()) + list(control_prev.values()):
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Imported Dev journal changed')
    equivalent = list(receipt['frozen_manifests'])
    comparisons, references = {}, {}

    def paired(name, left, right):
        compare(run / 'frozen', Path(left), Path(right), run / f'{name}.json', equivalent)
        comparisons[name] = {key: load(run / f'{name}.json')[key] for key in ('delta', 'document_bootstrap_95')}

    grpo = continuation_points(run, seed, 'l_grpo')
    control = continuation_points(run, seed, 'l_control')
    sft = Path(models['sft']['dev_folder'])
    last = rp['phases']['l_grpo']['checkpoint_steps'][-1]
    paired('sft_vs_previous_sft', receipt['previous_sft']['dev']['folder'], sft)
    paired('sft_vs_teacher', receipt['teacher']['dev']['folder'], sft)
    for name, kind in (('grpo', 'l_grpo'), ('control', 'l_control')):
        if models[kind]['dev']:
            paired(f'{name}_final_vs_sft', sft, models[kind]['dev_folder'])
    if models['l_grpo']['dev'] and models['l_control']['dev']:
        paired('grpo_final_vs_control_final', models['l_control']['dev_folder'], models['l_grpo']['dev_folder'])
    if last in grpo and last in control:
        paired('grpo_vs_control_at_682', control[last][1], grpo[last][1])
    if last in grpo and last in grpo_prev:
        paired('grpo_vs_previous_grpo_at_682', grpo_prev[last]['folder'], grpo[last][1])
    if last in control and last in control_prev:
        paired('control_vs_previous_control_at_682', control_prev[last]['folder'], control[last][1])
    # The same number of GRPO updates spent on continuing GRPO 1 (plateau run) instead of k rounds, if that point is scored.
    plain = Path(receipt['plateau_run']) / f'dev_p_grpo_{seed}_step_{k * last}'
    references['plain_grpo_same_updates'] = None
    if (plain / 'completed.json').exists():
        references['plain_grpo_same_updates'] = journal(plain, fm)
        equivalent.append(references['plain_grpo_same_updates']['frozen_manifest_sha256'])
        if last in grpo:
            paired('rounds_vs_plain_grpo_same_updates', plain, grpo[last][1])
    final = {}
    for name in frozen['tested']:
        final[name] = {}
        for split in rp['final']['splits']:
            _, summary, sig = completed(final_folder(run, name, split), split)
            require(summary['official_reconciled'] and sig['freeze_sha256'] == sha(run / 'loopn_freeze.json'), 'Unregistered or unreconciled final evaluation')
            final[name][split] = {key: summary[key] for key in FINAL_KEYS}
    now = grpo[last][2]['biored_f1'] if last in grpo else None
    before = grpo_prev[last]['biored_f1'] if last in grpo_prev else None
    decision = decide(k, now, before, rp['rounds'])
    history = dict(receipt['history'])
    history[str(k)] = dict(sft=models['sft']['dev']['biored_f1'], grpo={str(s): p[2]['biored_f1'] for s, p in sorted(grpo.items())},
                           control={str(s): p[2]['biored_f1'] for s, p in sorted(control.items())})
    train = run / f'train_l_grpo_{seed}'
    stop = train / 'behaviour_stop.json'
    save(run / 'loopn_comparison.json', dict(protocol=rp['protocol'], question=rp['question'], seed=seed, round=k, teacher=receipt['teacher'],
        distillation=load(run / 'distill1.json'), probe_B=load(run / 'probe_B.json'),
        dev=dict(previous_sft=scores(Path(receipt['previous_sft']['dev']['folder'])), teacher=receipt['teacher']['dev'], sft=models['sft']['dev'],
                 grpo_checkpoints={str(s): p[2] for s, p in sorted(grpo.items())}, control_checkpoints={str(s): p[2] for s, p in sorted(control.items())}),
        dev_f1_by_round=history, final_models={n: {key: m[key] for key in ('step', 'dev')} for n, m in models.items()}, tested=frozen['tested'],
        final=final, comparisons=comparisons, references=references, decision=decision,
        same_order_as_previous_sft=models['sft']['order_sha256'] == receipt['previous_sft']['order_sha256'],
        grpo_diagnostics=grpo_diagnostics(train), grpo_behaviour_stop=load(stop) if stop.exists() else None,
        rubric=rp['rubric'], test_inference=True,
        limits='One seed per run. Every teacher was trained by GRPO on half B, so its explanations of half A may carry what it learned there; '
               'no SFT model sees a half-B document. Every round uses the same half-B prompts, so by round k they have been used k times for '
               'GRPO. Final checkpoints are chosen on Dev among four points, so their Dev scores are optimistic; Test and BC8 were run once '
               'per frozen model and chose nothing, but every round adds evaluations on Test. The stopping rule compares single Dev scores '
               'at update 682, which vary by about two points between neighbouring checkpoints. Explanations are accepted on label match and '
               'format only. Seed 3407\'s first GRPO run used 1 sample per forward pass, all later runs 8 (same gradient, different rounding).'))
    save(run / 'loopn_decision.json', dict(decision, seed=seed, sources=sources(), rule=rp['rounds']['rule']))
    files = [p for p in run.glob('*.json') if not p.name.endswith('_groups.json')]
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets_reason/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'final_*/summary.json',
                    'final_*/completed.json', 'final_*/rows.jsonl', 'final_*/signature.json', 'train_*/completed.json',
                    'train_l_*/reference.json', 'train_l_*/steps/*.json', 'train_think_*/epochs/epoch_1/order.json',
                    'traces/*/manifest.json', '*tests.log'):
        files += sorted(run.glob(pattern))
    archive = run / f'reason_loop_round{k}_{seed}_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('LOOP ROUND', k, 'seed', seed, {n: (m['step'], round(m['dev']['biored_f1'], 4) if m['dev'] else None) for n, m in models.items()},
          '\nTEST/BC8', {n: {s: round(v['biored_f1'], 4) for s, v in f.items()} for n, f in final.items()},
          '\nCOMPARISONS', {key: round(v['delta'], 4) for key, v in comparisons.items()},
          '\nDECISION', decision,
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
