"""Reasoning loop part 2 (stages 3-5): self-distillation from the GRPO 1 teacher, SFT 2 restarted
from the original model on the union of traces, a continue arm, GRPO 2, and one Test and one BC8
evaluation of the Dev-selected final model.

A new run (new freeze). It imports, read-only and verified: the part-1 run's trace sets and SFT 1
Dev journal, and the GRPO rerun's checkpoint with the highest Dev F1 as the teacher.
"""
import json
import shutil
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import compare, completed
from ..targets import encode, prompt
from .data import checked
from .grpo_fix import KIND, best_point
from .rlcore import part_rows, phase, prompt_schedule, reason_policy
from .split_stages import grpo_diagnostics, scores
from .train import epoch_folder, verify_epoch

EARLIER = ('stage0_A', 'sft1_B')
FINAL_KEYS = ('TP', 'FP', 'FN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')


def same_data(new, old):
    """Every data file of the old freeze is present, byte-identical, with the same candidate scope; BC8 may be added."""
    return (all(new['files'].get(name) == digest for name, digest in old['files'].items()) and
            all(new['scope'].get(split) == scope for split, scope in old['scope'].items()))


def union_trace(row, teacher_samples, earlier):
    """The teacher's first valid gold-correct sample; else the pair's earlier trace, so no pair is lost."""
    for s in teacher_samples:
        if s['decision'] == row['true_label']:
            return dict(pair_id=row['pair_id'], reasoning=s['reasoning'], source='teacher')
    return dict(pair_id=row['pair_id'], reasoning=earlier['reasoning'], source='earlier_' + earlier['source'])


def bookkeeping(rows, groups, earlier):
    """Solved / newly solved / lost / never solved, per gold label. Earlier 'solved' = an unhinted sampled trace."""
    out = {label: dict(both=0, newly_solved=0, lost=0, never=0) for label in ('Relation', 'No_Relation')}
    for r in rows:
        now = any(s['decision'] == r['true_label'] for s in groups[r['pair_id']]['samples'])
        before = earlier[r['pair_id']]['source'] == 'sampled'
        out[r['true_label']]['both' if now and before else 'newly_solved' if now else 'lost' if before else 'never'] += 1
    total = {k: sum(v[k] for v in out.values()) for k in ('both', 'newly_solved', 'lost', 'never')}
    return dict(pairs=len(rows), by_label=out, total=total, teacher_solved=total['both'] + total['newly_solved'],
                loop_continues=total['newly_solved'] > total['lost'])


def choose_final(candidates):
    """Highest Dev F1; on ties the first in registration order (SFT 2, continue arm, GRPO 2 checkpoints by step)."""
    require(bool(candidates), 'No candidate model')
    best = max(c['dev']['biored_f1'] for c in candidates)
    return next(c for c in candidates if c['dev']['biored_f1'] == best)


def teacher_adapter(run):
    receipt = load(run / 'loop2_import.json')
    require(artifacts(run / 'teacher/adapter') == receipt['teacher']['adapter'], 'Teacher adapter changed')
    return run / 'teacher/adapter'


def loop2_import(run):
    request = load(run / 'request.json')
    part1, rerun = Path(request['recover_from']), Path(request['teacher_from'])
    require(not (run / 'loop2_import.json').exists(), 'Preserve existing import')
    new_frozen, new_targets = checked(run)
    rp = reason_policy(run)
    seed = rp['seed']
    manifests = {}
    for name, source in (('part1', part1), ('grpo_rerun', rerun)):
        old_frozen, old_targets = load(source / 'frozen/manifest.json'), load(source / 'targets/manifest.json')
        for folder, manifest in (('frozen', old_frozen), ('targets', old_targets)):
            for file, digest in manifest['files'].items():
                require(sha(source / folder / file) == digest, f'{name} run input changed: {folder}/{file}')
        require(same_data(new_frozen, old_frozen) and new_targets['files'] == old_targets['files'], f'New freeze differs from the {name} data; stop')
        require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs: ' + name)
        require(load(run / 'split.json')['documents'] == load(source / 'split.json')['documents'], 'Document split differs: ' + name)
        manifests[name] = sha(source / 'frozen/manifest.json')
    require(Path(load(rerun / 'grpo2_import.json')['source_run']).resolve() == part1.resolve(), 'GRPO rerun was not built on this part-1 run')
    comparison = load(rerun / 'grpo2_comparison.json')
    step = comparison['best_checkpoint']['step']
    export = rerun / f'train_{KIND}_{seed}/exports/step_{step}'
    proof = load(export / 'completed.json')
    require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'Teacher checkpoint changed')
    shutil.copytree(export / 'adapter', run / 'teacher/adapter')
    require(artifacts(run / 'teacher/adapter') == proof['adapter'], 'Teacher copy differs')
    final_step = comparison['changes']['matched_control_steps'][-1]
    teacher_dev = rerun / (f'dev_{KIND}_{seed}' if step == final_step else f'dev_{KIND}_{seed}_step_{step}')
    require(scores(teacher_dev)['biored_f1'] == comparison['best_checkpoint']['biored_f1'], 'Teacher Dev journal differs from the rerun report')
    traces = {}
    for name in EARLIER:
        m = load(part1 / 'traces' / name / 'manifest.json')
        require(sha(part1 / 'traces' / name / 'traces.json') == m['traces_sha256'], 'Part-1 trace set changed: ' + name)
        save(run / 'imported_traces' / name / 'traces.json', load(part1 / 'traces' / name / 'traces.json'))
        traces[name] = dict(source_sha256=m['traces_sha256'], sha256=sha(run / 'imported_traces' / name / 'traces.json'), origin=m['origin'], stats=m['stats'])
    sft1_dev = part1 / f'dev_think_{seed}_epoch_1'
    save(run / 'loop2_import.json', dict(part1_run=str(part1), grpo_rerun=str(rerun), sources=sources(), frozen_manifests=manifests,
        new_frozen_manifest_sha256=sha(run / 'frozen/manifest.json'), data_files_identical=True, split_identical=True,
        teacher=dict(rule='GRPO rerun checkpoint with the highest Dev F1 (earliest on ties), not the last update', step=step,
            source=str(export), adapter=proof['adapter'], dev=dict(folder=str(teacher_dev), summary_sha256=sha(teacher_dev / 'summary.json'),
            **comparison['best_checkpoint'])),
        traces=traces, sft1_dev=dict(folder=str(sft1_dev), summary_sha256=sha(sft1_dev / 'summary.json')), nothing_retrained=True))
    print('LOOP2_IMPORT', json.dumps(dict(teacher_step=step, teacher_dev_f1=comparison['best_checkpoint']['biored_f1'])), flush=True)


def distill(run, part):
    """Stage 3: the teacher answers every prompt of one document half 8 times at temperature 1."""
    from .reason_stages import make_sampler
    checked(run)
    rp = reason_policy(run)
    require(rp.get('experiment') == 'loop2' and part in ('A', 'B'), 'Not a loop part-2 run')
    receipt = run / f'distill_{part}.json'
    if receipt.exists():
        return
    seed, rows = rp['seed'], part_rows(run, part)
    sample, _ = make_sampler(run, seed, teacher_adapter(run))
    groups = sample(rows, 'think', rp['sampling']['group_size'], stream=10 if part == 'A' else 11, pair_seeds=True)
    require([g['pair_id'] for g in groups] == [r['pair_id'] for r in rows], 'Distillation covers the wrong pairs')
    save(run / f'distill_{part}_groups.json', groups)
    n = sum(len(g['samples']) for g in groups)
    save(receipt, dict(part=part, pairs=len(rows), groups_sha256=sha(run / f'distill_{part}_groups.json'), sources=sources(),
         data=sha(run / 'frozen/manifest.json'), teacher=load(run / 'loop2_import.json')['teacher']['adapter'],
         invalid_sample_fraction=sum(s['decision'] is None for g in groups for s in g['samples']) / n,
         predicted_relation_share=sum(s['decision'] == 'Relation' for g in groups for s in g['samples']) / n,
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / n))
    print('DISTILL', part, len(rows), flush=True)


def merge(run):
    """Union of traces, bookkeeping, SFT 2 targets for all Train pairs, prompt-length audit, all-Train schedule."""
    from transformers import AutoTokenizer
    from .. import gpu
    checked(run)
    rp = reason_policy(run)
    seed, receipt = rp['seed'], load(run / 'loop2_import.json')
    rows = load(run / 'frozen/train.json')
    earlier = {}
    for name in EARLIER:
        require(sha(run / 'imported_traces' / name / 'traces.json') == receipt['traces'][name]['sha256'], 'Imported traces changed: ' + name)
        earlier.update({t['pair_id']: t for t in load(run / 'imported_traces' / name / 'traces.json')})
    groups = {}
    for part in ('A', 'B'):
        r = load(run / f'distill_{part}.json')
        require(r['sources'] == sources() and r['data'] == sha(run / 'frozen/manifest.json') and
                r['groups_sha256'] == sha(run / f'distill_{part}_groups.json'), 'Distillation output changed: ' + part)
        groups.update({g['pair_id']: g for g in load(run / f'distill_{part}_groups.json')})
    ids = [r['pair_id'] for r in rows]
    require(set(earlier) == set(groups) == set(ids), 'Traces do not cover frozen Train exactly')
    traces = [union_trace(r, groups[r['pair_id']]['samples'], earlier[r['pair_id']]) for r in rows]
    stats = bookkeeping(rows, groups, earlier)
    stats['trace_sources'] = {label: {src: sum(t['source'] == src and r['true_label'] == label for r, t in zip(rows, traces))
                              for src in sorted({t['source'] for t in traces})} for label in ('Relation', 'No_Relation')}
    folder, targets = run / 'traces/union1', run / 'targets_reason'
    require(not folder.exists() and not targets.exists(), 'Preserve existing union traces and targets')
    save(folder / 'traces.json', traces)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder / 'traces.json'),
         origin='Teacher (GRPO 1 best-Dev checkpoint) where it solves the pair; otherwise the part-1 trace', stats=stats,
         acceptance='Label match and format only; no check that the reasoning is supported by the document'))
    save(targets / 'train.json', [dict(r, reasoning=t['reasoning'], trace_source=t['source']) for r, t in zip(rows, traces)])
    save(targets / 'manifest.json', dict(sources=sources(), files=artifacts(targets), frozen_sha256=sha(run / 'frozen/manifest.json'),
         trace_set='union1', traces_sha256=sha(folder / 'traces.json'), split_part=None, gold_labels=True))
    tok = AutoTokenizer.from_pretrained(gpu.locked(run / 'models.json', 'student'), local_files_only=True)
    train = load(targets / 'train.json')
    evaluated = load(run / 'frozen/dev.json') + load(run / 'frozen/test.json') + load(run / 'frozen/bc8.json')
    lengths = [len(encode(r, tok, 'think', 4096)['input_ids']) for r in train]
    prompts = [len(tok.encode(prompt(r, tok, 'think'), add_special_tokens=False)) for r in train + evaluated]
    require(max(prompts) + rp['sampling']['max_new_tokens'] <= 4096, 'Reasoning prompt exceeds context')
    save(run / 'token_audit_think.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
         targets=sha(targets / 'manifest.json'), train_pairs=len(train), max_train_tokens=max(lengths), max_prompt_tokens=max(prompts)))
    # The continue arm sees every Train pair once, in the same order rule as the other schedules.
    schedule = run / 'schedules' / f'{seed}.json'
    require(not schedule.exists(), 'Preserve existing all-Train schedule')
    save(schedule, prompt_schedule(ids, seed, rp['phases']['r_continue']['prompts_per_update']))
    save(run / 'distill1.json', dict(stats, sources=sources(), teacher_step=receipt['teacher']['step'], schedule_sha256=sha(schedule),
         stopping_rule='The loop continues only if newly solved pairs exceed lost pairs; recorded, not a gate in this package'))
    print('UNION_TRACES', stats['total'], stats['trace_sources'], flush=True)


def grpo2_points(run, seed):
    """Scored Dev checkpoints of GRPO 2: step -> (adapter, Dev folder)."""
    ph = phase(run, seed, KIND)
    train, found, skipped = run / f'train_{KIND}_{seed}', {}, []
    require(load(train / 'completed.json')['passed'], 'GRPO 2 did not finish')
    for step in ph['checkpoints']:
        final = step == ph['checkpoints'][-1]
        folder = run / (f'dev_{KIND}_{seed}' if final else f'dev_{KIND}_{seed}_step_{step}')
        if (folder / 'completed.json').exists():
            export = train / 'exports' / f'step_{step}'
            proof = load(export / 'completed.json')
            require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'GRPO 2 checkpoint changed')
            found[step] = (export / 'adapter', folder)
        else:
            require((run / (folder.name + '_skipped.json')).exists(), f'Dev evaluation missing for step {step}')
            skipped.append(step)
    return found, skipped


def candidates(run):
    rp = reason_policy(run)
    seed = rp['seed']
    ep = epoch_folder(run, 'think', seed, 1)
    verify_epoch(run / f'train_think_{seed}', 1, load(ep / 'completed.json')['signature'])
    cont = run / f'train_r_continue_{seed}'
    proof = load(cont / 'completed.json')
    require(proof['passed'] and proof['adapter'] == artifacts(cont / 'adapter'), 'Continue-arm adapter missing or changed')
    result = [dict(name='sft2_restart', adapter=ep / 'adapter', dev_folder=run / f'dev_think_{seed}_epoch_1'),
              dict(name='sft2_continue', adapter=cont / 'adapter', dev_folder=run / f'dev_r_continue_{seed}')]
    found, skipped = grpo2_points(run, seed)
    result += [dict(name=f'grpo2_step_{step}', adapter=adapter, dev_folder=folder) for step, (adapter, folder) in sorted(found.items())]
    return [dict(c, dev=scores(c['dev_folder'])) for c in result], skipped


def freeze(run):
    """Fix the final model from Dev before any Test or BC8 inference."""
    checked(run)
    out = run / 'loop2_freeze.json'
    require(not out.exists(), 'Preserve the existing freeze receipt')
    require(not any(run.glob('final_*/rows.jsonl')), 'Test/BC8 inference before the freeze receipt; stop')
    rp = reason_policy(run)
    models, skipped = candidates(run)
    final = choose_final(models)
    save(out, dict(protocol=rp['protocol'], rule=rp['final']['rule'], final=final['name'], adapter=str(final['adapter']),
         files=artifacts(final['adapter']), dev=final['dev'], candidates={c['name']: c['dev'] for c in models},
         unscored_grpo2_checkpoints=skipped, frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
         scope={k: load(run / 'frozen/manifest.json')['scope'][k] for k in rp['final']['splits']}, sources=sources()))
    print('LOOP2_FREEZE', final['name'], round(final['dev']['biored_f1'], 4), flush=True)


def final_eval(run, split):
    from .evaluate import generate
    checked(run)
    rp, receipt = reason_policy(run), load(run / 'loop2_freeze.json')
    require(receipt['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json') and split in rp['final']['splits'], 'Freeze changed or unknown split')
    adapter = Path(receipt['adapter'])
    require(artifacts(adapter) == receipt['files'], 'Frozen final adapter changed')
    generate(run, adapter, run / f'final_{split}', split, rp['seed'], 'think', dict(model=receipt['final'], freeze_sha256=sha(run / 'loop2_freeze.json')))


def report(run):
    checked(run)
    rp, imp, frozen = reason_policy(run), load(run / 'loop2_import.json'), load(run / 'loop2_freeze.json')
    seed, equivalent = rp['seed'], list(imp['frozen_manifests'].values())
    for entry in (imp['sft1_dev'], imp['teacher']['dev']):
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Imported Dev journal changed')
    models, skipped = candidates(run)
    require({c['name']: c['dev'] for c in models} == frozen['candidates'], 'Dev scores changed after the freeze')
    by = {c['name']: c for c in models}
    sft1, teacher = Path(imp['sft1_dev']['folder']), Path(imp['teacher']['dev']['folder'])
    grpo = {int(name.rsplit('_', 1)[1]): c for name, c in by.items() if name.startswith('grpo2_step_')}
    # GRPO 2 may end at the behaviour stop before its first checkpoint; the report is still written.
    best = best_point({step: c['dev'] for step, c in grpo.items()}) if grpo else None
    pairs = dict(sft2_restart_vs_sft1=(sft1, by['sft2_restart']['dev_folder']), sft2_restart_vs_teacher=(teacher, by['sft2_restart']['dev_folder']),
                 continue_vs_restart=(by['sft2_restart']['dev_folder'], by['sft2_continue']['dev_folder']))
    if grpo:
        pairs['grpo2_best_vs_sft2_restart'] = (by['sft2_restart']['dev_folder'], grpo[best]['dev_folder'])
    for name, (left, right) in pairs.items():
        compare(run / 'frozen', left, right, run / f'{name}.json', equivalent)
    final = {}
    for split in rp['final']['splits']:
        _, summary, sig = completed(run / f'final_{split}', split)
        require(summary['official_reconciled'] and sig['freeze_sha256'] == sha(run / 'loop2_freeze.json'), 'Unregistered or unreconciled final evaluation')
        final[split] = {k: summary[k] for k in FINAL_KEYS}
    train = run / f'train_{KIND}_{seed}'
    save(run / 'loop2_comparison.json', dict(protocol=rp['protocol'], seed=seed, teacher=imp['teacher'], distillation=load(run / 'distill1.json'),
        dev=dict(sft1_think=scores(sft1), teacher_grpo1_best=scores(teacher), sft2_restart=by['sft2_restart']['dev'],
                 sft2_continue=by['sft2_continue']['dev'], grpo2_checkpoints={str(s): c['dev'] for s, c in sorted(grpo.items())},
                 grpo2_best=dict(step=best, **grpo[best]['dev']) if grpo else None),
        unscored_grpo2_checkpoints=skipped, final_model=frozen['final'], final_rule=frozen['rule'], final=final,
        grpo2_diagnostics=grpo_diagnostics(train), grpo2_behaviour_stop=load(train / 'behaviour_stop.json') if (train / 'behaviour_stop.json').exists() else None,
        references=rp['references'], rubric=rp['rubric'], test_inference=True,
        limits='One seed and one cycle. The final model is chosen on Dev among up to 17 candidates, so its Dev score is optimistic; '
               'Test and BC8 were run once, after the freeze, and chose nothing. Traces are accepted on label match and format only. '
               'Earlier traces for half B come from the SFT 1 model, for half A from the original model. SFT 2 is one epoch. '
               'The continue arm differs from the restart arm only in its starting weights. Earlier, different models were evaluated on Test.'))
    files = [p for p in run.glob('*.json') if not p.name.endswith('_groups.json')]
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets_reason/manifest.json', run / 'traces/union1/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'final_*/summary.json',
                    'final_*/completed.json', 'final_*/rows.jsonl', 'final_*/signature.json', 'train_*/completed.json',
                    f'train_{KIND}_*/reference.json', f'train_{KIND}_*/steps/*.json', '*tests.log'):
        files += list(run.glob(pattern))
    archive = run / 'reason_part2_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('LOOP2 Dev', {c['name']: round(c['dev']['biored_f1'], 4) for c in models}, '\nFINAL', frozen['final'],
          {s: round(v['biored_f1'], 4) for s, v in final.items()}, '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
