"""Two checks before the next GRPO design (Dev and Train only; no Test, no BC8).

1. Signal probe of the label-first model of loop part 1 on both document halves.
2. One supervised epoch that converts direct model A into a reasoning-first model on the union1 traces of
   loop part 2, its Dev score, and its signal probe. SFT 2 of part 2 differs only in the starting weights.

A new run (new freeze). Imported read-only and verified: the union1 traces and SFT 2 Dev journals of the
part-2 run, the label-first adapter of the part-1 run, and the frozen adapter of direct model A.
"""
import json
import shutil
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import compare, completed
from .data import checked
from .rlcore import part_rows, prompt_schedule, reason_policy
from .split_stages import group_summary, scores

KIND = 'r_convert'
DATA_FILES = ('train.json', 'train.PubTator', 'dev.json', 'dev.PubTator', 'reference.tar')


def same_train_dev(new, old):
    """Train and Dev files and candidate scope are byte-identical; other splits may differ."""
    return (all(new['files'].get(k) == old['files'].get(k) is not None for k in DATA_FILES) and
            all(new['scope'][k] == old['scope'].get(k) for k in ('train', 'dev')))


def signal_detail(groups):
    """Where the mixed groups are: by gold label, and whether most samples of a mixed group are right or wrong."""
    out = {label: dict(prompts=0, unanimous_correct=0, unanimous_wrong=0, mixed=0, mixed_majority_correct=0,
                       mixed_majority_wrong=0, mixed_tied=0) for label in ('Relation', 'No_Relation')}
    correct_samples = samples = invalid = 0
    for g in groups:
        right = sum(s['decision'] == g['true_label'] for s in g['samples'])
        n = len(g['samples'])
        c = out[g['true_label']]
        c['prompts'] += 1
        correct_samples += right
        samples += n
        invalid += sum(s['decision'] is None for s in g['samples'])
        if right == n:
            c['unanimous_correct'] += 1
        elif right == 0:
            c['unanimous_wrong'] += 1
        else:
            c['mixed'] += 1
            c['mixed_majority_correct' if 2 * right > n else 'mixed_majority_wrong' if 2 * right < n else 'mixed_tied'] += 1
    total = {k: sum(v[k] for v in out.values()) for k in next(iter(out.values()))}
    return dict(by_label=out, total=total, sample_accuracy=correct_samples / samples, invalid_sample_fraction=invalid / samples,
                mixed_fraction_by_label={k: v['mixed'] / v['prompts'] if v['prompts'] else 0.0 for k, v in out.items()})


def journal_reference(folder, run_manifest):
    """A Dev journal of another run, usable in a paired comparison because its Dev data are byte-identical."""
    folder = Path(folder)
    _, summary, sig = completed(folder, 'dev')
    origin = folder.parent / 'frozen/manifest.json'
    require(same_train_dev(run_manifest, load(origin)) and sig['data'] == sha(origin), 'Reference Dev journal was scored on other data: ' + str(folder))
    return dict(folder=str(folder), summary_sha256=sha(folder / 'summary.json'), frozen_manifest_sha256=sha(origin), biored_f1=summary['biored_f1'])


def convert_import(run):
    request = load(run / 'request.json')
    part2, final = Path(request['recover_from']), Path(request['direct_from'])
    require(not (run / 'convert_import.json').exists(), 'Preserve existing import')
    fm, _ = checked(run)
    rp = reason_policy(run)
    require(rp.get('experiment') == 'convert', 'Not a conversion run')
    seed = rp['seed']
    part1 = Path(load(part2 / 'loop2_import.json')['part1_run'])
    for name, source in (('part2', part2), ('part1', part1), ('final_eval', final)):
        old = load(source / 'frozen/manifest.json')
        for file in DATA_FILES:
            require(sha(source / 'frozen' / file) == old['files'][file], f'{name} run input changed: {file}')
        require(same_train_dev(fm, old), f'New freeze differs from the {name} Train/Dev data; stop')
        require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs: ' + name)
    for name, source in (('part2', part2), ('part1', part1)):
        require(load(run / 'split.json')['documents'] == load(source / 'split.json')['documents'], 'Document split differs: ' + name)
    # Traces: the union SFT 2 was trained on, re-registered under this run's code and freeze.
    m = load(part2 / 'traces/union1/manifest.json')
    require(sha(part2 / 'traces/union1/traces.json') == m['traces_sha256'], 'Part-2 union traces changed')
    traces = load(part2 / 'traces/union1/traces.json')
    ids = [r['pair_id'] for r in load(run / 'frozen/train.json')]
    require([t['pair_id'] for t in traces] == ids, 'Union traces do not cover frozen Train exactly')
    folder = run / 'traces/union1'
    require(not folder.exists(), 'Preserve existing traces')
    save(folder / 'traces.json', traces)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder / 'traces.json'),
         imported_from=str(part2 / 'traces/union1'), source_traces_sha256=m['traces_sha256'], origin=m['origin'], stats=m['stats'],
         acceptance=m['acceptance']))
    schedule = run / 'schedules' / f'{seed}.json'
    require(not schedule.exists(), 'Preserve existing all-Train schedule')
    save(schedule, prompt_schedule(ids, seed, rp['phases'][KIND]['prompts_per_update']))
    # Adapters, copied so that this run never depends on a path that may move.
    entry = load(final / 'final_freeze.json')['models']['A']['seeds'][str(seed)]
    require(artifacts(Path(entry['adapter'])) == entry['files'], 'Frozen direct model A adapter changed')
    ep = part1 / f'train_label_first_{seed}/epochs/epoch_1'
    proof = load(ep / 'completed.json')
    require(proof['passed'] and proof['adapter'] == artifacts(ep / 'adapter') and proof['signature']['arm'] == 'label_first' and
            proof['signature']['seed'] == seed, 'Label-first SFT 1 adapter missing or changed')
    adapters = {}
    for name, source, files in (('direct_A', Path(entry['adapter']), entry['files']), ('label_first', ep / 'adapter', proof['adapter'])):
        shutil.copytree(source, run / 'imported' / name / 'adapter')
        require(artifacts(run / 'imported' / name / 'adapter') == files, 'Adapter copy differs: ' + name)
        adapters[name] = dict(source=str(source), files=files)
    journals = dict(direct_A=journal_reference(entry['dev_journal'], fm),
                    label_first=journal_reference(part1 / f'dev_label_first_{seed}_epoch_1', fm),
                    sft2_restart=journal_reference(part2 / f'dev_think_{seed}_epoch_1', fm),
                    sft2_continue=journal_reference(part2 / f'dev_r_continue_{seed}', fm))
    require(journals['direct_A']['biored_f1'] == entry['dev_biored_f1'], 'Direct model A Dev journal differs from the freeze receipt')
    save(run / 'convert_import.json', dict(protocol=rp['protocol'], part2_run=str(part2), part1_run=str(part1), final_eval_run=str(final),
        sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'), adapters=adapters, dev_journals=journals,
        traces=dict(sha256=sha(folder / 'traces.json'), source_sha256=m['traces_sha256'], stats=m['stats']),
        schedule_sha256=sha(schedule), data_files_identical=True, split_identical=True, nothing_retrained=True))
    print('CONVERT_IMPORT', json.dumps({k: v['biored_f1'] for k, v in journals.items()}), flush=True)


def imported(run):
    receipt = load(run / 'convert_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def imported_adapter(run, name):
    adapter = run / 'imported' / name / 'adapter'
    require(artifacts(adapter) == imported(run)['adapters'][name]['files'], 'Imported adapter changed: ' + name)
    return adapter


def converted_adapter(run, seed):
    folder = run / f'train_{KIND}_{seed}'
    proof = load(folder / 'completed.json')
    require(proof['passed'] and proof['adapter'] == artifacts(folder / 'adapter'), 'Converted adapter missing or changed')
    return folder / 'adapter'


def probe(run, name):
    """Eight samples per Train prompt at temperature 1: how often do the rewards inside a group differ?"""
    from .reason_stages import make_sampler, reward_groups
    checked(run)
    rp = reason_policy(run)
    require(rp.get('experiment') == 'convert' and name in rp['probes'], 'Unregistered probe')
    out = run / f'probe_{name}.json'
    if out.exists():
        return
    spec, seed, n = rp['probes'][name], rp['seed'], rp['sampling']['group_size']
    adapter = imported_adapter(run, 'label_first') if spec['model'] == 'label_first' else converted_adapter(run, seed)
    rows = part_rows(run, spec['part'])
    sample, _ = make_sampler(run, seed, adapter)
    groups = sample(rows, spec['arm'], n, stream=spec['stream'], pair_seeds=True)
    require([g['pair_id'] for g in groups] == [r['pair_id'] for r in rows], 'Probe covers the wrong pairs')
    save(run / f'probe_{name}_groups.json', groups)
    summary = group_summary(reward_groups(groups), 0.0, 16)
    save(out, dict(summary, name=name, **spec, seed=seed, detail=signal_detail(groups), adapter=artifacts(adapter),
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / (len(groups) * n),
         groups_sha256=sha(run / f'probe_{name}_groups.json'), sources=sources(), data=sha(run / 'frozen/manifest.json'),
         note='Eight samples per prompt at temperature 1; invalid outputs count as wrong. Train prompts only; Dev is not used.'))
    print('CONVERT_PROBE', name, {k: summary[k] for k in ('prompts', 'mixed_groups', 'mixed_group_fraction', 'unanimous_correct', 'unanimous_wrong')}, flush=True)


def report(run):
    checked(run)
    rp, receipt = reason_policy(run), imported(run)
    seed = rp['seed']
    require(not (run / 'convert_comparison.json').exists(), 'Preserve the existing report')
    for entry in receipt['dev_journals'].values():
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Imported Dev journal changed')
    converted = run / f'dev_{KIND}_{seed}'
    equivalent = sorted({e['frozen_manifest_sha256'] for e in receipt['dev_journals'].values()})
    for name in ('sft2_restart', 'direct_A', 'label_first'):
        compare(run / 'frozen', Path(receipt['dev_journals'][name]['folder']), converted, run / f'converted_vs_{name}.json', equivalent)
    probes = {}
    for name in rp['probes']:
        p = load(run / f'probe_{name}.json')
        require(p['sources'] == sources() and p['groups_sha256'] == sha(run / f'probe_{name}_groups.json'), 'Probe output changed: ' + name)
        probes[name] = {k: v for k, v in p.items() if k not in ('sources', 'adapter', 'sample_counts')}
    dev = dict(converted=scores(converted), **{name: scores(Path(e['folder'])) for name, e in receipt['dev_journals'].items()})
    deltas = {name: {k: load(run / f'converted_vs_{name}.json')[k] for k in ('delta', 'document_bootstrap_95')}
              for name in ('sft2_restart', 'direct_A', 'label_first')}
    save(run / 'convert_comparison.json', dict(protocol=rp['protocol'], question=rp['question'], seed=seed, conversion=rp['conversion'],
        dev=dev, converted_minus=deltas, signal_probes=probes, references=rp['references'], traces=receipt['traces'], rule=rp['rule'],
        test_inference=False,
        limits='One seed, one epoch, one learning rate. The converted model and SFT 2 differ only in their starting weights, but model A '
               'had already seen every Train pair five times. Probes use Train prompts, 8 samples at temperature 1; a mixed group is not '
               'necessarily a useful one. Label-first decides before it reasons, so its probe measures the variation of a first-token '
               'decision. Dev was inspected in earlier experiments.'))
    files = [p for p in run.glob('*.json') if not p.name.endswith('_groups.json')]
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'traces/union1/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'train_*/completed.json', '*tests.log'):
        files += sorted(run.glob(pattern))
    archive = run / 'reason_convert_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('CONVERT Dev', {k: round(v['biored_f1'], 4) for k, v in dev.items()},
          '\nconverted minus', {k: [round(v['delta'], 4)] + [round(x, 4) for x in v['document_bootstrap_95']] for k, v in deltas.items()},
          '\nmixed groups', {k: round(v['mixed_group_fraction'], 4) for k, v in probes.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
