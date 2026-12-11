"""Test and BC8 of the round-1 models of the reasoning-first loop (registered 2026-11-29). Evaluation only.

SFT 1, Control 1 and GRPO 1 of both seeds were trained and scored on Dev in earlier runs: SFT 1 of seed 3407 in loop
part 1, GRPO 1 of seed 3407 in the GRPO rerun, everything else in the plateau run, which also holds or links all six
adapters. The import proves that each adapter is the one behind its Dev journal (the journal signature records the
adapter's file hashes), checks that update 682 is the best Dev checkpoint of GRPO and of its control, and fixes the six
models before any Test or BC8 inference. Each model is then evaluated once on Test and once on BC8.
"""
import json
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import completed
from .convert import DATA_FILES, journal_reference, same_train_dev
from .data import HERE, checked

SEEDS = (3407, 3408)
MODELS = ('sft', 'control', 'grpo')
ARM = 'think'
SCORE_KEYS = ('TP', 'FP', 'FN', 'TN', 'invalid', 'pairs', 'unreachable_gold', 'precision', 'recall', 'biored_f1')


# ---- pure logic (covered by round1_checks) ----

def round1_policy():
    return load(HERE / 'reason_round1_policy.json')


def best_point(scored):
    """Registered selection: highest Dev F1, earliest on ties. scored: {step: f1}."""
    require(scored, 'No scored checkpoints')
    best = max(scored.values())
    return min(step for step, f1 in scored.items() if f1 == best)


def locations(plateau, part1, rerun):
    """(adapter, its completion proof, Dev journal, {step: Dev journal}) of every model, by name."""
    out = {}
    for seed in SEEDS:
        sft_run = part1 if seed == 3407 else plateau
        out[f'sft_{seed}'] = dict(adapter=plateau / f'train_think_{seed}/epochs/epoch_1/adapter',
                                  journal=sft_run / f'dev_think_{seed}_epoch_1', points=None)
        out[f'control_{seed}'] = dict(adapter=plateau / f'train_p_control_{seed}/exports/step_682/adapter',
                                      journal=plateau / f'dev_p_control_{seed}_step_682',
                                      points={s: plateau / f'dev_p_control_{seed}_step_{s}' for s in (171, 342, 513, 682)})
        if seed == 3407:
            # GRPO 1 of seed 3407 is the GRPO rerun; the plateau run resumed it from a verified copy of update 682.
            points = {s: rerun / (f'dev_r_grpo_bal_{seed}' if s == 682 else f'dev_r_grpo_bal_{seed}_step_{s}') for s in (171, 342, 513, 682)}
        else:
            points = {s: plateau / f'dev_p_grpo_{seed}_step_{s}' for s in (171, 342, 513, 682)}
        out[f'grpo_{seed}'] = dict(adapter=plateau / f'train_p_grpo_{seed}/exports/step_682/adapter', journal=points[682], points=points)
    return out


def names():
    return [f'{m}_{s}' for s in SEEDS for m in MODELS]


def same_model(journal_files, adapter_files):
    """The evaluated adapter is the one behind a Dev journal: every file it has equals the journal's file of that name, and
    the journal has extra files only under ref/. A final GRPO adapter keeps the frozen KL reference in ref/; the export of
    the same update does not, and inference loads only the top-level adapter files. Returns the journal's extra files."""
    require(all(journal_files.get(name) == digest for name, digest in adapter_files.items()), 'Adapter files differ from the Dev journal')
    extra = sorted(set(journal_files) - set(adapter_files))
    require(all(name.startswith('ref/') for name in extra), f'Dev journal adapter has other files: {extra}')
    require('adapter_model.safetensors' in adapter_files, 'No adapter weights')
    return extra


# ---- stages ----

def policy(run):
    rp = round1_policy()
    require(load(run / 'reason.json').get('experiment') == rp['experiment'], 'Not a round-1 evaluation run')
    return rp


def inputs(run):
    """The plateau run and the two runs it names. On BAF these are the original folders; on Bender the submission request
    names copies of the needed files, since the paths in plateau_import.json exist only on BAF."""
    request = load(run / 'request.json')
    plateau = Path(request['recover_from'])
    receipt = load(plateau / 'plateau_import.json')
    return plateau, Path(request.get('part1_run') or receipt['part1_run']), Path(request.get('grpo_rerun') or receipt['grpo_rerun'])


def model_files(files):
    """The files a model consists of: everything except the download tool's bookkeeping in .cache/ (timestamps and
    ETags of each download, which differ between two downloads of the same model)."""
    return {name: digest for name, digest in files.items() if not name.startswith('.cache/')}


def same_student(a, b):
    """The same base model: identical model files (weights, config, tokenizer), wherever the model folder lies."""
    fa, fb = model_files(load(a)['student']['files']), model_files(load(b)['student']['files'])
    return bool(fa) and any(name.endswith('.safetensors') for name in fa) and fa == fb


def round1_import(run):
    """Fix the six models: same data, same student, adapter identity against the Dev journals, update 682 is the best point."""
    out = run / 'round1_import.json'
    require(not out.exists(), 'Preserve the existing import')
    require(not any(run.glob('final_*/rows.jsonl')), 'Inference before the import receipt; stop')
    fm, _ = checked(run)
    rp = policy(run)
    plateau, part1, rerun = inputs(run)
    for name, source in (('plateau', plateau), ('part1', part1), ('rerun', rerun)):
        old = load(source / 'frozen/manifest.json')
        for file in DATA_FILES:
            require(sha(source / 'frozen' / file) == old['files'][file], f'{name} run input changed: {file}')
        require(same_train_dev(fm, old), f'New freeze differs from the {name} Train/Dev data; stop')
        require(same_student(run / 'models.json', source / 'models.json'), 'Student model files differ: ' + name)
    old = load(plateau / 'frozen/manifest.json')
    for split in rp['final']['splits']:
        # Test and BC8 rows exactly as in the plateau run, whose final models were evaluated on them.
        require(fm['files'][f'{split}.json'] == old['files'][f'{split}.json'] and fm['scope'][split] == old['scope'][split],
                f'{split} differs from the plateau run')
    require(load(run / 'split.json')['documents'] == load(plateau / 'split.json')['documents'], 'Document split differs')
    models = {}
    for name, loc in locations(plateau, part1, rerun).items():
        adapter = loc['adapter']
        proof = load(adapter.parent / 'completed.json')
        require(proof['passed'] and proof['adapter'] == artifacts(adapter), 'Adapter differs from its completion proof: ' + name)
        _, summary, sig = completed(loc['journal'], 'dev')
        try:
            extra = same_model(sig['adapter'], artifacts(adapter))
        except ValueError as e:
            raise ValueError(f'Adapter is not the one behind its Dev journal: {name} ({e})') from None
        require(sig['arm'] == ARM, 'Dev journal is not in the reasoning-first format: ' + name)
        entry = dict(adapter=str(adapter.resolve()), files=artifacts(adapter), dev=journal_reference(loc['journal'], fm),
                     dev_scores={k: summary[k] for k in SCORE_KEYS if k in summary}, step=None, journal_extra_files=extra)
        if loc['points']:
            scored = {s: completed(p, 'dev')[1]['biored_f1'] for s, p in loc['points'].items()}
            require(best_point(scored) == 682, f'Update 682 is not the best Dev checkpoint of {name}: {scored}')
            require(proof['step'] == 682, 'Export is not update 682: ' + name)
            entry.update(step=682, scored={str(s): f1 for s, f1 in scored.items()})
        models[name] = entry
    request = load(run / 'request.json')
    save(out, dict(protocol=rp['protocol'], plateau_run=str(plateau), part1_run=str(part1), grpo_rerun=str(rerun), sources=sources(),
         cluster=request.get('cluster', 'baf'), baf_runs=dict(plateau=request.get('baf_plateau_run', str(plateau)),
         **{k: load(plateau / 'plateau_import.json')[k] for k in ('part1_run', 'grpo_rerun')}),
         data=sha(run / 'frozen/manifest.json'), models_lock=sha(run / 'models.json'), models=models, rule=rp['rule'],
         selection=rp['selection'], identity=rp['identity']))
    print('ROUND1_IMPORT', json.dumps({n: (m['step'], round(m['dev']['biored_f1'], 4)) for n, m in models.items()}), flush=True)


def imported(run):
    receipt = load(run / 'round1_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models_lock'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def final_folder(run, model, seed, split):
    return run / f'final_{split}_{model}_{seed}'


def final_eval(run, model, seed, split):
    from .evaluate import generate
    checked(run)
    rp = policy(run)
    require(model in MODELS and seed in SEEDS and split in rp['final']['splits'], 'Unregistered model, seed or split')
    receipt = imported(run)
    entry = receipt['models'][f'{model}_{seed}']
    adapter = Path(entry['adapter'])
    require(artifacts(adapter) == entry['files'], 'Imported adapter changed: ' + f'{model}_{seed}')
    generate(run, adapter, final_folder(run, model, seed, split), split, seed, ARM,
             dict(model=model, step=entry['step'], import_sha256=sha(run / 'round1_import.json')))


def report(run):
    checked(run)
    rp, receipt = policy(run), imported(run)
    require(not (run / 'round1_report.json').exists(), 'Preserve the existing report')
    results = {}
    for name, entry in receipt['models'].items():
        require(sha(Path(entry['dev']['folder']) / 'summary.json') == entry['dev']['summary_sha256'], 'Imported Dev journal changed: ' + name)
        model, seed = name.rsplit('_', 1)
        row = dict(step=entry['step'], dev=entry['dev_scores'])
        for split in rp['final']['splits']:
            _, summary, sig = completed(final_folder(run, model, int(seed), split), split)
            require(sig['adapter'] == entry['files'] and summary['official_reconciled'], f'Final evaluation not of the imported adapter: {name} {split}')
            row[split] = {k: summary[k] for k in SCORE_KEYS if k in summary}
        results[name] = row
    differences = {f'{split}_grpo_minus_{other}_{seed}': results[f'grpo_{seed}'][split]['biored_f1'] - results[f'{other}_{seed}'][split]['biored_f1']
                   for split in ('dev',) + tuple(rp['final']['splits']) for seed in SEEDS for other in ('control', 'sft')}
    save(run / 'round1_report.json', dict(protocol=rp['protocol'], question=rp['question'], results=results, differences=differences,
         rule=rp['rule'], selection=rp['selection'], plateau_run=receipt['plateau_run'], part1_run=receipt['part1_run'],
         grpo_rerun=receipt['grpo_rerun'],
         limits='Single scores; Test and BC8 differences have no interval. Round 1 was added to the test protocol after the results of '
                'rounds 2 and 3 were known; the six models were fixed by the import before any Test or BC8 inference.'))
    files = [p for p in run.glob('*.json')] + [run / 'frozen/manifest.json', run / 'frozen/config.json']
    for pattern in ('final_*/summary.json', 'final_*/completed.json', 'final_*/rows.jsonl', 'final_*/signature.json'):
        files += sorted(run.glob(pattern))
    archive = run / 'reason_round1_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('ROUND1 Dev / Test / BC8', {n: tuple(round(r[s]['biored_f1'], 4) for s in ('dev', 'test', 'bc8')) for n, r in results.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
