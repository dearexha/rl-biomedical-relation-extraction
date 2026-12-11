"""RL-only recovery after DAG 137075: reuse completed SFT parents, never retrain them.

Every frozen manifest records the source-tree hash, so the guarded code needs a new
freeze. This module accepts that new freeze only when its data and targets are
byte-identical to the freeze the selected SFT parents were trained on, binds each
parent to that original freeze through its own training signature, and links the
completed SFT trajectories read-only. The original run is never modified.
Parents are re-evaluated on Dev in the new run so every comparison shares one freeze.
"""
import json
import shutil
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import completed
from .data import checked
from .train import epoch_folder, verify_epoch

SEEDS = (3407, 3408)
SCORE_KEYS = ('TP', 'FP', 'FN', 'TN', 'invalid', 'pairs', 'biored_f1')


def equivalent_freeze(new_frozen, old_frozen, new_targets, old_targets):
    """Same data bytes and candidate scope; only the recorded source hash may differ."""
    return (new_frozen['files'] == old_frozen['files'] and new_frozen['scope'] == old_frozen['scope'] and
            new_targets['files'] == old_targets['files'] and
            all(new_frozen.get(k) == old_frozen.get(k) for k in
                ('excluded_documents', 'negative_downsampling', 'training_cap', 'teacher_selection')))


def rl_import(run):
    request = load(run / 'request.json')
    source = Path(request['recover_from'])
    require(not (run / 'recovery_import.json').exists(), 'Preserve existing recovery import')
    new_frozen, new_targets = checked(run)
    old_frozen, old_targets = load(source / 'frozen/manifest.json'), load(source / 'targets/manifest.json')
    for folder, manifest in (('frozen', old_frozen), ('targets', old_targets)):
        for name, digest in manifest['files'].items():
            require(sha(source / folder / name) == digest, 'Original run input changed: ' + folder + '/' + name)
    require(equivalent_freeze(new_frozen, old_frozen, new_targets, old_targets),
            'New freeze differs from the data the SFT parents were trained on; stop')
    require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs')
    selection, comparison = load(source / 'selection.json'), load(source / 'sft_comparison.json')
    epoch = selection['epoch']
    require(selection['passed'] and comparison['continuation_eligible'] and
            comparison['selected_common_epoch'] == epoch == request['parent_epoch'], 'Source SFT selection not usable')
    parents = {}
    for seed in SEEDS:
        target = (source / f'train_direct_{seed}').resolve()
        link = run / f'train_direct_{seed}'
        require(not link.exists() and not link.is_symlink(), 'Preserve existing parent link')
        link.symlink_to(target, target_is_directory=True)
        ep = epoch_folder(run, 'direct', seed, epoch)
        proof = load(ep / 'completed.json')
        verify_epoch(link, epoch, proof['signature'])
        sig = proof['signature']
        require(sig['data'] == sha(source / 'frozen/manifest.json') and sig['models'] == sha(source / 'models.json') and
                sig['targets'] == sha(source / 'targets/manifest.json') and sig['arm'] == 'direct' and sig['seed'] == seed,
                'SFT parent was not trained on the original freeze')
        parents[str(seed)] = dict(link=str(link), target=str(target), epoch=epoch, adapter=artifacts(ep / 'adapter'),
                                  epoch_receipt_sha256=sha(ep / 'completed.json'), training_signature=sig)
    shutil.copyfile(source / 'selection.json', run / 'selection.json')
    shutil.copyfile(source / 'sft_comparison.json', run / 'imported_sft_comparison.json')
    failed = {}
    for kind in ('continued', 'grpo'):
        for seed in SEEDS:
            folder = source / f'smoke_{kind}_{seed}'
            failed[f'{kind}_{seed}'] = dict(exists=folder.exists(), completed=(folder / 'completed.json').exists())
    save(run / 'recovery_import.json', dict(
        source_run=str(source), parent_epoch=epoch, parents=parents, sources=sources(),
        original_frozen_manifest_sha256=sha(source / 'frozen/manifest.json'),
        original_targets_manifest_sha256=sha(source / 'targets/manifest.json'),
        new_frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
        new_targets_manifest_sha256=sha(run / 'targets/manifest.json'),
        data_files_identical=True, selection_sha256=sha(run / 'selection.json'),
        imported_sft_comparison_sha256=sha(run / 'imported_sft_comparison.json'),
        original_continuation_attempt=dict(dag=137075, smokes=failed, modified=False,
            failure='GRPO smokes: PEFT ImportError (EmbeddingParallel) on adapter reload; see peft_compat.py'),
        sft_retrained=False, sft_reselected=False))
    print('RECOVERY_IMPORT', json.dumps(dict(epoch=epoch, source=str(source))), flush=True)


def parent_check(run):
    """Record whether re-evaluated parents reproduce the original Dev journals. Not a gate."""
    receipt = load(run / 'recovery_import.json')
    require(receipt['new_frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json'), 'Freeze changed after import')
    epoch, source = receipt['parent_epoch'], Path(receipt['source_run'])
    original = load(run / 'imported_sft_comparison.json')['scores'][str(epoch)]
    seeds = {}
    for seed in SEEDS:
        rows, summary, sig = completed(run / f'dev_direct_{seed}_epoch_{epoch}', 'dev')
        require(summary['official_reconciled'] and sig['data'] == sha(run / 'frozen/manifest.json'), 'Incomplete parent re-evaluation')
        old_rows, _, _ = completed(source / f'dev_direct_{seed}_epoch_{epoch}', 'dev')
        old = {r['pair_id']: r for r in old_rows}
        require(set(old) == {r['pair_id'] for r in rows}, 'Parent Dev populations differ')
        seeds[str(seed)] = dict(original={k: original[str(seed)][k] for k in SCORE_KEYS},
            reevaluated={k: summary[k] for k in SCORE_KEYS},
            identical_scores=all(original[str(seed)][k] == summary[k] for k in SCORE_KEYS),
            raw_output_differences=sum(old[r['pair_id']]['raw_sha256'] != r['raw_sha256'] for r in rows),
            decision_differences=sum(old[r['pair_id']]['decision'] != r['decision'] for r in rows))
    save(run / 'parent_reevaluation.json', dict(epoch=epoch, seeds=seeds,
        all_identical=all(s['identical_scores'] and not s['raw_output_differences'] for s in seeds.values()),
        policy='Recorded, not gating. RL comparisons use the re-evaluated parent journals of this run.'))
    print('PARENT_REEVALUATION', json.dumps(seeds), flush=True)
