"""GRPO 1 rerun after DAG 152697: class-balanced reward, Dev-scored checkpoints, clean behaviour stop.

Changed code needs a new freeze, so this is a new run. It accepts the new freeze only when its data,
split and model lock are identical to the reasoning-loop part-1 run, links that run's SFT 1
reasoning-first model read-only as the GRPO parent, and reads the finished SFT control and parent
Dev journals from it. The part-1 run, including its stopped GRPO attempt, is never modified.
"""
import json
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import compare
from .data import checked
from .recovery import equivalent_freeze
from .rlcore import phase, reason_policy
from .split_stages import grpo_diagnostics, scores
from .train import epoch_folder, verify_epoch

KIND = 'r_grpo_bal'


def best_point(points):
    """Step with the highest Dev F1; the earliest step on ties."""
    require(bool(points), 'No scored checkpoint')
    return min(points, key=lambda step: (-points[step]['biored_f1'], step))


def control_folders(source, seed, steps):
    return {step: source / (f'dev_r_control_{seed}_step_{step}' if step != steps[-1] else f'dev_r_control_{seed}') for step in steps}


def grpo2_import(run):
    request = load(run / 'request.json')
    source = Path(request['recover_from'])
    require(not (run / 'grpo2_import.json').exists(), 'Preserve existing import')
    new_frozen, new_targets = checked(run)
    old_frozen, old_targets = load(source / 'frozen/manifest.json'), load(source / 'targets/manifest.json')
    for folder, manifest in (('frozen', old_frozen), ('targets', old_targets)):
        for name, digest in manifest['files'].items():
            require(sha(source / folder / name) == digest, 'Part-1 run input changed: ' + folder + '/' + name)
    require(equivalent_freeze(new_frozen, old_frozen, new_targets, old_targets), 'New freeze differs from the part-1 data; stop')
    require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs')
    require(load(run / 'split.json')['documents'] == load(source / 'split.json')['documents'], 'Document split differs')
    rp = reason_policy()
    seed = rp['seed']
    target = (source / f'train_think_{seed}').resolve()
    link = run / f'train_think_{seed}'
    require(not link.exists() and not link.is_symlink(), 'Preserve existing parent link')
    link.symlink_to(target, target_is_directory=True)
    ep = epoch_folder(run, 'think', seed, 1)
    sig = load(ep / 'completed.json')['signature']
    verify_epoch(link, 1, sig)
    require(sig['data'] == sha(source / 'frozen/manifest.json') and sig['models'] == sha(source / 'models.json') and
            sig['arm'] == 'think' and sig['seed'] == seed, 'SFT 1 parent was not trained on the part-1 freeze')
    control = load(source / f'train_r_control_{seed}/completed.json')
    require(control['passed'], 'Matched SFT control did not finish in the part-1 run')
    steps = rp['grpo2']['matched_control_steps']
    journals = {'parent': source / f'dev_think_{seed}_epoch_1'}
    journals.update({f'control_{step}': folder for step, folder in control_folders(source, seed, steps).items()})
    old_attempt = source / f'train_r_grpo_{seed}'
    save(run / 'grpo2_import.json', dict(source_run=str(source), sources=sources(), parent=dict(link=str(link), target=str(target),
        adapter=artifacts(ep / 'adapter'), training_signature=sig),
        original_frozen_manifest_sha256=sha(source / 'frozen/manifest.json'), new_frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
        data_files_identical=True, split_identical=True,
        dev_journals={name: dict(folder=str(folder), summary_sha256=sha(folder / 'summary.json')) for name, folder in journals.items()},
        stopped_attempt=dict(dag=152697, folder=str(old_attempt), modified=False,
            last_update=load(old_attempt / 'progress.json')['optimizer_step'] if (old_attempt / 'progress.json').exists() else None,
            reason='Behaviour stop: predicted Relation fell to about 5% of samples (unit reward, per-group scaling)'),
        sft_retrained=False))
    print('GRPO2_IMPORT', json.dumps(dict(source=str(source), parent=str(target))), flush=True)


def grpo2_report(run):
    checked(run)
    receipt = load(run / 'grpo2_import.json')
    require(receipt['new_frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json'), 'Freeze changed after import')
    source, rp = Path(receipt['source_run']), reason_policy()
    seed, equivalent = rp['seed'], [receipt['original_frozen_manifest_sha256']]
    for entry in receipt['dev_journals'].values():
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Part-1 Dev journal changed')
    ph = phase(run, seed, KIND)
    train = run / f'train_{KIND}_{seed}'
    done = load(train / 'completed.json')
    require(done['passed'], 'GRPO rerun did not finish')
    folders, skipped = {}, []
    for step in ph['checkpoints']:
        final = step == ph['checkpoints'][-1]
        folder = run / (f'dev_{KIND}_{seed}' if final else f'dev_{KIND}_{seed}_step_{step}')
        if (folder / 'completed.json').exists():
            folders[step] = folder
        else:
            require((run / (folder.name + '_skipped.json')).exists(), f'Dev evaluation missing for step {step}')
            skipped.append(step)
    points = {step: scores(folder) for step, folder in folders.items()}
    best = best_point(points)
    steps = rp['grpo2']['matched_control_steps']
    control_dirs = control_folders(source, seed, steps)
    control = {step: scores(folder) for step, folder in control_dirs.items()}
    parent_dir = source / f'dev_think_{seed}_epoch_1'
    compare(run / 'frozen', parent_dir, folders[best], run / 'grpo_best_vs_parent.json', equivalent)
    compare(run / 'frozen', control_dirs[steps[-1]], folders[best], run / 'grpo_best_vs_control_final.json', equivalent)
    matched = {}
    for step in steps:
        matched[str(step)] = dict(control=control[step], grpo=points.get(step))
        if step in folders:
            compare(run / 'frozen', control_dirs[step], folders[step], run / f'grpo_vs_control_step_{step}.json', equivalent)
    behaviour = [dict(step=s['step'], predicted_relation_share=s['predicted_relation'] / s['samples'], invalid_fraction=s['invalid'] / s['samples'])
                 for s in (load(p) for p in sorted((train / 'steps').glob('step_*.json')))]
    stop = load(train / 'behaviour_stop.json') if (train / 'behaviour_stop.json').exists() else None
    save(run / 'grpo2_comparison.json', dict(protocol=rp['protocol'], changes=rp['grpo2'], seed=seed,
        sft1_think=scores(parent_dir), control=control, grpo_checkpoints={str(k): v for k, v in sorted(points.items())},
        best_checkpoint=dict(step=best, **points[best]), matched_points=matched, unscored_checkpoints=skipped,
        behaviour_stop=stop, completed_updates=done['optimizer_steps'], reward=load(train / 'reference.json')['reward_weights'],
        grpo_diagnostics=grpo_diagnostics(train), sampled_behaviour=behaviour, stopped_attempt=receipt['stopped_attempt'], test_inference=False,
        limits='One seed. The best checkpoint is chosen on Dev and reported on the same Dev, so its score is optimistic; '
               'the matched points are not selected. The control was scored at 4 points, GRPO at up to 15. '
               'Second GRPO attempt: the first, with unit reward, collapsed and is kept in the part-1 run. '
               'Paired intervals are evaluation-document uncertainty.'))
    files = [p for p in run.glob('*.json')] + [run / 'frozen/manifest.json', run / 'frozen/config.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json',
                    'train_r_grpo_bal_*/completed.json', 'train_r_grpo_bal_*/reference.json', 'train_r_grpo_bal_*/steps/*.json', '*tests.log'):
        files += list(run.glob(pattern))
    archive = run / 'reason_grpo2_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('GRPO2 parent F1', round(scores(parent_dir)['biored_f1'], 4), '| control', {s: round(v['biored_f1'], 4) for s, v in control.items()},
          '| GRPO', {s: round(v['biored_f1'], 4) for s, v in sorted(points.items())}, '| best step', best,
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
