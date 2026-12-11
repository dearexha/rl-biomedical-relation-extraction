"""GRPO to plateau against a matched SFT control (registered 2026-11-21).

GRPO on document half B is continued pass after pass until a registered plateau rule on Dev F1, or a cap.
The matched SFT control follows the same rule. Two seeds: 3407 resumes the GRPO rerun at its committed update
682 (same optimizer state, same KL reference); 3408 trains a fresh SFT 1 on the same stage-0 traces. An
optional arm continues GRPO 2 of the loop. The final models are frozen from Dev, then evaluated once on Test
and BC8.

A new run (new freeze). Imported read-only and verified from the loop part-2 run and the two runs it names
(part 1, GRPO rerun): the SFT 1 model and its traces, the committed checkpoints to resume, the SFT 2 adapter
and the Dev journals of the earlier trajectories.
"""
import json
import shutil
import tarfile
from pathlib import Path
from ..contracts import artifacts, identity, load, require, save, sha, sources
from ..evaluation import compare, completed
from .data import HERE, checked

SOURCE_KIND = 'r_grpo_bal'
FINAL_KEYS = ('TP', 'FP', 'FN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')


# ---- pure logic (covered by plateau_checks) ----

def plateau_policy():
    return load(HERE / 'reason_plateau_policy.json')


def pass_grid(rp):
    """Every scored checkpoint: the registered points of each pass, shifted by the pass."""
    p = rp['passes']
    require(p['points_per_pass'] == sorted(set(p['points_per_pass'])) and p['points_per_pass'][0] > 0 and
            p['points_per_pass'][-1] == p['updates_per_pass'], 'A pass ends at its last registered point')
    return [k * p['updates_per_pass'] + s for k in range(p['cap']) for s in p['points_per_pass']]


def pass_points(rp, k):
    per = rp['passes']['updates_per_pass']
    return [(k - 1) * per + s for s in rp['passes']['points_per_pass']]


def pass_of(rp, step):
    return (step - 1) // rp['passes']['updates_per_pass'] + 1


def pass_seed(seed, k):
    return int(identity([seed, k, 'plateau-pass-v1'])[:8], 16) % (2**31 - 1)


def pass_schedule(pair_ids, first, seed, passes, batch):
    """Pass 1 is the seed's registered schedule; every later pass is a new shuffle of the same pairs, padded alike."""
    from .rlcore import prompt_schedule
    require(set(first) == set(pair_ids) and len(first) % batch == 0, 'First pass is not this half padded to whole updates')
    out = list(first)
    for k in range(2, passes + 1):
        out += prompt_schedule(pair_ids, pass_seed(seed, k), batch)
    require(len(out) == passes * len(first), 'Passes differ in length')
    return out


def arms(rp):
    """(kind, seed) of every registered trajectory, main arms first."""
    return [(kind, seed) for kind, ph in rp['phases'].items() for seed in ph['seeds']]


def first_pass(rp, kind, seed):
    """First pass trained in this run: 1, or the pass after the resume point."""
    resume = rp['phases'][kind].get('resume', {}).get(str(seed))
    if not resume:
        return 1
    require(resume['step'] % rp['passes']['updates_per_pass'] == 0, 'An arm resumes at the end of a pass')
    return resume['step'] // rp['passes']['updates_per_pass'] + 1


def arm_cap(rp, kind):
    """Last pass an arm may train: the cap of the run, or the arm's own lower limit (optional arm)."""
    return min(rp['phases'][kind].get('cap', rp['passes']['cap']), rp['passes']['cap'])


def smoothed(f1, points, window):
    """Mean Dev F1 of the last `window` scored points of a pass; None if one is missing."""
    last = points[-window:]
    if len(last) < window or any(step not in f1 for step in last):
        return None
    return sum(f1[step] for step in last) / window


def decide(f1, k, rp, behaviour_stop_step=None, cap=None):
    """The registered plateau decision at the end of pass k. f1: step -> Dev F1 of the scored checkpoints."""
    rule, cap = rp['plateau'], cap or rp['passes']['cap']
    now = smoothed(f1, pass_points(rp, k), rule['window'])
    before = smoothed(f1, pass_points(rp, k - 1), rule['window']) if k > 1 else None
    out = dict(**{'pass': k}, smoothed=now, previous_smoothed=before, gain=None, plateau=False, stop=False, reason=None, stop_pass=None)
    if behaviour_stop_step is not None:
        return dict(out, stop=True, reason='behaviour_stop', stop_pass=k)
    require(now is not None, f'Pass {k} is not fully scored')
    if k >= rule['first_decision_pass']:
        require(before is not None, f'Pass {k - 1} is not fully scored')
        out.update(gain=now - before, plateau=now - before < rule['min_gain'])
    if out['plateau']:
        return dict(out, stop=True, reason='plateau', stop_pass=k)
    if k == cap:
        return dict(out, stop=True, reason='cap', stop_pass=k)
    return out


def final_step(f1, last_step, first_step=1):
    """Highest Dev F1 among the scored checkpoints from first_step to last_step; the earliest on ties."""
    steps = [s for s in f1 if first_step <= s <= last_step]
    if not steps:
        return None
    return min(steps, key=lambda s: (-f1[s], s))


def optional_is_tested(optional_f1, main_f1s):
    """The optional arm's final model goes to Test and BC8 only if its Dev F1 is strictly above every main final model."""
    return optional_f1 is not None and all(optional_f1 > f for f in main_f1s)


def arm_name(kind, seed):
    return f'{kind}_{seed}'


# ---- stages ----

def policy(run):
    from .rlcore import reason_policy
    rp = reason_policy(run)
    require(rp.get('experiment') == 'plateau', 'Not a plateau run')
    return rp


def imported(run):
    receipt = load(run / 'plateau_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def imported_adapter(run, name):
    adapter = run / 'imported' / name / 'adapter'
    require(artifacts(adapter) == imported(run)['adapters'][name]['files'], 'Imported adapter changed: ' + name)
    return adapter


def resume_source(run, seed, kind):
    """Committed checkpoint of an earlier run that this arm continues (verified again when it is copied)."""
    return imported(run)['resume'][arm_name(kind, seed)]


def journal(folder, run_manifest):
    from .convert import journal_reference
    return journal_reference(folder, run_manifest)


def source_points(source, seed, steps, final_step_):
    return {step: source / (f'dev_{SOURCE_KIND}_{seed}' if step == final_step_ else f'dev_{SOURCE_KIND}_{seed}_step_{step}') for step in steps}


def plateau_import(run):
    from transformers import AutoTokenizer
    from .. import gpu
    from ..targets import encode, prompt
    from .loop2 import same_data
    from .rlcore import class_weights, part_rows
    from .train import epoch_folder, verify_epoch
    request = load(run / 'request.json')
    part2 = Path(request['recover_from'])
    require(not (run / 'plateau_import.json').exists(), 'Preserve existing import')
    fm, _ = checked(run)
    rp = policy(run)
    old = load(part2 / 'loop2_import.json')
    part1, rerun = Path(old['part1_run']), Path(old['grpo_rerun'])
    manifests = {}
    for name, source in (('part1', part1), ('grpo_rerun', rerun), ('part2', part2)):
        m = load(source / 'frozen/manifest.json')
        for file, digest in m['files'].items():
            require(sha(source / 'frozen' / file) == digest, f'{name} run input changed: {file}')
        require(same_data(fm, m), f'New freeze differs from the {name} data; stop')
        require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs: ' + name)
        require(load(run / 'split.json')['documents'] == load(source / 'split.json')['documents'], 'Document split differs: ' + name)
        manifests[name] = sha(source / 'frozen/manifest.json')
    seed0, per, cap = 3407, rp['passes']['updates_per_pass'], rp['passes']['cap']
    rows_a, rows_b = part_rows(run, 'A'), part_rows(run, 'B')

    # SFT 1 of seed 3407: linked read-only, as in the GRPO rerun. It is the parent and KL reference of that trajectory.
    target = (part1 / f'train_think_{seed0}').resolve()
    link = run / f'train_think_{seed0}'
    require(not link.exists() and not link.is_symlink(), 'Preserve existing parent link')
    link.symlink_to(target, target_is_directory=True)
    ep = epoch_folder(run, 'think', seed0, 1)
    sft1_sig = load(ep / 'completed.json')['signature']
    verify_epoch(link, 1, sft1_sig)
    require(sft1_sig['arm'] == 'think' and sft1_sig['seed'] == seed0 and sft1_sig['data'] == manifests['part1'], 'SFT 1 was not trained on the part-1 freeze')

    # Stage-0 traces of half A: the targets SFT 1 was trained on; seed 3408 trains its SFT 1 on the same ones.
    m0 = load(part1 / 'traces/stage0_A/manifest.json')
    require(sha(part1 / 'traces/stage0_A/traces.json') == m0['traces_sha256'], 'Part-1 stage-0 traces changed')
    traces0 = load(part1 / 'traces/stage0_A/traces.json')
    require([t['pair_id'] for t in traces0] == [r['pair_id'] for r in rows_a], 'Stage-0 traces do not cover half A exactly')
    folder = run / 'traces/stage0_A'
    targets = run / 'targets_reason'
    require(not folder.exists() and not targets.exists(), 'Preserve existing traces and targets')
    save(folder / 'traces.json', traces0)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder / 'traces.json'),
         imported_from=str(part1 / 'traces/stage0_A'), source_traces_sha256=m0['traces_sha256'], origin=m0['origin'], stats=m0['stats'],
         acceptance=m0['acceptance']))
    by = {t['pair_id']: t for t in traces0}
    train = [dict(r, reasoning=by[r['pair_id']]['reasoning'], trace_source=by[r['pair_id']]['source']) for r in rows_a]
    require(train == load(part1 / 'targets_reason/train.json'), 'Rebuilt SFT 1 targets differ from the part-1 targets')
    save(targets / 'train.json', train)
    save(targets / 'manifest.json', dict(sources=sources(), files=artifacts(targets), frozen_sha256=sha(run / 'frozen/manifest.json'),
         trace_set='stage0_A', traces_sha256=sha(folder / 'traces.json'), split_part='A', gold_labels=True))
    tok = AutoTokenizer.from_pretrained(gpu.locked(run / 'models.json', 'student'), local_files_only=True)
    evaluated = [r for split in ('dev', *rp['final']['splits']) for r in load(run / f'frozen/{split}.json')]
    lengths = [len(encode(r, tok, 'think', 4096)['input_ids']) for r in train]
    prompts = [len(tok.encode(prompt(r, tok, 'think'), add_special_tokens=False)) for r in load(run / 'frozen/train.json') + evaluated]
    require(max(prompts) + rp['sampling']['max_new_tokens'] <= 4096, 'Reasoning prompt exceeds context')
    save(run / 'token_audit_think.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
         targets=sha(targets / 'manifest.json'), train_pairs=len(train), max_train_tokens=max(lengths), max_prompt_tokens=max(prompts)))

    # Control targets of seed 3407: the SFT-1 probe traces of half B, as in the original control.
    mb = load(part1 / 'traces/sft1_B/manifest.json')
    require(sha(part1 / 'traces/sft1_B/traces.json') == mb['traces_sha256'], 'Part-1 half-B traces changed')
    traces_b = load(part1 / 'traces/sft1_B/traces.json')
    require([t['pair_id'] for t in traces_b] == [r['pair_id'] for r in rows_b], 'Half-B traces do not cover half B exactly')
    folder_b = run / f'traces/sft1_B_{seed0}'
    save(folder_b / 'traces.json', traces_b)
    save(folder_b / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder_b / 'traces.json'),
         imported_from=str(part1 / 'traces/sft1_B'), source_traces_sha256=mb['traces_sha256'], origin=mb['origin'], stats=mb['stats'],
         acceptance=mb['acceptance']))
    probe = load(part1 / 'probe_B.json')
    require(probe['passed'], 'Part-1 signal probe did not pass')

    # Pass schedules. Pass 1 is the registered half-B schedule, identical to the one the resumed trajectories used.
    ids_b, schedules = [r['pair_id'] for r in rows_b], {}
    for seed in rp['seeds']:
        first = load(run / 'schedules' / f'B_{seed}.json')
        if seed == seed0:
            for name, source in (('grpo_rerun', rerun), ('part2', part2)):
                require(load(source / 'schedules' / f'B_{seed}.json') == first, f'Half-B schedule differs from the {name} run')
        batches = {ph['prompts_per_update'] for ph in rp['phases'].values() if seed in ph['seeds']}
        require(len(batches) == 1, 'One update size for every arm of a seed')
        path = run / 'schedules' / f'B_{seed}_passes.json'
        require(not path.exists(), 'Preserve existing pass schedule')
        save(path, pass_schedule(ids_b, first, seed, cap, batches.pop()))
        schedules[str(seed)] = dict(sha256=sha(path), first_pass_sha256=sha(run / 'schedules' / f'B_{seed}.json'), prompts=len(load(path)))

    # Adapters copied so that the run never depends on a path that may move.
    ep2 = part2 / f'train_think_{seed0}/epochs/epoch_1'
    proof2 = load(ep2 / 'completed.json')
    require(proof2['passed'] and proof2['adapter'] == artifacts(ep2 / 'adapter') and proof2['signature']['arm'] == 'think', 'SFT 2 adapter missing or changed')
    shutil.copytree(ep2 / 'adapter', run / 'imported/sft2/adapter')
    require(artifacts(run / 'imported/sft2/adapter') == proof2['adapter'], 'SFT 2 copy differs')
    adapters = dict(sft2=dict(source=str(ep2 / 'adapter'), files=proof2['adapter']))

    # Committed checkpoints to resume, with proof that each belongs to the parent, reward and schedule registered here.
    weights = class_weights(r['true_label'] for r in rows_b)
    parents = dict(grpo_rerun=artifacts(ep / 'adapter'), part2=proof2['adapter'])
    runs = dict(grpo_rerun=rerun, part2=part2)
    resume = {}
    for kind, ph in rp['phases'].items():
        for seed, spec in ph.get('resume', {}).items():
            source = runs[spec['source']] / f'train_{spec["kind"]}_{seed}'
            step = spec['step']
            receipt = load(source / 'receipts' / f'step_{step:06d}.json')
            export = source / 'exports' / f'step_{step}'
            proof = load(export / 'completed.json')
            require(receipt['step'] == step and artifacts(source / receipt['checkpoint']) == receipt['checkpoint_files'] and
                    proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'Checkpoint to resume changed')
            for name in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json'):
                require((source / receipt['checkpoint'] / name).is_file(), 'Checkpoint to resume has no ' + name)
            require(load(source / 'signature.json')['parent'] == parents[spec['source']], 'Checkpoint to resume was trained from another parent')
            ref = load(source / 'reference.json')
            require(ref['beta'] == ph['beta'] and ref['scale_rewards'] == ph['scale_rewards'] and ref['reward_weights'] == weights and
                    ref['behaviour_stop'] == ph['behaviour'], 'Checkpoint to resume was trained with other GRPO settings')
            require(ref['config']['learning_rate'] == rp['continuation_learning_rate'] and ref['config']['lr_scheduler_type'] == 'constant',
                    'Checkpoint to resume used another learning rate or schedule')
            resume[arm_name(kind, int(seed))] = dict(folder=str(source), step=step, adapter=proof['adapter'],
                receipt_sha256=sha(source / 'receipts' / f'step_{step:06d}.json'), source=spec['source'],
                earlier_micro_batch=ref['config']['per_device_train_batch_size'])

    # Dev journals of the earlier trajectories (same Dev data): parents, the scored grid points up to the resume point.
    points = rp['passes']['points_per_pass']
    journals = dict(sft1_3407=journal(part1 / f'dev_think_{seed0}_epoch_1', fm), sft2_3407=journal(part2 / f'dev_think_{seed0}_epoch_1', fm))
    earlier = {arm_name('p_grpo', seed0): source_points(rerun, seed0, points, per), arm_name('p_grpo2', seed0): source_points(part2, seed0, points, per)}
    curves = {name: {str(step): journal(folder, fm) for step, folder in folders.items()} for name, folders in earlier.items()}
    old_control = {str(step): journal(part1 / (f'dev_r_control_{seed0}' if step == per else f'dev_r_control_{seed0}_step_{step}'), fm) for step in points}
    save(run / 'plateau_import.json', dict(protocol=rp['protocol'], part1_run=str(part1), grpo_rerun=str(rerun), part2_run=str(part2),
        sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'), frozen_manifests=manifests,
        sft1_3407=dict(link=str(link), target=str(target), adapter=artifacts(ep / 'adapter'), training_signature=sft1_sig),
        traces=dict(stage0_A=dict(sha256=sha(folder / 'traces.json'), source_sha256=m0['traces_sha256'], stats=m0['stats']),
                    sft1_B_3407=dict(sha256=sha(folder_b / 'traces.json'), source_sha256=mb['traces_sha256'], stats=mb['stats'])),
        probe_B_3407={k: v for k, v in probe.items() if k not in ('sample_counts', 'sources')},
        schedules=schedules, adapters=adapters, resume=resume, reward_weights=weights,
        dev_journals=journals, earlier_points=curves, original_control_3407=old_control,
        data_files_identical=True, split_identical=True))
    print('PLATEAU_IMPORT', json.dumps(dict(resume={k: v['step'] for k, v in resume.items()},
          earlier={k: {s: round(j['biored_f1'], 4) for s, j in c.items()} for k, c in curves.items()})), flush=True)


def probe(run, seed):
    """Signal probe of a freshly trained SFT 1 on held-out half B: gates GRPO and yields the control's targets."""
    from .reason_stages import make_sampler, reward_groups, write_traces
    from .rlcore import parent_adapter, part_rows
    from .split_stages import group_summary
    checked(run)
    rp = policy(run)
    out = run / f'probe_B_{seed}.json'
    if out.exists():
        require(load(out)['passed'], 'Signal probe failed earlier; redesign instead of rerunning')
        return
    require(seed in rp['seeds'] and not (run / f'train_think_{seed}').is_symlink(), 'The probe is for an SFT 1 trained in this run')
    n = rp['sampling']['group_size']
    rows = part_rows(run, 'B')
    sample, _ = make_sampler(run, seed, parent_adapter(run, seed, 'think'))
    # Same streams as the part-1 probe of half B (3: samples, 4: hinted), positional seeds, with this seed.
    groups = sample(rows, 'think', n, stream=3)
    summary = group_summary(reward_groups(groups), rp['probe']['min_mixed_group_fraction'], 16)
    solved = {g['pair_id'] for g in groups if any(s['decision'] == g['true_label'] for s in g['samples'])}
    unsolved = [r for r in rows if r['pair_id'] not in solved]
    hinted = sample(unsolved, 'think', rp['sampling']['hinted_samples'], hinted=True, stream=4) if unsolved else []
    _, stats = write_traces(run, f'sft1_B_{seed}', rows, groups, hinted, 'SFT-1 reasoning model of this seed (one epoch on part A traces)')
    invalid = sum(s['decision'] is None for g in groups for s in g['samples'])
    save(out, dict(summary, part='B', seed=seed, seen_in_sft=False, invalid_sample_fraction=invalid / (len(groups) * n),
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / (len(groups) * n), trace_stats=stats,
         sources=sources(), data=sha(run / 'frozen/manifest.json'),
         note='Eight samples per prompt at temperature 1 from the SFT-1 reasoning model; Dev is not used.'))
    print('SIGNAL_PROBE', seed, {k: summary[k] for k in ('prompts', 'mixed_groups', 'mixed_group_fraction', 'unanimous_wrong', 'passed')}, flush=True)
    require(summary['passed'], 'Too few mixed reward groups on held-out prompts: GRPO has no signal; stop and redesign')


def decision_path(run, kind, seed, k):
    return run / f'plateau_{kind}_{seed}_pass_{k}.json'


def stopped_before(run, kind, seed, k):
    """The decision that ended this arm before pass k, or None."""
    rp = policy(run)
    if k <= first_pass(rp, kind, seed):
        return None
    d = load(decision_path(run, kind, seed, k - 1))
    return d if d['stop'] else None


def train_pass(run, kind, seed, k):
    """One pass of one arm; nothing to do once the arm's plateau decision says stop."""
    from .rltrain import train
    checked(run)
    rp = policy(run)
    require((kind, seed) in arms(rp) and first_pass(rp, kind, seed) <= k <= arm_cap(rp, kind), 'Unregistered pass')
    stop = stopped_before(run, kind, seed, k)
    if stop:
        save(run / f'train_{kind}_{seed}_pass_{k}_skipped.json', dict(**{'pass': k}, reason=stop['reason'], stop_pass=stop['stop_pass']))
        print('PASS_SKIPPED', kind, seed, k, stop['reason'], flush=True)
        return
    train(run, seed, kind, until=k * rp['passes']['updates_per_pass'])


def behaviour_stop(run, kind, seed):
    path = run / f'train_{kind}_{seed}/behaviour_stop.json'
    return load(path) if path.exists() else None


def dev_folder(run, kind, seed, step):
    return run / f'dev_{kind}_{seed}_step_{step}'


def dev(run, kind, seed, point):
    """Greedy Dev evaluation of one scored checkpoint of this run."""
    from .evaluate import generate
    from .rlcore import phase
    checked(run)
    rp = policy(run)
    grid = pass_grid(rp)
    require((kind, seed) in arms(rp) and 1 <= point <= len(grid), 'Unregistered checkpoint')
    step = grid[point - 1]
    ph = phase(run, seed, kind)
    require(step in ph['checkpoints'] and not (ph['resume'] and step == ph['resume']['step']), 'Checkpoint is not scored in this run')
    skipped = run / f'dev_{kind}_{seed}_step_{step}_skipped.json'
    stop, bstop = stopped_before(run, kind, seed, pass_of(rp, step)), behaviour_stop(run, kind, seed)
    if stop or (bstop and bstop['last_committed_checkpoint'] < step):
        save(skipped, dict(step=step, reason=stop['reason'] if stop else 'behaviour_stop'))
        print('DEV_SKIPPED', kind, seed, step, flush=True)
        return
    export = run / f'train_{kind}_{seed}/exports/step_{step}'
    proof = load(export / 'completed.json')
    require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'Checkpoint export changed')
    generate(run, export / 'adapter', dev_folder(run, kind, seed, step), 'dev', seed, ph['arm'], dict(kind=kind, checkpoint=step))


def scored(run, kind, seed):
    """step -> (Dev folder, scores) of every scored checkpoint of an arm: this run's and, before a resume point, the source run's."""
    from .split_stages import scores
    rp, receipt = policy(run), imported(run)
    out = {}
    for step, entry in receipt['earlier_points'].get(arm_name(kind, seed), {}).items():
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Imported Dev journal changed')
        out[int(step)] = (Path(entry['folder']), scores(Path(entry['folder'])))
    for step in pass_grid(rp):
        folder = dev_folder(run, kind, seed, step)
        if (folder / 'completed.json').exists():
            require(step not in out, 'Checkpoint scored twice')
            out[step] = (folder, scores(folder))
    return out


def parent_journal(run, kind, seed):
    """Dev journal of the arm's parent model."""
    receipt = imported(run)
    if policy(run)['phases'][kind]['parent'] == 'sft2':
        return Path(receipt['dev_journals']['sft2_3407']['folder'])
    if (run / f'train_think_{seed}').is_symlink():
        return Path(receipt['dev_journals'][f'sft1_{seed}']['folder'])
    return run / f'dev_think_{seed}_epoch_1'


def decide_pass(run, kind, seed, k):
    """The registered plateau decision of one arm at the end of pass k."""
    checked(run)
    rp = policy(run)
    require((kind, seed) in arms(rp) and first_pass(rp, kind, seed) <= k <= arm_cap(rp, kind), 'Unregistered pass')
    out = decision_path(run, kind, seed, k)
    if out.exists():
        return
    stop = stopped_before(run, kind, seed, k)
    if stop:
        save(out, dict(**{'pass': k}, stop=True, reason=stop['reason'], stop_pass=stop['stop_pass'], inherited=True, plateau=stop.get('plateau', False)))
        return
    f1 = {step: s['biored_f1'] for step, (_, s) in scored(run, kind, seed).items()}
    bstop = behaviour_stop(run, kind, seed)
    d = decide(f1, k, rp, bstop['step'] if bstop else None, arm_cap(rp, kind))
    save(out, dict(d, kind=kind, seed=seed, scored={str(s): f1[s] for s in sorted(f1)}, rule=rp['plateau']['rule'], inherited=False,
         behaviour_stop=bstop, sources=sources()))
    print('PLATEAU_DECISION', kind, seed, k, {x: d[x] for x in ('smoothed', 'previous_smoothed', 'gain', 'stop', 'reason')}, flush=True)


def finals(run, optional=False):
    """Final model of every main arm (or of every optional arm) by the registered rule."""
    rp = policy(run)
    per = rp['passes']['updates_per_pass']
    out = {}
    for kind, seed in arms(rp):
        if bool(rp['phases'][kind].get('optional')) != optional:
            continue
        last = load(decision_path(run, kind, seed, arm_cap(rp, kind)))
        require(last['stop'], 'Arm has no stop decision')
        points = scored(run, kind, seed)
        f1 = {step: s['biored_f1'] for step, (_, s) in points.items()}
        resume = rp['phases'][kind].get('resume', {}).get(str(seed))
        step = final_step(f1, last['stop_pass'] * per, resume['step'] if resume else 1)
        entry = dict(kind=kind, seed=seed, stop_pass=last['stop_pass'], reason=last['reason'], step=step, dev=None, adapter=None, files=None, dev_folder=None)
        if step is not None:
            export = run / f'train_{kind}_{seed}/exports/step_{step}'
            proof = load(export / 'completed.json')
            require(proof['passed'] and proof['step'] == step and artifacts(export / 'adapter') == proof['adapter'], 'Final checkpoint export changed')
            entry.update(dev=points[step][1], adapter=str(export / 'adapter'), files=proof['adapter'], dev_folder=str(points[step][0]))
        out[arm_name(kind, seed)] = entry
    return out


def freeze_path(run, optional=False):
    return run / ('plateau_freeze_optional.json' if optional else 'plateau_freeze.json')


def freeze(run, optional=False):
    """Fix final models from Dev before any Test or BC8 inference with them.

    The main arms (GRPO and control, both seeds) are frozen as soon as they have stopped, so their results do not
    wait for the optional arm. The optional arm is frozen afterwards and is tested only if it is the best model.
    """
    checked(run)
    rp = policy(run)
    out = freeze_path(run, optional)
    require(not out.exists(), 'Preserve the existing freeze receipt')
    models = finals(run, optional)
    for m in models.values():
        require(not any((final_folder(run, m['kind'], m['seed'], split) / 'rows.jsonl').exists() for split in rp['final']['splits']),
                'Test/BC8 inference before the freeze receipt; stop')
    extra = {}
    if optional:
        main = load(freeze_path(run))
        require(main['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json'), 'Main freeze belongs to another freeze')
        main_f1 = [m['dev']['biored_f1'] for m in main['models'].values() if m['dev']]
        names = [n for n, m in models.items() if optional_is_tested(m['dev']['biored_f1'] if m['dev'] else None, main_f1)]
        everything = dict(main['models'], **models)
        best = max((n for n, m in everything.items() if m['dev']), key=lambda n: everything[n]['dev']['biored_f1'], default=None)
        extra = dict(main_freeze_sha256=sha(freeze_path(run)), best_explanation_model=best,
                     best_explanation_rule='Highest Dev F1 among all final models; a main arm on ties')
    else:
        require(not any(run.glob('final_*/rows.jsonl')), 'Test/BC8 inference before the freeze receipt; stop')
        names = [n for n, m in models.items() if m['dev']]
    save(out, dict(protocol=rp['protocol'], rule=rp['plateau']['final_model'], test_rule=rp['final'], models=models, tested=names,
         frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
         scope={k: load(run / 'frozen/manifest.json')['scope'][k] for k in rp['final']['splits']}, sources=sources(), **extra))
    print('PLATEAU_FREEZE', 'optional' if optional else 'main',
          {n: (m['step'], m['reason'], round(m['dev']['biored_f1'], 4) if m['dev'] else None) for n, m in models.items()}, 'tested', names, flush=True)


def final_folder(run, kind, seed, split):
    return run / f'final_{split}_{kind}_{seed}'


def final_eval(run, kind, seed, split):
    from .evaluate import generate
    checked(run)
    rp = policy(run)
    path = freeze_path(run, bool(rp['phases'][kind].get('optional')))
    receipt = load(path)
    require(receipt['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json') and split in rp['final']['splits'], 'Freeze changed or unknown split')
    name = arm_name(kind, seed)
    if name not in receipt['tested']:
        save(run / f'final_{split}_{kind}_{seed}_skipped.json', dict(model=name, reason='Not among the models registered for Test and BC8'))
        print('FINAL_SKIPPED', name, split, flush=True)
        return
    model = receipt['models'][name]
    adapter = Path(model['adapter'])
    require(artifacts(adapter) == model['files'], 'Frozen final adapter changed')
    generate(run, adapter, final_folder(run, kind, seed, split), split, seed, rp['phases'][kind]['arm'],
             dict(model=name, step=model['step'], freeze_sha256=sha(path)))


def pass_diagnostics(run, kind, seed):
    """Sampled behaviour per pass of a GRPO arm, from the per-update records (not used for any decision)."""
    rp = policy(run)
    per, out = rp['passes']['updates_per_pass'], {}
    steps = [load(p) for p in sorted((run / f'train_{kind}_{seed}/steps').glob('step_*.json'))]
    for k in sorted({pass_of(rp, s['step']) for s in steps}):
        chunk = [s for s in steps if pass_of(rp, s['step']) == k]
        groups, samples = sum(s['prompt_exposures'] for s in chunk), sum(s['samples'] for s in chunk)
        correct = sum(c['correct'] for s in chunk for c in s['class_counts'].values())
        out[str(k)] = dict(updates=len(chunk), complete=len(chunk) == per, mixed_group_fraction=1 - sum(s['zero_variance_groups'] for s in chunk) / groups,
            sampled_accuracy=correct / samples, sampled_predicted_relation_share=sum(s['predicted_relation'] for s in chunk) / samples,
            sampled_invalid_fraction=sum(s['invalid'] for s in chunk) / samples, mean_kl=sum(s['mean_kl'] for s in chunk) / len(chunk),
            sampled_tokens=sum(s['sampled_tokens'] for s in chunk))
    return out


def report(run):
    checked(run)
    rp, receipt = policy(run), imported(run)
    receipts = {False: load(freeze_path(run)), True: load(freeze_path(run, True))}
    require(not (run / 'plateau_comparison.json').exists(), 'Preserve the existing report')
    per, cap = rp['passes']['updates_per_pass'], rp['passes']['cap']
    models = dict(finals(run), **finals(run, True))
    frozen = dict(receipts[False]['models'], **receipts[True]['models'])
    require({n: (m['step'], m['dev']) for n, m in models.items()} == {n: (m['step'], m['dev']) for n, m in frozen.items()},
            'Final models changed after the freeze')
    tested = receipts[False]['tested'] + receipts[True]['tested']
    equivalent = sorted(set(receipt['frozen_manifests'].values()))
    curves, decisions, diagnostics, comparisons = {}, {}, {}, {}

    def paired(name, left, right):
        compare(run / 'frozen', Path(left), Path(right), run / f'{name}.json', equivalent)
        comparisons[name] = {k: load(run / f'{name}.json')[k] for k in ('delta', 'document_bootstrap_95')}

    points = {}
    for kind, seed in arms(rp):
        name = arm_name(kind, seed)
        points[name] = scored(run, kind, seed)
        curves[name] = {str(step): s for step, (_, s) in sorted(points[name].items())}
        decisions[name] = [load(decision_path(run, kind, seed, k)) for k in range(first_pass(rp, kind, seed), arm_cap(rp, kind) + 1)]
        if rp['phases'][kind]['grpo']:
            diagnostics[name] = pass_diagnostics(run, kind, seed)
        if models[name]['dev']:
            paired(f'{name}_final_vs_parent', parent_journal(run, kind, seed), models[name]['dev_folder'])
    for seed in rp['seeds']:
        g, c = arm_name('p_grpo', seed), arm_name('p_control', seed)
        if models[g]['dev'] and models[c]['dev']:
            paired(f'grpo_final_vs_control_final_{seed}', models[c]['dev_folder'], models[g]['dev_folder'])
        for k in range(1, cap + 1):
            if k * per in points[g] and k * per in points[c]:
                paired(f'grpo_vs_control_{seed}_pass_{k}', points[c][k * per][0], points[g][k * per][0])
        # The loop reached GRPO 2 after the same number of GRPO updates plus a distillation and restart.
        loop = receipt['earlier_points'][arm_name('p_grpo2', 3407)][str(per)]
        if 2 * per in points[g]:
            paired(f'grpo_two_passes_{seed}_vs_loop_grpo2', loop['folder'], points[g][2 * per][0])
    final = {}
    for name in tested:
        m = frozen[name]
        final[name] = {}
        for split in rp['final']['splits']:
            _, summary, sig = completed(final_folder(run, m['kind'], m['seed'], split), split)
            require(summary['official_reconciled'] and sig['freeze_sha256'] == sha(freeze_path(run, bool(rp['phases'][m['kind']].get('optional')))),
                    'Unregistered or unreconciled final evaluation')
            final[name][split] = {k: summary[k] for k in FINAL_KEYS}
    probes = {'3407': receipt['probe_B_3407']}
    for seed in rp['seeds']:
        if (run / f'probe_B_{seed}.json').exists():
            probes[str(seed)] = {k: v for k, v in load(run / f'probe_B_{seed}.json').items() if k not in ('sample_counts', 'sources')}
    from .split_stages import scores
    parents = {arm_name(kind, seed): scores(parent_journal(run, kind, seed)) for kind, seed in arms(rp)}
    save(run / 'plateau_comparison.json', dict(protocol=rp['protocol'], question=rp['question'], rule=rp['plateau'], passes=rp['passes'],
        parents=parents, curves=curves, decisions=decisions, final_models={n: {k: m[k] for k in ('kind', 'seed', 'stop_pass', 'reason', 'step', 'dev')} for n, m in models.items()},
        tested=tested, best_explanation_model=receipts[True]['best_explanation_model'], final=final, comparisons=comparisons,
        grpo_pass_diagnostics=diagnostics, signal_probes=probes, resume={n: {k: v for k, v in r.items() if k != 'adapter'} for n, r in receipt['resume'].items()},
        original_control_3407={s: j['biored_f1'] for s, j in receipt['original_control_3407'].items()},
        changed_from_grpo_rerun=rp['changed_from_grpo_rerun'], references=rp['references'], rubric=rp['rubric'], test_inference=True,
        limits='Two seeds; seed 3407 resumes an earlier trajectory at update 682 with a different forward-pass batching and possibly another GPU type, '
               'seed 3408 has its own SFT 1. The plateau rule is a practical threshold on a smoothed Dev score, not a significance test. '
               'The stopping point and the final checkpoint are chosen on Dev, so final Dev scores are optimistic; Test and BC8 were run once per '
               'frozen model and chose nothing. Later passes repeat the half-B prompts. The optional arm has one seed and no control. '
               'Traces are accepted on label match and format only. Earlier, different models were evaluated on Test.'))
    files = [p for p in run.glob('*.json') if not p.name.endswith('_groups.json')]
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets_reason/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'final_*/summary.json',
                    'final_*/completed.json', 'final_*/rows.jsonl', 'final_*/signature.json', 'train_p_*/completed.json',
                    'train_p_*/reference.json', 'train_p_*/resume_import.json', 'train_p_*/steps/*.json', 'traces/*/manifest.json', '*tests.log'):
        files += sorted(run.glob(pattern))
    archive = run / 'reason_plateau_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('PLATEAU final', {n: (m['step'], m['reason'], round(m['dev']['biored_f1'], 4) if m['dev'] else None) for n, m in models.items()},
          '\nTEST/BC8', {n: {s: round(v['biored_f1'], 4) for s, v in f.items()} for n, f in final.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
