"""Submit the label-first loop (both rounds, both seeds) to Bender as chains of SLURM jobs.

Run on a Bender login node from the unpacked package root:
    python3 -m fresh_reasoning.bender.submit_lf --stage0 /path/to/stage0_A_traces.json
    python3 -m fresh_reasoning.bender.submit_lf --resume          # later: submit only what is still missing

Every job asks for the partition's maximum wall time. A job group has several attempts, each starting when the one
before has ended for any reason; an attempt continues from what is saved (see lf_steps.sh). GRPO and the SFT control
save their full training state before the limit, so a cancelled job loses nothing. No smoke or test jobs.

One experiment folder holds one copy of the code and, per seed, two run folders: round1 and round2.
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from ..contracts import ROOT, artifacts, load, require, save, sha

PARTITION, WALL, WALL_SECONDS = 'A40short', '08:00:00', 8 * 3600  # The partition maximum; A40medium runs one job per user.
EXCLUDE = 'node-02,node-05,node-06'  # As in every earlier Bender run (broken nodes and the A100 node).
CPU = dict(cpus=4, mem='48GB', gpu=False)
GPU = dict(cpus=8, mem='64GB', gpu=True)
# Attempts per job group. Training groups get many, because their speed on an A40 is not known in advance; spare
# attempts are cancelled as soon as the group is done.
ATTEMPTS = dict(cpu=2, gpu=3, grpo=16, control=8)
CONFIG_SHA = '8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a'
ARM = 'label_first'
SEEDS = (3407, 3408)
POINTER = 'lf_loop_bender_latest.env'


def plan(seed, steps=(171, 342, 513, 682)):
    """Job groups of one seed in submission order: dict(name, round, resources, attempts, parents, stages).
    A stage is (stage, kind, seed, epoch, marker); the marker file (or one of its alternatives) means the stage is done."""
    groups = []

    def add(name, rnd, res, attempts, parents, stages):
        groups.append(dict(name=name, round=rnd, res=res, attempts=ATTEMPTS[attempts], parents=list(parents),
                           stages=[(stage, kind, seed, epoch, marker) for stage, kind, epoch, marker in stages]))

    def scored(kind):
        points = [('rl_dev_step', kind, k, f'dev_{kind}_{seed}_step_{step}/completed.json|dev_{kind}_{seed}_step_{step}_skipped.json')
                  for k, step in enumerate(steps[:-1], 1)]
        return points + [('rl_dev', kind, 1, f'dev_{kind}_{seed}/completed.json|dev_{kind}_{seed}_skipped.json')]

    def round_groups(rnd, grpo, control, first, before):
        n = rnd[-1]
        add(f'prep{n}', rnd, CPU, 'cpu', before, [('validate', 'direct', 1, 'validation.json'),
            (f'prepare_lf{n}', 'direct', 1, 'targets/manifest.json'), ('rl_prepare', 'direct', 1, 'import.json'), first])
        sft_parent = f'prep{n}'
        if n == '2':
            add('distill', rnd, GPU, 'gpu', ['prep2'], [('lf2_distill', 'direct', 1, 'distill_A.json'), ('lf2_merge', 'direct', 1, 'distill1.json')])
            sft_parent = 'distill'
        add(f'sft{n}', rnd, GPU, 'gpu', [sft_parent], [('train', ARM, 1, f'train_{ARM}_{seed}/completed.json')])
        add(f'dev{n}', rnd, GPU, 'gpu', [f'sft{n}'], [('dev', ARM, 1, f'dev_{ARM}_{seed}_epoch_1/completed.json')])
        add(f'probe{n}', rnd, GPU, 'gpu', [f'sft{n}'], [(f'lf{n}_probe', 'direct', 1, 'probe_B.json')])
        add(f'grpo{n}', rnd, GPU, 'grpo', [f'probe{n}'], [('rl_train', grpo, 1, f'train_{grpo}_{seed}/completed.json')])
        add(f'control{n}', rnd, GPU, 'control', [f'probe{n}'], [('rl_train', control, 1, f'train_{control}_{seed}/completed.json')])
        add(f'dev_grpo{n}', rnd, GPU, 'gpu', [f'grpo{n}'], scored(grpo))
        add(f'dev_control{n}', rnd, GPU, 'gpu', [f'control{n}'], scored(control))
        return [f'dev{n}', f'dev_grpo{n}', f'dev_control{n}']

    done1 = round_groups('round1', 'f_grpo', 'f_control', ('lf1_import', 'direct', 1, 'lf1_import.json'), [])
    done2 = round_groups('round2', 'l_grpo', 'l_control', ('lf2_import', 'direct', 1, 'lf2_import.json'), done1)
    add('freeze', 'round2', CPU, 'cpu', done2, [('lf2_freeze', 'direct', 1, 'lf2_freeze.json')])
    for split in ('test', 'bc8'):
        add(f'final_{split}', 'round2', GPU, 'gpu', ['freeze'],
            [(f'lf2_final_{split}', model, 1, f'final_{split}_{model}/completed.json|final_{split}_{model}_skipped.json')
             for model in ('sft2', 'l_grpo', 'l_control')])
    add('report', 'round2', CPU, 'cpu', ['final_test', 'final_bc8'], [('lf2_report', 'direct', 1, f'reason_lf_{seed}_report.tar.gz')])
    return groups


def stage_done(run, marker):
    return any((run / m).exists() for m in marker.split('|'))


def group_done(run, group):
    return all(stage_done(run, marker) for *_, marker in group['stages'])


def sbatch_args(root, run, seed, group, attempt, after):
    name = f"lf_{seed}_{group['name']}_a{attempt}"
    args = ['sbatch', '--parsable', f'--job-name={name}', f'--partition={PARTITION}', f'--time={WALL}', '--nodes=1', '--ntasks=1',
            f"--cpus-per-task={group['res']['cpus']}", f"--mem={group['res']['mem']}", f'--exclude={EXCLUDE}',
            f'--output={root}/logs/{name}_%j.out', f'--error={root}/logs/{name}_%j.err', '--kill-on-invalid-dep=yes']
    if group['res']['gpu']:
        args.append('--gres=gpu:1')  # As in earlier Bender scripts; --gpus=1 let three jobs share one GPU.
    if after:
        args.append('--dependency=afterany:' + ':'.join(after))
    return args + [f'{root}/code/fresh_reasoning/bender/lf_steps.sh'] + [','.join(map(str, s)) for s in group['stages']]


def submit_groups(root, seeds, base_env, dry_run, only_missing):
    """Submit the job chains. Returns the number of jobs. With only_missing, finished groups are left out."""
    jobs = root / 'jobs.tsv'
    count = 0
    for seed in seeds:
        last = {}  # group name -> job ID of its last attempt
        for group in plan(seed):
            run = root / f'seed_{seed}' / group['round']
            if only_missing and group_done(run, group):
                print(f"# seed {seed} {group['name']}: done")
                continue
            previous = None
            for attempt in range(1, group['attempts'] + 1):
                after = [previous] if previous else [last[p] for p in group['parents'] if p in last]
                args = sbatch_args(root, run, seed, group, attempt, after)
                env = dict(base_env, BIORED_RUN=str(run), BIORED_LF_ROOT=str(root), BIORED_GROUP=f"{seed}_{group['name']}",
                           BIORED_ATTEMPT=str(attempt), BIORED_ATTEMPTS=str(group['attempts']), BIORED_WALL_SECONDS=str(WALL_SECONDS))
                if dry_run:
                    job = f'DRY{count}'
                else:
                    result = subprocess.run(args, env=env, text=True, capture_output=True)
                    require(result.returncode == 0, f"sbatch failed for {group['name']}: {result.stderr.strip()}")
                    job = result.stdout.strip().split(';')[0]
                    require(re.fullmatch(r'\d+', job), 'Unexpected sbatch output: ' + result.stdout)
                    # Appended at once: a job that finishes early already finds its later attempts here.
                    with jobs.open('a') as f:
                        f.write(f"{job}\t{seed}_{group['name']}\t{attempt}\t{run}\t{' '.join(s[0] + ':' + s[1] for s in group['stages'])}\n")
                if attempt == 1:
                    print(f"{job:>10}  seed {seed}  {group['round']}  {group['name']:<14} x{group['attempts']:<3} after {','.join(after) or '-'}")
                previous = job
                count += 1
            last[group['name']] = previous
    return count


def checked_inputs(model, env):
    root = ROOT.parent
    upload = load(root / 'UPLOAD_SHA256.json')
    for name, digest in upload.items():
        require(sha(root / name) == digest, 'Package file changed: ' + name)
    runtime = env / 'biored_runtime'
    proof = load(runtime / 'completed.json')
    require(proof['passed'], 'Run fresh_reasoning/bender/setup_env.sh first')
    for name, digest in proof['files'].items():
        require(sha(runtime / name) == digest, 'Runtime receipt changed: ' + name)
    require(sha(model / 'config.json') == CONFIG_SHA, 'Qwen3-4B config.json differs from the BAF model')
    return root, upload, runtime


def submit(model, train, env, runs, stage0, seeds, dry_run=False):
    policy = load(ROOT / 'full_pipeline/reason_lf1_policy.json')
    require(all(s in policy['seeds'] for s in seeds), 'Unregistered seed')
    require(stage0.is_file() and sha(stage0) == policy['stage0']['traces_sha256'],
            'The stage-0 explanations file is missing or is not the registered file from BAF (sha256 differs)')
    root_code, upload, runtime = checked_inputs(model, env)
    base_env = dict(os.environ, BIORED_ENV=str(env), BIORED_MODEL=str(model), BIORED_TRAIN=str(train))
    if dry_run:
        print('Dry run: nothing is created or submitted.')
        print('Jobs:', submit_groups(Path('/DRY'), seeds, base_env, True, False))
        return
    require(shutil.which('sbatch'), 'sbatch not found: submit on a Bender login node')
    runs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='lf_loop_bender_v1_', dir=runs))
    (root / 'logs').mkdir()
    code = root / 'code'
    for name in upload:
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root_code / name, code / name)
    shutil.copy2(root_code / 'UPLOAD_SHA256.json', code / 'UPLOAD_SHA256.json')
    own = root / 'stage0_A_traces.json'  # The experiment keeps its own copy of the one imported file.
    shutil.copy2(stage0, own)
    require(sha(own) == policy['stage0']['traces_sha256'], 'Copy of the stage-0 explanations differs')
    print('Hashing the model for the run lock (a few minutes) ...', flush=True)
    student = dict(path=str(model), files=artifacts(model))
    for seed in seeds:
        r1, r2 = root / f'seed_{seed}/round1', root / f'seed_{seed}/round2'
        for run, mode, extra in ((r1, 'lf1', dict(stage0_traces=str(own))), (r2, 'lf2', dict(round1_run=str(r1)))):
            run.mkdir(parents=True)
            (run / 'code').symlink_to(code, target_is_directory=True)
            (run / 'runtime').symlink_to(runtime.resolve(), target_is_directory=True)
            save(run / 'request.json', dict(mode=mode, cluster='bender', seed=seed, runtime_receipt_sha256=sha(runtime / 'completed.json'),
                 runtime_origin=str(env), student=student, source_files=upload, train_pubtator=str(train), train_sha256=sha(train),
                 test_inference=mode == 'lf2', **extra))
    count = submit_groups(root, seeds, base_env, False, False)
    save(root / 'submission.json', dict(experiment='label-first loop', cluster='bender', seeds=list(seeds), jobs=count, root=str(root),
         partition=PARTITION, wall_time=WALL, env=str(env), model=str(model), train=str(train), jobs_sha256=sha(root / 'jobs.tsv')))
    pointer = Path.home() / POINTER
    pointer.write_text(''.join(f'export {k}={shlex.quote(v)}\n' for k, v in dict(LF_ROOT=str(root), LF_JOBS=str(root / 'jobs.tsv')).items()))
    print(f'Submitted {count} SLURM jobs.\nExperiment: {root}\nStatus pointer: {pointer}', flush=True)


def resume(root, force=False, dry_run=False):
    """Submit again whatever is not done yet. Safe to repeat; refuses while jobs of the experiment are still queued."""
    info = load(root / 'submission.json')
    model, env, train = Path(info['model']), Path(info['env']), Path(info['train'])
    checked_inputs(model, env)
    for name, digest in load(root / 'code/UPLOAD_SHA256.json').items():
        require(sha(root / 'code' / name) == digest, 'Experiment code changed: ' + name)
    if not dry_run:
        queued = subprocess.run(['squeue', '-u', os.environ.get('USER', ''), '-h', '-o', '%j'], text=True, capture_output=True).stdout.split()
        active = [j for j in queued if j.startswith('lf_')]
        require(force or not active, f'{len(active)} job(s) named lf_* are still queued. Wait for them or cancel them first (--force overrides).')
        for abort in sorted(root.glob('seed_*/ABORT')):
            print('Clearing', abort, ':', abort.read_text().strip())
            abort.rename(abort.with_name(f'ABORT_cleared_{len(list(abort.parent.glob("ABORT_cleared_*"))) + 1}'))
    base_env = dict(os.environ, BIORED_ENV=str(env), BIORED_MODEL=str(model), BIORED_TRAIN=str(train))
    count = submit_groups(root, info['seeds'], base_env, dry_run, True)
    print(f"{'Would submit' if dry_run else 'Submitted'} {count} job(s) for {root}", flush=True)


def main():
    home = Path.home()
    p = argparse.ArgumentParser()
    p.add_argument('--stage0', type=Path, help='traces.json of the stage-0 explanations of half A, copied from BAF (loop part 1)')
    p.add_argument('--resume', nargs='?', const='', help='Submit what is missing of an experiment (default: the one in ~/' + POINTER + ')')
    p.add_argument('--force', action='store_true', help='With --resume: submit although lf_* jobs are still queued')
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--model', type=Path, default=Path(os.environ.get('BIORED_MODEL', home / 'models/Qwen3-4B')))
    p.add_argument('--train', type=Path, default=Path(os.environ.get('BIORED_TRAIN', home / 'biored_official/BioRED/Train.PubTator')))
    p.add_argument('--env', type=Path, default=Path(os.environ.get('BIORED_ENV', home / 'biored_bender_env')))
    p.add_argument('--runs', type=Path, default=Path(os.environ.get('BIORED_RUNS', home / 'rl_biored/fresh_reasoning/runs')))
    p.add_argument('--dry-run', action='store_true', help='Print the job plan without creating or submitting anything')
    a = p.parse_args()
    if a.resume is not None:
        root = Path(a.resume) if a.resume else Path(re.search(r"LF_ROOT='?([^'\n]+)'?", (home / POINTER).read_text())[1])
        resume(root.resolve(), a.force, a.dry_run)
        return
    require(a.stage0, 'Give --stage0 (the stage-0 explanations copied from BAF) or --resume')
    submit(a.model.resolve(), a.train.resolve(), a.env.resolve(), a.runs.resolve(), a.stage0.resolve(), a.seeds, a.dry_run)


if __name__ == '__main__':
    main()
