"""Submit the round-1 Test and BC8 evaluation (mode round1) to Bender as chains of SLURM jobs.

Run on a Bender login node from the unpacked package root, after copying the round-1 inputs from BAF:
    python3 -m fresh_reasoning.bender.submit_round1 --inputs "$HOME/baf_round1_inputs"

--inputs is the folder that holds the three BAF run folders as copied (reason_plateau_v1_0ft5q8rq, reason_part1_v1_h7h1qn7c,
reason_grpo2_v1_0vn2rlc1), with only the files the import needs. The import then proves, exactly as on BAF, that each
adapter is the one behind its Dev journal and that Train, Dev, Test, BC8 and the base model are byte-identical.
Evaluation only, no training, no smoke or test jobs. The same evaluation may also run on BAF; the owner decided on
2026-11-29 that the first complete report is the one used.
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha
from .submit_lf import CPU, EXCLUDE, GPU, PARTITION, WALL, WALL_SECONDS, checked_inputs

RUNS = dict(plateau='reason_plateau_v1_0ft5q8rq', part1='reason_part1_v1_h7h1qn7c', rerun='reason_grpo2_v1_0vn2rlc1')
BAF_RUNS = '/cephfs/user/s07drexh/rl_biored/fresh_reasoning/runs'
POINTER = 'round1_bender_latest.env'
PREFIX = 'r1'


def plan():
    """Job groups in submission order: dict(name, res, attempts, parents, stages); a stage is (stage, kind, seed, epoch, marker)."""
    from ..full_pipeline.round1 import MODELS, SEEDS
    groups = [dict(name='prep', res=CPU, attempts=2, parents=[],
                   stages=[('validate', 'direct', 3407, 1, 'validation.json'), ('prepare_round1', 'direct', 3407, 1, 'targets/manifest.json'),
                           ('round1_import', 'direct', 3407, 1, 'round1_import.json')])]
    for split in ('bc8', 'test'):   # BC8 first: it takes longest
        for seed in SEEDS:
            groups.append(dict(name=f'{split}_{seed}', res=GPU, attempts=3, parents=['prep'],
                               stages=[(f'round1_final_{split}', model, seed, 1, f'final_{split}_{model}_{seed}/completed.json') for model in MODELS]))
    groups.append(dict(name='report', res=CPU, attempts=2, parents=[g['name'] for g in groups if g['res'] is GPU],
                       stages=[('round1_report', 'direct', 3407, 1, 'reason_round1_report.tar.gz')]))
    return groups


def checked_copies(inputs):
    """The copied BAF folders exist and hold what the import reads."""
    folders = {k: inputs / v for k, v in RUNS.items()}
    for name, folder in folders.items():
        require((folder / 'frozen/manifest.json').is_file() and (folder / 'models.json').is_file(), f'Copy of the {name} run is incomplete: {folder}')
    p = folders['plateau']
    require((p / 'plateau_import.json').is_file() and (p / 'split.json').is_file(), 'Copy of the plateau run lacks its import receipt or split')
    for s in (3407, 3408):
        for a in (f'train_think_{s}/epochs/epoch_1/adapter', f'train_p_grpo_{s}/exports/step_682/adapter', f'train_p_control_{s}/exports/step_682/adapter'):
            require((p / a / 'adapter_model.safetensors').is_file() and not (p / a).is_symlink(), f'Adapter missing or a link in the copy: {a}')
    return folders


def submit(model, train, env, runs, inputs, dry_run=False):
    folders = checked_copies(inputs)
    root_code, upload, runtime = checked_inputs(model, env)
    base_env = dict(os.environ, BIORED_ENV=str(env), BIORED_MODEL=str(model), BIORED_TRAIN=str(train))
    groups = plan()
    if dry_run:
        for g in groups:
            print(f"{g['name']:<12} x{g['attempts']} after {','.join(g['parents']) or '-'}: {', '.join(s[0] + ':' + s[1] for s in g['stages'])}")
        return
    require(shutil.which('sbatch'), 'sbatch not found: submit on a Bender login node')
    runs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='reason_round1_bender_v1_', dir=runs))
    (root / 'logs').mkdir()
    code = root / 'code'
    for name in upload:
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root_code / name, code / name)
    shutil.copy2(root_code / 'UPLOAD_SHA256.json', code / 'UPLOAD_SHA256.json')
    run = root / 'run'
    run.mkdir()
    (run / 'code').symlink_to(code, target_is_directory=True)
    (run / 'runtime').symlink_to(runtime.resolve(), target_is_directory=True)
    print('Hashing the model for the run lock (a few minutes) ...', flush=True)
    student = dict(path=str(model), files=artifacts(model))
    save(run / 'request.json', dict(mode='round1', cluster='bender', runtime_receipt_sha256=sha(runtime / 'completed.json'), runtime_origin=str(env),
         student=student, source_files=upload, train_pubtator=str(train), train_sha256=sha(train), test_inference=True, evaluation_only=True,
         recover_from=str(folders['plateau']), part1_run=str(folders['part1']), grpo_rerun=str(folders['rerun']),
         baf_plateau_run=f"{BAF_RUNS}/{RUNS['plateau']}", copied_inputs=str(inputs)))
    jobs, last, count = root / 'jobs.tsv', {}, 0
    for group in groups:
        previous = None
        for attempt in range(1, group['attempts'] + 1):
            after = [previous] if previous else [last[p] for p in group['parents']]
            name = f"{PREFIX}_{group['name']}_a{attempt}"
            args = ['sbatch', '--parsable', f'--job-name={name}', f'--partition={PARTITION}', f'--time={WALL}', '--nodes=1', '--ntasks=1',
                    f"--cpus-per-task={group['res']['cpus']}", f"--mem={group['res']['mem']}", f'--exclude={EXCLUDE}',
                    f'--output={root}/logs/{name}_%j.out', f'--error={root}/logs/{name}_%j.err', '--kill-on-invalid-dep=yes']
            if group['res']['gpu']:
                args.append('--gres=gpu:1')
            if after:
                args.append('--dependency=afterany:' + ':'.join(after))
            args += [f'{code}/fresh_reasoning/bender/lf_steps.sh'] + [','.join(map(str, s)) for s in group['stages']]
            job_env = dict(base_env, BIORED_RUN=str(run), BIORED_LF_ROOT=str(root), BIORED_GROUP=f"{PREFIX}_{group['name']}",
                           BIORED_ATTEMPT=str(attempt), BIORED_ATTEMPTS=str(group['attempts']), BIORED_WALL_SECONDS=str(WALL_SECONDS))
            result = subprocess.run(args, env=job_env, text=True, capture_output=True)
            require(result.returncode == 0, f"sbatch failed for {group['name']}: {result.stderr.strip()}")
            job = result.stdout.strip().split(';')[0]
            require(re.fullmatch(r'\d+', job), 'Unexpected sbatch output: ' + result.stdout)
            with jobs.open('a') as f:
                f.write(f"{job}\t{PREFIX}_{group['name']}\t{attempt}\t{run}\t{' '.join(s[0] + ':' + s[1] for s in group['stages'])}\n")
            if attempt == 1:
                print(f"{job:>10}  {group['name']:<12} x{group['attempts']} after {','.join(after) or '-'}")
            previous = job
            count += 1
        last[group['name']] = previous
    save(root / 'submission.json', dict(experiment='round-1 Test and BC8 evaluation', cluster='bender', jobs=count, root=str(root), run=str(run),
         partition=PARTITION, wall_time=WALL, env=str(env), model=str(model), train=str(train), inputs=str(inputs), jobs_sha256=sha(jobs)))
    pointer = Path.home() / POINTER
    pointer.write_text(''.join(f'export {k}={shlex.quote(v)}\n' for k, v in dict(R1_ROOT=str(root), R1_RUN=str(run), R1_JOBS=str(jobs)).items()))
    print(f'Submitted {count} SLURM jobs.\nExperiment: {root}\nStatus pointer: {pointer}', flush=True)


def main():
    home = Path.home()
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True, help='Folder with the three BAF run folders as copied for the round-1 import')
    p.add_argument('--model', type=Path, default=Path(os.environ.get('BIORED_MODEL', home / 'models/Qwen3-4B')))
    p.add_argument('--train', type=Path, default=Path(os.environ.get('BIORED_TRAIN', home / 'biored_official/BioRED/Train.PubTator')))
    p.add_argument('--env', type=Path, default=Path(os.environ.get('BIORED_ENV', home / 'biored_bender_env')))
    p.add_argument('--runs', type=Path, default=Path(os.environ.get('BIORED_RUNS', home / 'rl_biored/fresh_reasoning/runs')))
    p.add_argument('--dry-run', action='store_true', help='Check the inputs and print the job plan without submitting anything')
    a = p.parse_args()
    submit(a.model.resolve(), a.train.resolve(), a.env.resolve(), a.runs.resolve(), a.inputs.resolve(), a.dry_run)


if __name__ == '__main__':
    main()
