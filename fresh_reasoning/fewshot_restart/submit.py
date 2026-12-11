"""Submit a isolated diagnostic continuation; preserve all completed runs."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
from ..contracts import ROOT, load, require, save, sha, sources
from .data import HERE, policy

BASE = Path('/cephfs/user/s07drexh/rl_biored/fresh_reasoning/runs')


def nodes():
    result=[]
    def add(name,stage,parents=(),gpu=False,arm='reasoning',seed=3407,epoch=1):
        result.append(dict(name=name,stage=stage,parents=parents,gpu=gpu,arm=arm,seed=seed,epoch=epoch))
    add('RUNTIME','runtime');add('VALIDATE','validate',('RUNTIME',));add('PREPARE','prepare',('VALIDATE',))
    add('GPU_CHECK','gpu_probe',('PREPARE',),True)
    add('PRODUCE','produce',('GPU_CHECK',),True);add('BUILD','build',('PRODUCE',))
    for arm in ('direct','reasoning'):
        for seed in (3407,3408):add(f'SMOKE_{arm}_{seed}','smoke',('BUILD',),True,arm,seed)
    smoke=tuple(n['name'] for n in result if n['stage']=='smoke')
    for arm in ('direct','reasoning'):
        for seed in (3407,3408):
            name=f'TRAIN_{arm}_{seed}';add(name,'train',smoke,True,arm,seed)
            for epoch in range(1,6):add(f'DEV_{arm}_{seed}_{epoch}','dev',(name,),True,arm,seed,epoch)
    add('SELECT','select',tuple(n['name'] for n in result if n['stage']=='dev'))
    add('RL_PREPARE','rl_prepare',('SELECT',))
    for kind in ('continued','grpo'):
        for seed in (3407,3408):add(f'RL_SMOKE_{kind}_{seed}','rl_smoke',('RL_PREPARE',),True,kind,seed)
    smoke=tuple(n['name'] for n in result if n['stage']=='rl_smoke')
    for kind in ('continued','grpo'):
        for seed in (3407,3408):
            name=f'RL_TRAIN_{kind}_{seed}';add(name,'rl_train',smoke,True,kind,seed)
            add(f'RL_DEV_{kind}_{seed}','rl_dev',(name,),True,kind,seed)
    add('REPORT','report',tuple(n['name'] for n in result if n['stage']=='rl_dev'))
    return result


def packaged_files(root):
    for folder in ('fresh_reasoning', 'marked_refresh_4b'):
        for p in sorted((root / folder).rglob('*')):
            if p.is_file() and not {'__pycache__', 'runs'} & set(p.parts) and p.suffix in ('.py', '.json', '.jsonl', '.sh', '.md', '.jdl', '.html'):
                yield p
    for name in ('bioredirect_dev.pubtator', 'bioredirect_test.pubtator', 'bioredirect_bc8_test.pubtator', 'biored_re_source_code.tar',
                 'release/provenance/v41_smoke_diagnostic.tar.gz',
                 'reports/artifacts/teacher_selection_10868/inspected_cases.json',
                 'reports/experiment_reset_plan_2026-11-06.md', 'data/relations_data_binary.json'):
        yield root / name


def jdl(dest, run):
    return f'''universe = vanilla
initialdir = {dest}
executable = {dest}/worker.sh
arguments = $(stage) $(arm) $(seed) $(epoch)
environment = "RESTART_RUN={run} RESTART_SUBMISSION={dest}"
request_cpus = 4
request_memory = $(memory)
request_disk = 100 GB
request_gpus = $(gpus)
requirements = $(hardware)
+ContainerOS = "Rocky9"
+CephFS_IO = "high"
+MaxRuntimeHours = 48
should_transfer_files = YES
transfer_output_files = ""
transfer_input_files = {dest}/code.tar.gz
stream_output = True
stream_error = True
output = {dest}/$(stage)_$(arm)_$(seed)_$(epoch)_$(ClusterId).out
error = {dest}/$(stage)_$(arm)_$(seed)_$(epoch)_$(ClusterId).err
log = {dest}/$(stage)_$(arm)_$(seed)_$(epoch)_$(ClusterId).log
queue 1
'''


def main():
    local_host = os.uname().nodename.split('.')[0]
    scheduler = os.environ.get('RESTART_SCHEDULER', local_host + '.physik.uni-bonn.de')
    require(bool(re.fullmatch(r'[A-Za-z0-9.-]+', scheduler)), 'Invalid scheduler hostname')
    remote = scheduler.split('.')[0] != local_host
    command = ['condor_submit_dag']
    if remote:
        help_result = subprocess.run(['condor_submit_dag', '-help'], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        require('-remote' in help_result.stdout, 'This Condor client does not support remote DAG submission; submit on the chosen scheduler host')
        command += ['-remote', scheduler]
    root = ROOT.parent
    # A published ZIP is the submission input; no Git or mutable home working directory on workers.
    upload = load(root / 'UPLOAD_SHA256.json')
    expected = {str(p.relative_to(root)) for p in packaged_files(root)}
    require(set(upload) == expected, 'Package file inventory differs')
    for name, digest in upload.items():
        require(sha(root / name) == digest, 'Uploaded package file changed: ' + name)
    runtime = Path('/cephfs/user/s07drexh/marked_refresh_runtime_v2.tar.gz')
    require(runtime.is_file(), 'Pinned BAF runtime archive is missing')
    BASE.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='fewshot_restart_v1_', dir=BASE))
    dest = Path(tempfile.mkdtemp(prefix='submission_', dir=run))
    recovery = os.environ.get('RESTART_RECOVER_FROM')
    if recovery:
        origin=Path(recovery).resolve()
        proof=load(origin/'runtime/completed.json')
        require(proof['passed'], 'Recovered runtime did not complete')
        # This recovery is for engine-initialization failure, not partial production.
        journal=origin/'teacher/rows.jsonl'
        require(not journal.exists() or journal.stat().st_size==0, 'Nonempty teacher journal requires explicit trace import')
        save(run/'recovery_request.json',dict(origin=str(origin),frozen=sha(origin/'frozen/manifest.json'),models=sha(origin/'models.json'),runtime=sha(origin/'runtime/completed.json')))
        (run/'runtime').symlink_to(origin/'runtime',target_is_directory=True)

    with tarfile.open(dest / 'code.tar.gz', 'w:gz') as archive:
        for path in packaged_files(root):
            archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
        archive.add(root / 'UPLOAD_SHA256.json', arcname='UPLOAD_SHA256.json', recursive=False)
    worker = dest / 'worker.sh'
    worker.write_bytes((HERE / 'worker.sh').read_bytes())
    worker.chmod(0o755)
    snapshot = dict(code_sha256=sha(dest / 'code.tar.gz'), worker_sha256=sha(worker),
                    runtime_path=str(runtime), runtime_sha256=sha(runtime), sources=sources(),
                    protocol=policy(), historical_run_import=False)
    save(dest / 'snapshot.json', snapshot)
    (dest / 'job.jdl').write_text(jdl(dest, run))
    lines = ['MAXJOBS GPU 1']
    for node in nodes():
        if recovery and node['stage']=='runtime': node=dict(node,stage='runtime_reuse')
        name = node['name']
        hardware = '(CUDADeviceName == \\"NVIDIA H200\\")' if node['gpu'] else 'True'
        lines.extend([f'JOB {name} {dest}/job.jdl',
            f'VARS {name} stage="{node["stage"]}" arm="{node["arm"]}" seed="{node["seed"]}" epoch="{node["epoch"]}" gpus="{int(node["gpu"])}" memory="{128 if node["gpu"] else 32} GB" hardware="{hardware}"'])
        if node['gpu']:
            lines.append(f'CATEGORY {name} GPU')
        if node['parents']:
            lines.append('PARENT ' + ' '.join(node['parents']) + ' CHILD ' + name)
    dag = dest / 'pipeline.dag'
    dag.write_text('\n'.join(lines) + '\n')
    save(dest / 'scheduler_inputs.json', {p.name: sha(p) for p in (dest / 'job.jdl', dag, worker)})
    result = subprocess.run(command + [str(dag)], cwd=dest, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (dest / 'scheduler_receipt.txt').write_text(result.stdout)
    print(result.stdout, flush=True)
    print('Run:', run, '\nSubmission:', dest, flush=True)
    result.check_returncode()
    match = re.search(r'submitted to cluster (\d+)', result.stdout)
    require(match, 'Scheduler returned success without a parseable cluster ID; inspect receipt before any resubmission')
    save(run / 'submission.json', dict(scheduler=scheduler, dag_cluster=int(match[1]), submission=str(dest), run=str(run),
        scheduler_receipt_sha256=sha(dest / 'scheduler_receipt.txt'), snapshot_sha256=sha(dest / 'snapshot.json')))
    # Convenience pointer only: old experiment state files are never modified.
    state = Path.home() / 'fewshot_restart_latest.env'
    if state.exists():
        save(run / 'previous_latest_pointer.json', dict(text=state.read_text()))
    state.write_text(f'export RESTART_SCHEDULER={shlex.quote(scheduler)}\nexport RESTART_RUN={shlex.quote(str(run))}\nexport RESTART_SUBMISSION={shlex.quote(str(dest))}\nexport RESTART_SOURCE={shlex.quote(str(root))}\nexport RESTART_DAG={match[1]}\n')
    print('Saved exact status pointer:', state, flush=True)


if __name__ == '__main__':
    main()
