"""Continue the two completed teacher-free direct SFT parents; preserve originals."""
import argparse
import shutil
from pathlib import Path
from ..contracts import load,save,sha,sources,verified,artifacts,require
from ..evaluation import completed

HERE=Path(__file__).parent
LOCK=HERE/'parent_lock.json'
SEEDS=(3407,3408)
KINDS=('continued','grpo')


def payload(folder):
    m=load(folder/'manifest.json')
    for name,h in m['files'].items():require(sha(folder/name)==h,'Imported payload changed: '+name)
    return m


def parent_checks(parent,seed,frozen,targets):
    r=load(parent/f'train_{seed}/completed.json');sig=r['signature']
    require(r['passed'] and not r['smoke'] and not r['pilot'] and sig['kind']=='sft'
        and sig['arm']=='direct' and sig['seed']==seed and sig['initialization']=='student'
        and sig['start_adapter'] is None,'Not the completed teacher-free SFT parent')
    require(sig['data']==sha(frozen/'manifest.json') and sig['targets']==sha(targets/'manifest.json')
        and sig['models']==sha(parent/'models.json'),'Parent input bindings differ')
    require(r['adapter']==artifacts(parent/f'train_{seed}/adapter'),'Retained adapter bytes changed')
    return r


def prepare(run):
    require(load(run/'validation.json')==dict(passed=True,sources=sources()),'Validate this exact source first')
    lock=load(LOCK);parent=Path(lock['parent_run'])
    require(not (run/'parent_import.json').exists() and not (run/'frozen').exists(),'Preserve existing import')
    for name,h in lock['files'].items():require(sha(parent/name)==h,'Retained evidence changed: '+name)
    fm=payload(parent/'frozen');tm=payload(parent/'gold_targets')
    require(tm['teacher_data_used'] is False and set(load(parent/'models.json'))=={'student'},'Teacher-free provenance differs')
    cfg=load(parent/'frozen/config.json')
    require(cfg['continuation_steps']==200 and cfg['gradient_accumulation']==4,'Unexpected inherited continuation budget')
    parents={}
    for seed in SEEDS:
        r=parent_checks(parent,seed,parent/'frozen',parent/'gold_targets')
        rows,summary,sig=completed(parent/f'sft_dev_{seed}','dev')
        require(summary['official_reconciled'] and sig['adapter']==r['adapter']
            and sig['data']==sha(parent/'frozen/manifest.json') and sig['models']==sha(parent/'models.json'), 'Parent Dev provenance mismatch')
        require(abs(summary['biored_f1']-lock['expected_dev_f1'][str(seed)])<1e-12,'Parent Dev score changed')
        require({x['pair_id'] for x in rows}=={x['pair_id'] for x in load(parent/'frozen/dev.json')},'Parent Dev incomplete')
        parents[str(seed)]=dict(path=str(parent/f'train_{seed}/adapter'),receipt_sha256=sha(parent/f'train_{seed}/completed.json'),adapter=r['adapter'])
    # Copy payload bytes unchanged. Only new manifest source bindings change.
    for folder,old in [('frozen',fm),('gold_targets',tm)]:
        dest=run/folder;dest.mkdir()
        for name in old['files']:
            (dest/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(parent/folder/name,dest/name)
        new=dict(old,sources=sources(),imported_manifest_sha256=sha(parent/folder/'manifest.json'))
        if folder=='gold_targets':new['frozen_sha256']=sha(run/'frozen/manifest.json')
        save(dest/'manifest.json',new)
    shutil.copyfile(parent/'models.json',run/'models.json')
    save(run/'parent_import.json',dict(protocol=lock['protocol'],parent_lock_sha256=sha(LOCK),sources=sources(),
        parent_run=str(parent),parents=parents,data=sha(run/'frozen/manifest.json'),
        targets=sha(run/'gold_targets/manifest.json'),models=sha(run/'models.json'),
        teacher_data_used=False,reasoning_supervision_used=False))
    print('Imported both completed SFT parents; no parent retraining and no teacher',flush=True)


def checked(run):
    receipt=load(run/'parent_import.json');lock=load(LOCK)
    require(receipt['parent_lock_sha256']==sha(LOCK) and receipt['sources']==sources()
        and receipt['parent_run']==lock['parent_run'],'Import provenance changed')
    require(receipt['data']==sha(run/'frozen/manifest.json') and receipt['targets']==sha(run/'gold_targets/manifest.json')
        and receipt['models']==sha(run/'models.json'),'Imported manifests changed')
    for folder in ('frozen','gold_targets'):
        new=verified(run/folder);old=load(Path(lock['parent_run'])/folder/'manifest.json')
        require(sha(Path(lock['parent_run'])/folder/'manifest.json')==lock['files'][folder+'/manifest.json'],'Original manifest changed')
        require(new['files']==old['files'],'Imported payload membership or hashes changed')
    require(sha(run/'models.json')==lock['files']['models.json'],'Student model lock changed')
    return receipt


def validate_parent_import(path,frozen,targets,model_lock,adapter,seed):
    run=path.parent;r=checked(run);parent=Path(r['parent_run']);binding=r['parents'][str(seed)]
    require(path.resolve()==(run/'parent_import.json').resolve() and frozen.resolve()==(run/'frozen').resolve()
        and targets.resolve()==(run/'gold_targets').resolve() and model_lock.resolve()==(run/'models.json').resolve(), 'Import used with unrelated inputs')
    require(adapter.resolve()==Path(binding['path']).resolve()==(parent/f'train_{seed}/adapter').resolve(),'Wrong imported parent')
    require(sha(adapter.parent/'completed.json')==load(LOCK)['files'][f'train_{seed}/completed.json']==binding['receipt_sha256'],'Parent receipt changed')
    prior=parent_checks(parent,seed,parent/'frozen',parent/'gold_targets')
    require(prior['adapter']==binding['adapter'],'Imported adapter binding changed')
    return prior


def stage(run,name,seed,kind):
    if name=='prepare':return prepare(run)
    binding=checked(run);require(seed in SEEDS and kind in KINDS,'Unregistered continuation')
    from .. import gpu
    if name in ('smoke','train'):
        adapter=Path(binding['parents'][str(seed)]['path'])
        require(gpu.runtime()==load(adapter.parent/'completed.json')['signature']['runtime'],'Continuation runtime differs from parent')
        return gpu.train(run/'frozen',run/'gold_targets',run/'models.json',run/f'{name}_{kind}_{seed}',
            'direct',seed,start_adapter=adapter,grpo=kind=='grpo',smoke=name=='smoke',
            smoke_receipt=run/f'smoke_{kind}_{seed}/completed.json',parent_import=run/'parent_import.json')
    if name=='dev':
        return gpu.generate(run/'frozen',run/'models.json',run/f'dev_{kind}_{seed}','direct','dev',adapter=run/f'train_{kind}_{seed}/adapter')
    if name=='report':return report(run)
    raise ValueError(name)


def report(run):
    binding=checked(run);parent=Path(binding['parent_run']);scores={k:{} for k in ('sft',*KINDS)};deltas={};summaries={k:{} for k in scores}
    expected={r['pair_id'] for r in load(run/'frozen/dev.json')}
    for seed in SEEDS:
        for kind in scores:
            folder=parent/f'sft_dev_{seed}' if kind=='sft' else run/f'dev_{kind}_{seed}'
            if kind=='sft':
                for name in ('completed.json','signature.json','summary.json','rows.jsonl'):
                    require(sha(folder/name)==load(LOCK)['files'][f'sft_dev_{seed}/{name}'],'Retained Dev changed')
            rows,summary,sig=completed(folder,'dev')
            require(summary['official_reconciled'] and {x['pair_id'] for x in rows}==expected,'Incomplete official Dev')
            if kind!='sft':
                training=load(run/f'train_{kind}_{seed}/completed.json')
                require(training['passed'] and not training['smoke'] and training['steps']==200
                    and training['signature']['kind']==kind and training['signature']['seed']==seed
                    and training['signature']['parent_import_sha256']==sha(run/'parent_import.json')
                    and sig['data']==binding['data'] and sig['models']==binding['models']
                    and sig['adapter']==training['adapter']==artifacts(run/f'train_{kind}_{seed}/adapter'),'Continuation provenance mismatch')
            scores[kind][str(seed)]=summary['biored_f1'];summaries[kind][str(seed)]=summary
        deltas[str(seed)]={k:scores[k][str(seed)]-scores['sft'][str(seed)] for k in KINDS}
    means={k:sum(v.values())/2 for k,v in scores.items()}
    save(run/'comparison.json',dict(scores=scores,summaries=summaries,means=means,delta_vs_parent=deltas,
        grpo_minus_additional_sft=means['grpo']-means['continued'],teacher_data_used=False,
        reasoning_supervision_used=False,test_inference=False,parent_import_sha256=sha(run/'parent_import.json'),
        note='Same original Train pairs, same SFT parent per seed, 200 updates per continuation; generated token exposure is not matched. Baseline Dev reused, not rerun.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke','train','dev','report'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--seed',type=int,default=3407);p.add_argument('--kind',choices=KINDS,default='grpo')
    a=p.parse_args();stage(a.run,a.stage,a.seed,a.kind)
