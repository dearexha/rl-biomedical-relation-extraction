import math
import random
import shutil
from .data import checked
from ..contracts import *
from ..diagnostic_continuation.core import versions

def policy(run=None):
    spec=load(ROOT/'full_pipeline/rl_policy.json')
    if run is not None:
        n=len(load(run/'targets/train.json'));updates=math.ceil(n/4)
        every=spec['checkpoint_interval']
        spec.update(protocol='full-data-direct-grpo-control-v1',prompts=n,updates=updates,checkpoints=checkpoint_steps(updates,every),primary_endpoint=updates)
    return spec

def checkpoint_steps(updates,every):
    """Trainer saves at multiples of save_steps and always at the final step."""
    require(updates>0 and every>0,'Invalid checkpoint schedule')
    return list(range(every,updates,every))+[updates]

def prompt_schedule(pair_ids,seed,batch=4):
    require(len(pair_ids)==len(set(pair_ids)) and bool(pair_ids),'Empty or duplicate source pairs')
    order=sorted(pair_ids);random.Random(seed).shuffle(order)
    require(len(order)>=batch,'Fewer pairs than one update')
    return order+order[:(-len(order))%batch]

def class_weights(labels):
    """Reward magnitude per class so that both classes carry equal total weight: 0.5 / class share."""
    labels=list(labels);share=sum(l=='Relation' for l in labels)/len(labels)
    require(0<share<1,'Class-balanced reward needs both classes')
    return {'Relation':.5/share,'No_Relation':.5/(1-share)}

def behaviour_ok(window,behaviour):
    low,high=behaviour['predicted_relation_share']
    return window['invalid_fraction']<=behaviour['max_invalid_fraction'] and low<=window['predicted_relation_share']<=high

def split_policy():
    return load(ROOT/'full_pipeline/split_policy.json')

def is_split(run):
    return (run/'split.json').exists()

def reason_policy(run=None):
    """The reasoning loop policy, or the all-data reasoning SFT policy for a run marked as such."""
    if run is not None and (run/'reason.json').exists():
        experiment=load(run/'reason.json').get('experiment')
        if experiment in ('sft','sft2','loop2','convert','plateau','formats','dgrpo','round1'):
            return load(ROOT/f'full_pipeline/reason_{experiment}_policy.json')
        if experiment=='loop3':
            # One run per seed: the run's own seed is the only registered one.
            rp=load(ROOT/'full_pipeline/reason_loop3_policy.json');seed=load(run/'reason.json')['seed']
            require(seed in rp['seeds'],'Unregistered loop-3 seed')
            return dict(rp,seed=seed,seeds=[seed])
        if experiment=='loopn':
            # Further loop rounds (3, 4, ...): one run per seed and round.
            rp=load(ROOT/'full_pipeline/reason_loopn_policy.json');seed=load(run/'reason.json')['seed']
            require(seed in rp['seeds'],'Unregistered loop seed')
            return dict(rp,seed=seed,seeds=[seed])
        if experiment in LF_EXPERIMENTS:
            # Label-first loop on Bender: one run per seed and round, as loop 3.
            rp=load(ROOT/f'full_pipeline/reason_{experiment}_policy.json');seed=load(run/'reason.json')['seed']
            require(seed in rp['seeds'],'Unregistered label-first loop seed')
            return dict(rp,seed=seed,seeds=[seed])
    return load(ROOT/'full_pipeline/reason_policy.json')

LF_EXPERIMENTS=('lf1','lf2')  # Label-first loop on Bender: round 1 and round 2.

def is_lf(run):
    return (run/'reason.json').exists() and load(run/'reason.json').get('experiment') in LF_EXPERIMENTS

def link_view(original,view):
    """A base view of links to the original model files instead of a second copy (Bender disk quota). Same bytes, same hashes."""
    for p in sorted(original.rglob('*')):
        if p.is_file() and p.name!='generation_config.json':
            target=view/p.relative_to(original);target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(p.resolve())

def reason_seeds(run=None):
    rp=reason_policy(run);return list(rp.get('seeds',[rp['seed']]))

def is_reason(run):
    return (run/'reason.json').exists()

def trace_rows(run,name,part=None):
    """Frozen Train rows joined with their verified reasoning traces (optionally one split part)."""
    folder=run/'traces'/name;m=load(folder/'manifest.json')
    require(m['sources']==sources() and m['frozen_sha256']==sha(run/'frozen/manifest.json') and m['traces_sha256']==sha(folder/'traces.json'),'Trace set changed')
    traces={t['pair_id']:t for t in load(folder/'traces.json')}
    if part:
        rows=part_rows(run,part);require(all(r['pair_id'] in traces for r in rows),'Trace missing for a training pair')
    else:
        # Without a part, return exactly the pairs this trace set covers; a schedule asking for others fails on lookup.
        rows=[r for r in load(run/'frozen/train.json') if r['pair_id'] in traces]
        require(len(rows)==len(traces),'Trace set names a pair outside frozen Train')
    return [dict(r,reasoning=traces[r['pair_id']]['reasoning'],trace_source=traces[r['pair_id']]['source']) for r in rows]

def part_rows(run,part):
    """Frozen Train rows of one document-split part, in frozen order."""
    split=load(run/'split.json');docs=set(split['documents'][part])
    return [r for r in load(run/'frozen/train.json') if r['doc_id'] in docs]

def phase(run,seed,kind):
    """Schedule, batch, objective and checkpoints of one continuation kind."""
    spec=load(ROOT/'full_pipeline/rl_policy.json');require(seed in spec['seeds'],'Unregistered seed')
    if not is_split(run):
        require(kind in spec['kinds'],'Unregistered continuation')
        n=len(load(run/'targets/train.json'));updates=math.ceil(n/4)
        return dict(kind=kind,grpo=kind=='grpo',prompts=4,schedule=run/'schedules'/f'{seed}.json',updates=updates,
            interval=spec['checkpoint_interval'],checkpoints=checkpoint_steps(updates,spec['checkpoint_interval']),
            beta=spec['grpo']['beta'],max_mean_kl=spec['grpo']['max_mean_kl'],behaviour=None,
            learning_rate=spec['learning_rate'],parent='sft',protocol='full-data-direct-grpo-control-v1')
    if is_reason(run):
        rp=reason_policy(run);require(kind in rp['phases'] and seed in reason_seeds(run),'Unregistered reasoning continuation')
        ph=rp['phases'][kind]
        require(seed in ph.get('seeds',reason_seeds(run)),'Unregistered seed for this continuation')
        if ph.get('multi_pass'):
            # Plateau run: several passes over one document half in one trajectory. Every grid point is a scored
            # checkpoint; only the end of a pass keeps the full resumable state. A resumed arm starts at its resume point.
            from .plateau import pass_grid
            schedule=run/'schedules'/f'{ph["part"]}_{seed}_passes.json'
            n=len(load(schedule));require(n%ph['prompts_per_update']==0,'Schedule is not padded to whole updates')
            updates=n//ph['prompts_per_update'];grid=pass_grid(rp);per=rp['passes']['updates_per_pass']
            require(grid[-1]==updates,'Pass schedule and checkpoint grid differ')
            resume=ph.get('resume',{}).get(str(seed))
            checkpoints=[s for s in grid if not resume or s>=resume['step']]
            return dict(kind=kind,grpo=ph['grpo'],prompts=ph['prompts_per_update'],schedule=schedule,updates=updates,
                interval=None,checkpoints=checkpoints,full_checkpoints=[s for s in checkpoints if s%per==0],beta=ph['beta'],
                max_mean_kl=rp['kl_hard_stop'],behaviour=ph.get('behaviour',rp['behaviour_stop']) if ph['grpo'] else None,
                learning_rate=ph.get('learning_rate',rp['continuation_learning_rate']),parent=ph['parent'],protocol=rp['protocol'],
                arm=ph['arm'],traces=ph['traces'].format(seed=seed) if ph['traces'] else None,loss_weights=rp['loss_weights'],
                reward=ph.get('reward','unit'),scale_rewards=ph.get('scale_rewards','group'),smoke_required=False,
                micro_batch=ph.get('micro_batch',1),resume=resume,updates_per_pass=per)
        schedule=run/'schedules'/(f'{ph["part"]}_{seed}.json' if ph['part'] else f'{seed}.json')
        n=len(load(schedule));require(n%ph['prompts_per_update']==0,'Schedule is not padded to whole updates')
        updates=n//ph['prompts_per_update']
        interval=rp['checkpoint_interval'] if ph['part'] is None else math.ceil(updates/4)
        checkpoints=checkpoint_steps(updates,interval)
        if ph.get('checkpoint_steps'):
            # Registered irregular checkpoints (dense early): saved by the training callback, not by a fixed interval.
            checkpoints=list(ph['checkpoint_steps']);interval=None
            require(checkpoints==sorted(set(checkpoints)) and checkpoints[0]>0 and checkpoints[-1]==updates,'Invalid registered checkpoint steps')
        return dict(kind=kind,grpo=ph['grpo'],prompts=ph['prompts_per_update'],schedule=schedule,updates=updates,
            interval=interval,checkpoints=checkpoints,beta=ph['beta'],max_mean_kl=rp['kl_hard_stop'],
            behaviour=ph.get('behaviour',rp['behaviour_stop']) if ph['grpo'] else None,learning_rate=ph.get('learning_rate',rp['continuation_learning_rate']),
            parent=ph['parent'],protocol=rp['protocol'],arm=ph['arm'],traces=ph['traces'],loss_weights=rp['loss_weights'],
            reward=ph.get('reward','unit'),scale_rewards=ph.get('scale_rewards','group'),smoke_required=ph.get('smoke_required',True),
            micro_batch=ph.get('micro_batch',1),resume_every=ph.get('resume_every'))
    sp=split_policy();require(kind in sp['phases'],'Unregistered split continuation')
    ph=sp['phases'][kind];schedule=run/'schedules'/f'{ph["part"]}_{seed}.json'
    n=len(load(schedule));require(n%ph['prompts_per_update']==0,'Schedule is not padded to whole updates')
    updates=n//ph['prompts_per_update']
    interval=spec['checkpoint_interval'] if ph['part']=='A' else math.ceil(updates/4)
    return dict(kind=kind,grpo=ph['grpo'],prompts=ph['prompts_per_update'],schedule=schedule,updates=updates,
        interval=interval,checkpoints=checkpoint_steps(updates,interval),beta=ph['beta'],max_mean_kl=sp['kl_hard_stop'],
        behaviour=sp['behaviour_stop'] if ph['grpo'] else None,learning_rate=sp['continuation_learning_rate'],
        parent=ph['parent'],protocol=sp['protocol'])

def phase_parent(run,seed,kind):
    """Verified starting adapter of a continuation."""
    ph=phase(run,seed,kind)
    if ph['parent']=='sft':return parent_adapter(run,seed,ph.get('arm','direct'))
    if ph['parent']=='teacher':
        # Loop part 2 continue arm: the imported GRPO 1 best-Dev checkpoint.
        from .loop2 import teacher_adapter
        return teacher_adapter(run)
    if ph['parent']=='sft2':
        # Plateau run, optional arm: SFT 2 of loop part 2, the parent and KL reference of GRPO 2.
        from .plateau import imported_adapter
        return imported_adapter(run,'sft2')
    if ph['parent']=='imported':
        # Conversion run: the frozen adapter of direct model A, copied and verified at import.
        from .convert import imported_adapter
        return imported_adapter(run,'direct_A')
    folder=run/f'train_anneal_{seed}';proof=load(folder/'completed.json')
    require(proof['passed'] and proof['adapter']==artifacts(folder/'adapter') and proof['signature']['kind']=='anneal'
            and proof['signature']['seed']==seed,'Annealed SFT parent missing or changed')
    return folder/'adapter'

def prepare(run):
    if is_split(run):return prepare_split(run)
    return prepare_legacy(run)

def prepare_split(run):
    checked(run);selection=load(run/'selection.json');require(selection['passed'],'Split SFT rule missing')
    require(not (run/'import.json').exists(),'Preserve existing continuation import')
    sp=split_policy();exposure={}
    for part in sp['split']['parts']:
        ids=[r['pair_id'] for r in part_rows(run,part)]
        batches={ph['prompts_per_update'] for ph in sp['phases'].values() if ph['part']==part}
        require(len(batches)==1,'One update size per split part')
        batch=batches.pop()
        for seed in (3407,3408):save(run/'schedules'/f'{part}_{seed}.json',prompt_schedule(ids,seed,batch))
        exposure[part]=dict(unique_pairs=len(ids),prompts_per_update=batch,updates=math.ceil(len(ids)/batch),repeated_padding_pairs_per_seed=(-len(ids))%batch)
    save(run/'continuation_exposure.json',dict(parts=exposure,reason='Complete final batch without dropping any pair; identical schedule for every kind of the same part'))
    original=Path(load(run/'models.json')['student']['path'])
    if is_lf(run):link_view(original,run/'base_view')
    else:shutil.copytree(original,run/'base_view')
    c=load(original/'config.json')
    save(run/'base_view/generation_config.json',{k:c[k] for k in ('bos_token_id','eos_token_id','pad_token_id') if c.get(k) is not None})
    save(run/'base_view_receipt.json',dict(files=artifacts(run/'base_view')))
    save(run/'import.json',dict(sources=sources(),data=sha(run/'frozen/manifest.json'),targets=sha(run/'targets/manifest.json'),selection=sha(run/'selection.json'),split=sha(run/'split.json'),epoch=selection['epoch'],base_view=sha(run/'base_view_receipt.json'),
         schedules={f'{part}_{s}':sha(run/'schedules'/f'{part}_{s}.json') for part in sp['split']['parts'] for s in (3407,3408)}))

def prepare_legacy(run):
    checked(run);selection=load(run/'selection.json');require(selection['passed'],'Select SFT first')
    require(not (run/'import.json').exists(),'Preserve existing continuation import')
    rows=load(run/'targets/train.json');epoch=selection['epoch']
    for seed in (3407,3408):
        save(run/'schedules'/f'{seed}.json',prompt_schedule([r['pair_id'] for r in rows],seed))
    save(run/'continuation_exposure.json',dict(unique_pairs=len(rows),updates=math.ceil(len(rows)/4),repeated_padding_pairs_per_seed=(-len(rows))%4,reason='Complete final batch without dropping any selected pair; identical padding for both arms'))
    original=Path(load(run/'models.json')['student']['path'])
    shutil.copytree(original,run/'base_view')
    c=load(original/'config.json')
    save(run/'base_view/generation_config.json',{k:c[k] for k in ('bos_token_id','eos_token_id','pad_token_id') if c.get(k) is not None})
    save(run/'base_view_receipt.json',dict(files=artifacts(run/'base_view')))
    save(run/'import.json',dict(sources=sources(),data=sha(run/'frozen/manifest.json'),targets=sha(run/'targets/manifest.json'),selection=sha(run/'selection.json'),epoch=epoch,base_view=sha(run/'base_view_receipt.json'),schedules={str(s):sha(run/'schedules'/f'{s}.json') for s in (3407,3408)}))

def base(run):
    checked(run);r=load(run/'import.json')
    require(r['sources']==sources() and r['selection']==sha(run/'selection.json') and r['base_view']==sha(run/'base_view_receipt.json'),'Continuation import changed')
    require(artifacts(run/'base_view')==load(run/'base_view_receipt.json')['files'],'Base view changed')
    for s,h in r['schedules'].items():require(sha(run/'schedules'/f'{s}.json')==h,'Schedule changed')
    return run/'base_view'

def parent_adapter(run,seed,arm='direct'):
    from .train import verify_epoch,epoch_folder
    selection=load(run/'selection.json')
    # All-data reasoning SFT selects one epoch per output format.
    epoch=selection['epochs'][arm] if 'epochs' in selection else selection['epoch'];ep=epoch_folder(run,arm,seed,epoch)
    verify_epoch(run/f'train_{arm}_{seed}',epoch,load(ep/'completed.json')['signature'])
    return ep/'adapter'

def signature(run,seed,kind):
    checked(run)
    return dict(protocol=phase(run,seed,kind)['protocol'],sources=sources(),import_sha256=sha(run/'import.json'),runtime_sha256=sha(run/'runtime/completed.json'),seed=seed,kind=kind,parent=artifacts(phase_parent(run,seed,kind)),versions=versions())
