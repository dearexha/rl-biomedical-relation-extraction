import argparse
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path
from ..contracts import ROOT, artifacts, load, require, save, sha, sources
from ..fewshot_restart.submit import BASE, jdl, packaged_files
from .data import HERE


def continuation_nodes(add, result, first_parent):
    add('RL_PREPARE','rl_prepare',[first_parent])
    for kind in ('continued','grpo'):
        for seed in (3407,3408):
            # Part 1 commits update 1 and stops; the smoke resumes it in a new process.
            add(f'RL_SMOKE_PART1_{kind}_{seed}','rl_smoke_part1',['RL_PREPARE'],True,seed,kind=kind)
            add(f'RL_SMOKE_{kind}_{seed}','rl_smoke',[f'RL_SMOKE_PART1_{kind}_{seed}'],True,seed,kind=kind)
    smoke=[n['name'] for n in result if n['stage']=='rl_smoke']
    for kind in ('continued','grpo'):
        for seed in (3407,3408):
            name=f'RL_{kind}_{seed}'
            add(name,'rl_train',smoke,True,seed,kind=kind)
            add(f'RL_DEV_{kind}_{seed}','rl_dev',[name],True,seed,kind=kind)


def nodes(mode='all', parent_epoch=None, seed=None):
    result=[]
    def add(name, stage, parents=(), gpu=False, seed=3407, epoch=1, kind='direct'):
        result.append(dict(name=name, stage=stage, parents=list(parents), gpu=gpu, seed=seed, epoch=epoch, kind=kind))
    if mode == 'loop3':
        # Second round on half A, one run per seed: teacher import (and, for 3408, its samples of half A), union of
        # explanations, SFT 2, Dev, signal probe, GRPO 2 and its matched control with four scored checkpoints each,
        # freeze, then Test and BC8 once per final model.
        from .loop3 import MODELS
        rp=load(HERE/'reason_loop3_policy.json');require(seed in rp['seeds'],'Unregistered loop-3 seed')
        add('VALIDATE','validate',seed=seed)
        add('PREPARE','prepare_loop3',['VALIDATE'],seed=seed)
        add('RL_PREPARE','rl_prepare',['PREPARE'],seed=seed)
        add('IMPORT','loop3_import',['RL_PREPARE'],seed=seed)
        before=['IMPORT']
        if seed!=3407:
            add('DISTILL_A','loop3_distill',['IMPORT'],True,seed);before=['DISTILL_A']
        add('MERGE','loop3_merge',before,seed=seed)
        add('TRAIN_think','train',['MERGE'],True,seed,kind='think')
        add('DEV_think','dev',['TRAIN_think'],True,seed,1,'think')
        add('PROBE','loop3_probe',['TRAIN_think'],True,seed)
        for kind in ('l_grpo','l_control'):
            steps=rp['phases'][kind]['checkpoint_steps']
            add(f'RL_{kind}','rl_train',['PROBE'],True,seed,kind=kind)
            for point in range(1,len(steps)):add(f'RL_DEV_{kind}_S{steps[point-1]}','rl_dev_step',[f'RL_{kind}'],True,seed,point,kind)
            add(f'RL_DEV_{kind}','rl_dev',[f'RL_{kind}'],True,seed,kind=kind)
        add('FREEZE','loop3_freeze',['DEV_think']+[n['name'] for n in result if n['stage'] in ('rl_dev','rl_dev_step')],seed=seed)
        for split in rp['final']['splits']:
            for model in MODELS:add(f'FINAL_{split.upper()}_{model}',f'loop3_final_{split}',['FREEZE'],True,seed,kind=model)
        add('REPORT','loop3_report',[n['name'] for n in result if n['stage'].startswith('loop3_final_')],seed=seed)
        return result
    if mode == 'loopn':
        # A further loop round (3, 4, ...), one run per seed and round: the graph of loop 3 with the teacher's samples always drawn here.
        from .loopn import MODELS
        rp=load(HERE/'reason_loopn_policy.json');require(seed in rp['seeds'],'Unregistered loop seed')
        add('VALIDATE','validate',seed=seed)
        add('PREPARE','prepare_loopn',['VALIDATE'],seed=seed)
        add('RL_PREPARE','rl_prepare',['PREPARE'],seed=seed)
        add('IMPORT','loopn_import',['RL_PREPARE'],seed=seed)
        add('DISTILL_A','loopn_distill',['IMPORT'],True,seed)
        add('MERGE','loopn_merge',['DISTILL_A'],seed=seed)
        add('TRAIN_think','train',['MERGE'],True,seed,kind='think')
        add('DEV_think','dev',['TRAIN_think'],True,seed,1,'think')
        add('PROBE','loopn_probe',['TRAIN_think'],True,seed)
        for kind in ('l_grpo','l_control'):
            steps=rp['phases'][kind]['checkpoint_steps']
            add(f'RL_{kind}','rl_train',['PROBE'],True,seed,kind=kind)
            for point in range(1,len(steps)):add(f'RL_DEV_{kind}_S{steps[point-1]}','rl_dev_step',[f'RL_{kind}'],True,seed,point,kind)
            add(f'RL_DEV_{kind}','rl_dev',[f'RL_{kind}'],True,seed,kind=kind)
        add('FREEZE','loopn_freeze',['DEV_think']+[n['name'] for n in result if n['stage'] in ('rl_dev','rl_dev_step')],seed=seed)
        for split in rp['final']['splits']:
            for model in MODELS:add(f'FINAL_{split.upper()}_{model}',f'loopn_final_{split}',['FREEZE'],True,seed,kind=model)
        add('REPORT','loopn_report',[n['name'] for n in result if n['stage'].startswith('loopn_final_')],seed=seed)
        return result
    add('VALIDATE','validate')
    if mode == 'vote1':
        # Vote E4' of four one-epoch direct models: two imported epoch-1 adapters, two one-epoch runs here, freeze,
        # Test and BC8 once per member, the vote reconciled with the released scorer.
        vp=load(HERE/'vote1_policy.json')
        add('PREPARE','prepare_vote',['VALIDATE'])
        add('TOKEN_AUDIT','token_audit',['PREPARE'])
        add('IMPORT','vote_import',['TOKEN_AUDIT'])
        for s in vp['trained_seeds']:
            add(f'TRAIN_{s}','train',['TOKEN_AUDIT'],True,s)
            add(f'DEV_{s}','dev',[f'TRAIN_{s}'],True,s,1)
        add('FREEZE','vote_freeze',['IMPORT']+[f'DEV_{s}' for s in vp['trained_seeds']])
        for split in vp['final']['splits']:
            for s in vp['seeds']:add(f'FINAL_{split.upper()}_{s}',f'vote_final_{split}',['FREEZE'],True,s)
        add('REPORT','vote_report',[n['name'] for n in result if n['stage'].startswith('vote_final_')])
        return result
    if mode == 'round1':
        # Test and BC8 of the round-1 models of the reasoning-first loop: the six adapters of the plateau run are proven
        # against their Dev journals and fixed by the import before any inference, then each is evaluated once per split.
        # BC8 jobs are listed first: they take longest. Evaluation only, no training.
        from .round1 import MODELS, SEEDS
        rp=load(HERE/'reason_round1_policy.json')
        add('PREPARE','prepare_round1',['VALIDATE'])
        add('IMPORT','round1_import',['PREPARE'])
        for split in reversed(rp['final']['splits']):
            for s in SEEDS:
                for model in MODELS:add(f'FINAL_{split.upper()}_{model}_{s}',f'round1_final_{split}',['IMPORT'],True,s,kind=model)
        add('REPORT','round1_report',[n['name'] for n in result if n['stage'].startswith('round1_final_')])
        return result
    if mode == 'dgrpo':
        # GRPO in the direct format with the settings of the reasoning-first loop: the direct SFT parents on half A are
        # imported; per seed GRPO and its matched control on half B with four scored checkpoints each and a recorded signal
        # probe that gates nothing; freeze, then Test and BC8 once per final model. GRPO is listed first: it takes longest.
        from .dgrpo import KINDS, MODELS
        rp=load(HERE/'reason_dgrpo_policy.json')
        add('PREPARE','prepare_dgrpo',['VALIDATE'])
        add('TOKEN_AUDIT','token_audit',['PREPARE'])
        add('RL_PREPARE','rl_prepare',['TOKEN_AUDIT'])
        add('IMPORT','dgrpo_import',['RL_PREPARE'])
        for kind in KINDS:
            steps=rp['phases'][kind]['checkpoint_steps']
            for s in rp['seeds']:
                add(f'RL_{kind}_{s}','rl_train',['IMPORT'],True,s,kind=kind)
                for point in range(1,len(steps)):add(f'RL_DEV_{kind}_{s}_S{steps[point-1]}','rl_dev_step',[f'RL_{kind}_{s}'],True,s,point,kind)
                add(f'RL_DEV_{kind}_{s}','rl_dev',[f'RL_{kind}_{s}'],True,s,kind=kind)
        for s in rp['seeds']:add(f'PROBE_{s}','dgrpo_probe',['IMPORT'],True,s)
        add('FREEZE','dgrpo_freeze',[n['name'] for n in result if n['stage'] in ('rl_dev','rl_dev_step')])
        for split in rp['final']['splits']:
            for model in MODELS:
                for s in rp['seeds']:add(f'FINAL_{split.upper()}_{model}_{s}',f'dgrpo_final_{split}',['FREEZE'],True,s,kind=model)
        add('REPORT','dgrpo_report',[n['name'] for n in result if n['stage'].startswith('dgrpo_final_') or n['stage']=='dgrpo_probe'])
        return result
    if mode == 'formats':
        # Format comparison for seed 3408 and the zero-shot floor: label-first SFT 1 on the stage-0 traces of half A, its Dev
        # run, the original model on Dev, then paired comparisons with the existing direct and reasoning-first models. Dev only.
        from .formats import ARM
        fp=load(HERE/'reason_formats_policy.json')
        add('PREPARE','prepare_formats',['VALIDATE'])
        add('TOKEN_AUDIT','token_audit',['PREPARE'])
        add('IMPORT','formats_import',['TOKEN_AUDIT'])
        add(f'TRAIN_{ARM}','train',['IMPORT'],True,fp['seed'],kind=ARM)
        add(f'DEV_{ARM}','dev',[f'TRAIN_{ARM}'],True,fp['seed'],1,ARM)
        add('ZERO_SHOT','zero_shot_dev',['TOKEN_AUDIT'],True,fp['zero_shot']['seed'])
        add('REPORT','formats_report',['IMPORT',f'DEV_{ARM}','ZERO_SHOT'])
        return result
    if mode == 'reason_sft':
        # Model A/B recipe with reasoning output: traces for all Train (4 GPU shards), five-epoch SFT per
        # format and seed, Dev selection, one further pass, freeze, then Test and BC8 once each.
        from .reason_sft import SHARDS, SEEDS
        arms=('think','label_first')
        add('PREPARE','prepare_reason_sft',['VALIDATE'])
        add('TOKEN_AUDIT','token_audit',['PREPARE'])
        add('GPU_CHECK','gpu_probe',['TOKEN_AUDIT'],True)
        for k in range(SHARDS):add(f'TRACES_{k}','trace_shard',['GPU_CHECK'],True,epoch=k+1)
        add('TRACES_MERGE','merge_traces',[f'TRACES_{k}' for k in range(SHARDS)])
        for arm in arms:
            for seed in SEEDS:add(f'SMOKE_{arm}_{seed}','smoke',['TRACES_MERGE'],True,seed,kind=arm)
        smokes=[n['name'] for n in result if n['stage']=='smoke']
        for arm in arms:
            for seed in SEEDS:
                add(f'TRAIN_{arm}_{seed}','train',smokes,True,seed,kind=arm)
                for epoch in range(1,6):add(f'DEV_{arm}_{seed}_{epoch}','dev',[f'TRAIN_{arm}_{seed}'],True,seed,epoch,arm)
        add('SELECT','r_select',[n['name'] for n in result if n['stage']=='dev'])
        add('RL_PREPARE','rl_prepare',['SELECT'])
        for arm in arms:
            for seed in SEEDS:
                add(f'RC_SMOKE_PART1_{arm}_{seed}','rl_smoke_part1',['RL_PREPARE'],True,seed,kind=f'rc_{arm}')
                add(f'RC_SMOKE_{arm}_{seed}','rl_smoke',[f'RC_SMOKE_PART1_{arm}_{seed}'],True,seed,kind=f'rc_{arm}')
        rc_smokes=[n['name'] for n in result if n['stage']=='rl_smoke']
        for arm in arms:
            for seed in SEEDS:
                add(f'RC_{arm}_{seed}','rl_train',rc_smokes,True,seed,kind=f'rc_{arm}')
                add(f'RC_DEV_{arm}_{seed}','rl_dev',[f'RC_{arm}_{seed}'],True,seed,kind=f'rc_{arm}')
        add('FREEZE','reason_freeze',[n['name'] for n in result if n['stage']=='rl_dev'])
        for split in ('test','bc8'):
            for arm in arms:
                for model in ('A','B'):
                    for seed in SEEDS:add(f'FINAL_{split.upper()}_{arm}_{model}_{seed}',f'reason_final_{split}',['FREEZE'],True,seed,kind=f'{arm}:{model}:{seed}')
        add('REPORT','reason_sft_report',[n['name'] for n in result if n['stage'].startswith('reason_final_')])
        return result
    if mode == 'reason2':
        # Loop part 2: distillation by the GRPO 1 best-Dev checkpoint, SFT 2 from the original model on the
        # union of traces, the continue arm, GRPO 2 with Dev-scored checkpoints, then Test and BC8 once.
        from .rlcore import reason_policy
        from .grpo_fix import KIND
        rp=load(HERE/'reason_loop2_policy.json');seed=rp['seed'];steps=rp['phases'][KIND]['checkpoint_steps']
        add('PREPARE','prepare_loop2',['VALIDATE'])
        add('IMPORT','loop2_import',['PREPARE'])
        add('RL_PREPARE','rl_prepare',['IMPORT'])
        for part in ('A','B'):add(f'DISTILL_{part}','distill',['IMPORT'],True,seed,kind=part)
        add('MERGE','loop2_merge',['DISTILL_A','DISTILL_B'])
        add('TRAIN_think','train',['MERGE'],True,seed,kind='think')
        add('DEV_think','dev',['TRAIN_think'],True,seed,1,'think')
        add('RL_r_continue','rl_train',['MERGE','RL_PREPARE'],True,seed,kind='r_continue')
        add('RL_DEV_r_continue','rl_dev',['RL_r_continue'],True,seed,kind='r_continue')
        add(f'RL_{KIND}','rl_train',['TRAIN_think','RL_PREPARE'],True,seed,kind=KIND)
        for point in range(1,len(steps)):add(f'RL_DEV_{KIND}_S{steps[point-1]}','rl_dev_step',[f'RL_{KIND}'],True,seed,point,KIND)
        add(f'RL_DEV_{KIND}','rl_dev',[f'RL_{KIND}'],True,seed,kind=KIND)
        add('FREEZE','loop2_freeze',[n['name'] for n in result if n['stage'] in ('dev','rl_dev','rl_dev_step')])
        for split in rp['final']['splits']:add(f'FINAL_{split.upper()}','loop2_final',['FREEZE'],True,seed,kind=split)
        add('REPORT','loop2_report',[f'FINAL_{s.upper()}' for s in rp['final']['splits']])
        return result
    if mode == 'reason_grpo2':
        # GRPO 1 rerun with class-balanced reward: SFT 1 parent and SFT control are imported from the
        # part-1 run; only GRPO, the Dev evaluations of its registered checkpoints and the report run.
        from .rlcore import reason_policy
        from .grpo_fix import KIND
        rp=reason_policy();seed=rp['seed'];steps=rp['phases'][KIND]['checkpoint_steps']
        add('PREPARE','prepare_reason',['VALIDATE'])
        add('IMPORT','grpo2_import',['PREPARE'])
        add('RL_PREPARE','rl_prepare',['IMPORT'])
        add(f'RL_{KIND}','rl_train',['RL_PREPARE'],True,seed,kind=KIND)
        for point in range(1,len(steps)):add(f'RL_DEV_{KIND}_S{steps[point-1]}','rl_dev_step',[f'RL_{KIND}'],True,seed,point,KIND)
        add(f'RL_DEV_{KIND}','rl_dev',[f'RL_{KIND}'],True,seed,kind=KIND)
        add('REPORT','grpo2_report',[n['name'] for n in result if n['stage'] in ('rl_dev','rl_dev_step')])
        return result
    if mode == 'reason1':
        # Reasoning loop part 1: stage 0 traces, SFT 1 (reasoning-first and label-first), signal probes
        # on seen (A) and held-out (B) prompts, then GRPO 1 and its matched SFT control on part B.
        from .rlcore import reason_policy
        from .reason_stages import KINDS
        rp=reason_policy();seed=rp['seed'];arms=list(rp['arms'])
        add('PREPARE','prepare_reason',['VALIDATE'])
        add('TOKEN_AUDIT','token_audit',['PREPARE'])
        add('GPU_CHECK','gpu_probe',['TOKEN_AUDIT'],True)
        add('RL_PREPARE','rl_prepare',['TOKEN_AUDIT'])
        add('TRACES0','traces0',['GPU_CHECK'],True,seed)
        for arm in arms:add(f'SMOKE_{arm}','smoke',['TRACES0'],True,seed,kind=arm)
        for arm in arms:
            add(f'TRAIN_{arm}','train',[f'SMOKE_{a}' for a in arms],True,seed,kind=arm)
            add(f'DEV_{arm}','dev',[f'TRAIN_{arm}'],True,seed,1,arm)
        for part in ('A','B'):add(f'PROBE_{part}','r_probe',['TRAIN_think'],True,seed,kind=part)
        for kind in KINDS:
            add(f'RL_SMOKE_PART1_{kind}','rl_smoke_part1',['PROBE_B','RL_PREPARE'],True,seed,kind=kind)
            add(f'RL_SMOKE_{kind}','rl_smoke',[f'RL_SMOKE_PART1_{kind}'],True,seed,kind=kind)
        for kind in KINDS:
            add(f'RL_{kind}','rl_train',[f'RL_SMOKE_{k}' for k in KINDS],True,seed,kind=kind)
            for point in range(1,rp['dev_checkpoints']+1):
                add(f'RL_DEV_{kind}_Q{point}','rl_dev_step',[f'RL_{kind}'],True,seed,point,kind)
            add(f'RL_DEV_{kind}','rl_dev',[f'RL_{kind}'],True,seed,kind=kind)
        add('REPORT','reason_report',['PROBE_A']+[n['name'] for n in result if n['stage'] in ('dev','rl_dev','rl_dev_step')])
        return result
    if mode == 'convert':
        # Two checks before the next GRPO design: label-first signal probes, and direct model A converted to
        # reasoning-first in one supervised epoch, scored on Dev and probed. No Test, no BC8.
        from .convert import KIND
        rp=load(HERE/'reason_convert_policy.json');seed=rp['seed']
        add('PREPARE','prepare_convert',['VALIDATE'])
        add('IMPORT','convert_import',['PREPARE'])
        add('RL_PREPARE','rl_prepare',['IMPORT'])
        for name,spec in rp['probes'].items():
            if spec['model']!='converted':add(f'PROBE_{name}','convert_probe',['IMPORT'],True,seed,kind=name)
        add(f'RL_{KIND}','rl_train',['RL_PREPARE'],True,seed,kind=KIND)
        add(f'RL_DEV_{KIND}','rl_dev',[f'RL_{KIND}'],True,seed,kind=KIND)
        for name,spec in rp['probes'].items():
            if spec['model']=='converted':add(f'PROBE_{name}','convert_probe',[f'RL_{KIND}'],True,seed,kind=name)
        add('REPORT','convert_report',[n['name'] for n in result if n['stage'] in ('convert_probe','rl_dev')])
        return result
    if mode == 'plateau':
        # GRPO to plateau against a matched SFT control: one job per pass and arm, every scored checkpoint a Dev job,
        # a plateau decision after each pass that gates the next one, then freeze, Test and BC8, report.
        from .plateau import arm_cap, arms, first_pass, pass_grid, pass_points, plateau_policy
        rp=plateau_policy();grid=pass_grid(rp);splits=rp['final']['splits']
        add('PREPARE','prepare_plateau',['VALIDATE'])
        add('RL_PREPARE','rl_prepare',['PREPARE'])
        add('IMPORT','plateau_import',['RL_PREPARE'])
        fresh=[s for s in rp['seeds'] if str(s) not in rp['phases']['p_grpo'].get('resume',{})]
        for seed in fresh:
            add(f'TRAIN_think_{seed}','train',['IMPORT'],True,seed,kind='think')
            add(f'DEV_think_{seed}','dev',[f'TRAIN_think_{seed}'],True,seed,1,'think')
            add(f'PROBE_{seed}','plateau_probe',[f'TRAIN_think_{seed}'],True,seed)
        for kind,seed in arms(rp):
            start=[f'PROBE_{seed}'] if seed in fresh else ['IMPORT']
            for k in range(first_pass(rp,kind,seed),arm_cap(rp,kind)+1):
                name=f'PASS_{kind}_{seed}_{k}'
                add(name,'rl_train_pass',start if k==first_pass(rp,kind,seed) else [f'PASS_{kind}_{seed}_{k-1}',f'DECIDE_{kind}_{seed}_{k-1}'],True,seed,k,kind)
                scored=[f'DEVP_{kind}_{seed}_S{step}' for step in pass_points(rp,k)]
                for step,node in zip(pass_points(rp,k),scored):add(node,'plateau_dev',[name],True,seed,grid.index(step)+1,kind)
                add(f'DECIDE_{kind}_{seed}_{k}','plateau_decide',scored,False,seed,k,kind)
        last=lambda kind,seed:f'DECIDE_{kind}_{seed}_{arm_cap(rp,kind)}'
        main=[(kind,seed) for kind,seed in arms(rp) if not rp['phases'][kind].get('optional')]
        optional=[(kind,seed) for kind,seed in arms(rp) if rp['phases'][kind].get('optional')]
        add('FREEZE','plateau_freeze',[last(*a) for a in main]+[f'DEV_think_{s}' for s in fresh])
        add('FREEZE_OPTIONAL','plateau_freeze_optional',['FREEZE']+[last(*a) for a in optional])
        for group,parent in ((main,'FREEZE'),(optional,'FREEZE_OPTIONAL')):
            for kind,seed in group:
                for split in splits:add(f'FINAL_{split.upper()}_{kind}_{seed}',f'plateau_final_{split}',[parent],True,seed,kind=kind)
        add('REPORT','plateau_report',[n['name'] for n in result if n['stage'].startswith('plateau_final_')])
        return result
    if mode == 'label_prob':
        # Dev-only label probabilities of the four frozen direct adapters: no training, no Test, no BC8.
        from .label_prob import MEMBERS
        add('PREPARE','prepare',['VALIDATE'])
        add('IMPORT','prob_import',['PREPARE'])
        for model,seed in MEMBERS:add(f'SCORE_{model}_{seed}','prob_score',['IMPORT'],True,seed,kind=model)
        add('REPORT','prob_report',[n['name'] for n in result if n['stage']=='prob_score'])
        return result
    if mode == 'final_eval':
        # Freeze receipt (models, rule, prompt-length audit) strictly precedes every Test/BC8 inference.
        add('PREPARE','prepare_final',['VALIDATE'])
        add('FREEZE_MODELS','freeze_models',['PREPARE'])
        add('GPU_CHECK','gpu_probe',['FREEZE_MODELS'],True)
        for split in ('test','bc8'):
            for model in ('A','B'):
                for seed in (3407,3408):add(f'FINAL_{split.upper()}_{model}_{seed}',f'final_{split}',['GPU_CHECK'],True,seed,kind=model)
        add('REPORT','final_report',[n['name'] for n in result if n['stage'] in ('final_test','final_bc8')])
        return result
    if mode == 'split':
        # SFT on document-split part A, annealed pass, signal probe, then continuations on held-out part B.
        from .rlcore import split_policy
        from .split_stages import B_KINDS, SEEDS
        add('PREPARE','prepare_split',['VALIDATE'])
        add('TOKEN_AUDIT','token_audit',['PREPARE'])
        add('GPU_CHECK','gpu_probe',['TOKEN_AUDIT'],True)
        add('RL_PREPARE','rl_prepare',['TOKEN_AUDIT'])
        for seed in SEEDS:add(f'SMOKE_{seed}','smoke',['GPU_CHECK'],True,seed)
        for seed in SEEDS:
            add(f'TRAIN_{seed}','train',[f'SMOKE_{s}' for s in SEEDS],True,seed)
            add(f'DEV_SFT_{seed}','dev',[f'TRAIN_{seed}'],True,seed,1)
        for seed in SEEDS:
            add(f'ANNEAL_PART1_{seed}','rl_smoke_part1',['RL_PREPARE',f'TRAIN_{seed}'],True,seed,kind='anneal')
            add(f'ANNEAL_SMOKE_{seed}','rl_smoke',[f'ANNEAL_PART1_{seed}'],True,seed,kind='anneal')
        for seed in SEEDS:
            add(f'ANNEAL_{seed}','rl_train',[f'ANNEAL_SMOKE_{s}' for s in SEEDS],True,seed,kind='anneal')
            add(f'DEV_ANNEAL_{seed}','rl_dev',[f'ANNEAL_{seed}'],True,seed,kind='anneal')
            add(f'PROBE_{seed}','signal_probe',[f'ANNEAL_{seed}'],True,seed)
        probes=[f'PROBE_{s}' for s in SEEDS]
        for kind in B_KINDS:
            for seed in SEEDS:
                add(f'RL_SMOKE_PART1_{kind}_{seed}','rl_smoke_part1',probes,True,seed,kind=kind)
                add(f'RL_SMOKE_{kind}_{seed}','rl_smoke',[f'RL_SMOKE_PART1_{kind}_{seed}'],True,seed,kind=kind)
        smoke=[n['name'] for n in result if n['stage']=='rl_smoke' and n['kind'] in B_KINDS]
        for kind in B_KINDS:
            for seed in SEEDS:
                name=f'RL_{kind}_{seed}'
                add(name,'rl_train',smoke,True,seed,kind=kind)
                for point in range(1,split_policy()['dev_checkpoints']+1):
                    add(f'RL_DEV_{kind}_{seed}_Q{point}','rl_dev_step',[name],True,seed,point,kind)
                add(f'RL_DEV_{kind}_{seed}','rl_dev',[name],True,seed,kind=kind)
        add('REPORT','split_report',[n['name'] for n in result if n['stage'] in ('dev','rl_dev','rl_dev_step')])
        return result
    if mode == 'rl_recovery':
        # Completed SFT parents are imported, never retrained or reselected.
        require(parent_epoch in range(1,6),'RL recovery needs the selected parent epoch')
        add('PREPARE','prepare',['VALIDATE'])
        add('RL_IMPORT','rl_import',['PREPARE'])
        add('GPU_CHECK','gpu_probe',['RL_IMPORT'],True)
        for seed in (3407,3408):add(f'DEV_PARENT_{seed}','dev',['GPU_CHECK'],True,seed,parent_epoch)
        add('PARENT_CHECK','parent_check',['DEV_PARENT_3407','DEV_PARENT_3408'])
        continuation_nodes(add,result,'PARENT_CHECK')
        add('REPORT','report',[n['name'] for n in result if n['stage']=='rl_dev'])
        return result
    if mode == 'historical':
        add('HISTORY_PREPARE','hist_prepare',['VALIDATE'])
        add('HISTORY_GPU','gpu_probe',['HISTORY_PREPARE'],True)
        previous='HISTORY_GPU'
        for cycle in range(1,6):
            for stage,gpu in [('hist_distill',True),('hist_balance',False),('hist_sft_smoke',True),
                              ('hist_sft',True),('hist_sft_dev',True),('hist_grpo_smoke',True),
                              ('hist_grpo',True),('hist_merge',True),('hist_grpo_dev',True)]:
                name=f'C{cycle}_{stage.upper()}'
                add(name,stage,[previous],gpu,epoch=cycle)
                previous=name
        add('HISTORY_REPORT','hist_report',[previous])
        return result
    add('HISTORY_INVENTORY','hist_inventory',['VALIDATE'])
    if mode in ('all','audit'):
        add('SAVED_AUDIT','audit',['VALIDATE'])
    if mode == 'audit': return result
    add('PREPARE','prepare',['VALIDATE'])
    add('TOKEN_AUDIT','token_audit',['PREPARE'])
    add('GPU_CHECK','gpu_probe',['TOKEN_AUDIT'],True)
    for seed in (3407,3408): add(f'SMOKE_{seed}','smoke',['GPU_CHECK'],True,seed)
    for seed in (3407,3408):
        add(f'TRAIN_{seed}','train',['SMOKE_3407','SMOKE_3408'],True,seed)
        for epoch in range(1,6):add(f'DEV_{seed}_{epoch}','dev',[f'TRAIN_{seed}'],True,seed,epoch)
    add('SELECT','select',[n['name'] for n in result if n['stage']=='dev'])
    continuation_nodes(add,result,'SELECT')
    add('REPORT','report',[n['name'] for n in result if n['stage']=='rl_dev'])
    return result


RETRIES = 3  # Full continuations only; resumes from the last committed checkpoint.


def node_priority(n, optional_kinds=()):
    """Plateau run: scoring first (it gates the next pass), the optional arm last. Other modes: no priorities."""
    if n['stage'] in ('rl_train_pass', 'plateau_dev') and n['kind'] in optional_kinds:
        return -10
    return 10 if n['stage'] == 'plateau_dev' else 0


def dag_lines(ns, jdl_path, gpu_jobs=1, optional_kinds=None):
    lines=[f'MAXJOBS GPU {gpu_jobs}']
    for n in ns:
        # Any healthy BAF GPU large enough for the 4B model: H200 (gpu003) or H100 (gpu002); never the GTX 1080 Ti.
        hardware='(CUDADeviceName == \\"NVIDIA H200\\" || CUDADeviceName == \\"NVIDIA H100 PCIe\\")' if n['gpu'] else 'True'
        lines += [f'JOB {n["name"]} {jdl_path}',f'VARS {n["name"]} stage="{n["stage"]}" arm="{n["kind"]}" seed="{n["seed"]}" epoch="{n["epoch"]}" gpus="{int(n["gpu"])}" memory="{128 if n["gpu"] else 32} GB" hardware="{hardware}"']
        if n['gpu']:lines.append(f'CATEGORY {n["name"]} GPU')
        if optional_kinds is not None and node_priority(n,optional_kinds):lines.append(f'PRIORITY {n["name"]} {node_priority(n,optional_kinds)}')
        if n['stage'] in ('rl_train','rl_train_pass'):
            # Exit code 1 is a Python failure (guard, check, bug): never retry those, so a
            # stochastic safety guard such as the KL limit cannot be re-rolled until it passes.
            lines.append(f'RETRY {n["name"]} {RETRIES} UNLESS-EXIT 1')
        if n['parents']:lines.append('PARENT '+' '.join(n['parents'])+' CHILD '+n['name'])
    return lines


SUBMIT_HOSTS = ('theo198', 'theo199')  # Both submit to the same BAF pool; the run records which one holds its queue.
CEPHFS_IO = ('high', 'medium', 'low')


def previous_round(origin):
    """Round number and seed of the run a further loop round continues: a loop-3 run (round 2) or a round of loopn."""
    if (origin/'loopn_import.json').is_file():
        receipt=load(origin/'loopn_import.json')
        require((origin/'loopn_decision.json').is_file(),'The previous round has no report and decision yet')
        require(load(origin/'loopn_decision.json')['another_round'],'The registered rule ended the loop after the previous round: '+str(load(origin/'loopn_decision.json')['reason']))
        return receipt['round'],receipt['seed']
    require((origin/'loop3_import.json').is_file() and (origin/'loop3_comparison.json').is_file(),'--recover-from must be a finished loop-3 run or a finished further round')
    return 2,load(origin/'loop3_import.json')['seed']


def submit(mode, historical_model=None, historical_train=None, runtime_run=None, recover_from=None, teacher_from=None, direct_from=None, cephfs_io='high', seed=None, round_number=None):
    root=ROOT.parent
    host=os.uname().nodename.split('.')[0]
    require(host in SUBMIT_HOSTS,'Submit on '+' or '.join(SUBMIT_HOSTS))
    require(cephfs_io in CEPHFS_IO,'Unknown CephFS I/O class')
    scheduler=host+'.physik.uni-bonn.de'
    upload=load(root/'UPLOAD_SHA256.json')
    require(set(upload)=={str(p.relative_to(root)) for p in packaged_files(root)},'Package inventory differs')
    for name,digest in upload.items():require(sha(root/name)==digest,'Package file changed: '+name)
    parent_epoch=None
    if mode=='rl_recovery':
        require(recover_from and not runtime_run,'RL recovery needs --recover-from and reuses that run\'s runtime')
        origin=Path(recover_from).resolve()
        selection=load(origin/'selection.json')
        require(selection['passed'] and (origin/'sft_comparison.json').is_file(),'Source run has no passing SFT selection')
        parent_epoch=selection['epoch']
    elif mode=='final_eval':
        require(recover_from and not runtime_run,'Final evaluation needs --recover-from (the run holding models A and B)')
        origin=Path(recover_from).resolve()
        require((origin/'recovery_import.json').is_file() and all((origin/f'train_continued_{s}/completed.json').is_file() for s in (3407,3408)),
                'Source run must be the RL recovery run holding the completed continuation adapters')
    elif mode=='convert':
        require(recover_from and direct_from and not runtime_run,'Conversion needs --recover-from (the loop part-2 run) and --direct-from (the final evaluation run holding direct model A)')
        origin=Path(recover_from).resolve();direct=Path(direct_from).resolve()
        require((origin/'traces/union1/traces.json').is_file() and (origin/'loop2_import.json').is_file() and (origin/'loop2_comparison.json').is_file(),
                '--recover-from must be the finished loop part-2 run with its union traces')
        require((direct/'final_freeze.json').is_file(),'--direct-from must be the final evaluation run with its freeze receipt')
    elif mode=='label_prob':
        require(recover_from and not runtime_run,'Probability scoring needs --recover-from (the final evaluation run holding final_freeze.json)')
        origin=Path(recover_from).resolve()
        require((origin/'final_freeze.json').is_file() and (origin/'frozen/manifest.json').is_file(),'--recover-from must be the final evaluation run with its freeze receipt')
    elif mode=='plateau':
        require(recover_from and not runtime_run,'The plateau run needs --recover-from (the loop part-2 run; it names the part-1 run and the GRPO rerun)')
        origin=Path(recover_from).resolve()
        require((origin/'loop2_import.json').is_file() and (origin/'loop2_comparison.json').is_file() and
                (origin/'train_r_grpo_bal_3407/receipts/step_000682.json').is_file(),'--recover-from must be the finished loop part-2 run with its GRPO 2 checkpoints')
        previous=load(origin/'loop2_import.json')
        require(all((Path(previous[k])/'frozen/manifest.json').is_file() for k in ('part1_run','grpo_rerun')) and
                (Path(previous['grpo_rerun'])/'train_r_grpo_bal_3407/receipts/step_000682.json').is_file(),
                'The part-1 run or the GRPO rerun named by the part-2 run is missing, or the rerun has no committed update 682')
    elif mode=='loop3':
        require(recover_from and seed and not runtime_run,'Loop 3 needs --recover-from (the plateau run; it names part 1, the GRPO rerun and part 2) and --seed')
        require(seed in load(HERE/'reason_loop3_policy.json')['seeds'],'Unregistered loop-3 seed')
        origin=Path(recover_from).resolve()
        require((origin/'plateau_import.json').is_file(),'--recover-from must be the plateau run with its import receipt')
        if seed==3408:
            require((origin/'plateau_p_grpo_3408_pass_1.json').is_file(),'Pass 1 of GRPO 3408 in the plateau run is not decided yet; submit seed 3408 after it')
        previous=load(origin/'plateau_import.json')
        require(all((Path(previous[k])/'frozen/manifest.json').is_file() for k in ('part1_run','grpo_rerun','part2_run')),
                'A run named by the plateau run is missing')
    elif mode=='loopn':
        require(recover_from and seed and round_number and not runtime_run,'A further loop round needs --recover-from (the run of the previous round), --seed and --round')
        rounds=load(HERE/'reason_loopn_policy.json')['rounds']
        origin=Path(recover_from).resolve()
        before,its_seed=previous_round(origin)
        require(its_seed==seed and round_number==before+1 and rounds['first']<=round_number<=rounds['cap'],
                f'--recover-from is round {before} of seed {its_seed}; it can only be continued by round {before+1} of that seed (registered rounds {rounds["first"]} to {rounds["cap"]})')
    elif mode=='vote1':
        require(recover_from and not runtime_run,'The vote run needs --recover-from (the final evaluation run holding final_freeze.json)')
        origin=Path(recover_from).resolve()
        require((origin/'final_freeze.json').is_file(),'--recover-from must be the final evaluation run with its freeze receipt')
        recovery=Path(load(origin/'final_freeze.json')['source_run'])
        full=Path(load(recovery/'recovery_import.json')['source_run'])
        require(all((full/f'train_direct_{s}/epochs/epoch_1/completed.json').is_file() for s in (3407,3408)),'The five-epoch run has no epoch-1 adapters')
    elif mode=='formats':
        require(recover_from and direct_from and not runtime_run,'The formats run needs --recover-from (the plateau run; it names loop part 1) and --direct-from (the split run holding the direct SFT on half A)')
        origin=Path(recover_from).resolve();direct=Path(direct_from).resolve()
        require((origin/'plateau_import.json').is_file() and (origin/'dev_think_3408_epoch_1/completed.json').is_file(),
                '--recover-from must be the plateau run with the Dev run of its reasoning-first SFT 1 for seed 3408')
        part1=Path(load(origin/'plateau_import.json')['part1_run'])
        require((part1/'traces/stage0_A/traces.json').is_file() and (part1/'dev_label_first_3407_epoch_1/completed.json').is_file(),
                'Loop part 1 named by the plateau run lacks its stage-0 traces or the label-first Dev run')
        require((direct/'split.json').is_file() and all((direct/f'dev_direct_{s}_epoch_1/completed.json').is_file() for s in (3407,3408)),
                '--direct-from must be the split run with the Dev runs of its direct SFT on half A')
    elif mode=='round1':
        require(recover_from and not runtime_run,'The round-1 evaluation needs --recover-from (the plateau run; it holds or links the six round-1 adapters)')
        origin=Path(recover_from).resolve()
        require((origin/'plateau_import.json').is_file(),'--recover-from must be the plateau run with its import receipt')
        previous=load(origin/'plateau_import.json')
        require(all((Path(previous[k])/'frozen/manifest.json').is_file() for k in ('part1_run','grpo_rerun')),'A run named by the plateau run is missing')
        require(all((origin/p/'adapter_model.safetensors').is_file() for s in (3407,3408) for p in
                    (f'train_think_{s}/epochs/epoch_1/adapter',f'train_p_grpo_{s}/exports/step_682/adapter',f'train_p_control_{s}/exports/step_682/adapter')),
                'A round-1 adapter is missing from the plateau run')
    elif mode=='dgrpo':
        require(recover_from and direct_from and not runtime_run,'The direct-GRPO run needs --recover-from (the plateau run; it names loop part 1 and the GRPO rerun) and --direct-from (the split run holding the direct SFT on half A)')
        origin=Path(recover_from).resolve();direct=Path(direct_from).resolve()
        require((origin/'plateau_import.json').is_file() and all((origin/f'schedules/B_{s}.json').is_file() for s in (3407,3408)),
                '--recover-from must be the plateau run with its import receipt and half-B schedules')
        previous=load(origin/'plateau_import.json')
        require(all((Path(previous[k])/'frozen/manifest.json').is_file() for k in ('part1_run','grpo_rerun')),'A run named by the plateau run is missing')
        require((direct/'split.json').is_file() and all((direct/f'train_direct_{s}/epochs/epoch_1/completed.json').is_file() and
                (direct/f'dev_direct_{s}_epoch_1/completed.json').is_file() for s in (3407,3408)),
                '--direct-from must be the split run with its direct SFT on half A and the Dev runs of it')
    elif mode=='reason2':
        require(recover_from and teacher_from and not runtime_run,'Loop part 2 needs --recover-from (the reasoning part-1 run) and --teacher-from (the GRPO rerun)')
        origin=Path(recover_from).resolve();teacher=Path(teacher_from).resolve()
        require((origin/'traces/stage0_A/traces.json').is_file() and (origin/'traces/sft1_B/traces.json').is_file(),'--recover-from must be the reasoning part-1 run with both trace sets')
        require((teacher/'grpo2_comparison.json').is_file() and (teacher/'grpo2_import.json').is_file(),'--teacher-from must be the finished GRPO rerun (its report names the best Dev checkpoint)')
    elif mode=='reason_grpo2':
        require(recover_from and not runtime_run,'GRPO rerun needs --recover-from (the reasoning part-1 run)')
        origin=Path(recover_from).resolve()
        require((origin/'reason.json').is_file() and (origin/'train_r_control_3407/completed.json').is_file() and
                (origin/'train_think_3407/epochs/epoch_1/completed.json').is_file(),'Source run must be the reasoning part-1 run with SFT 1 and the SFT control completed')
    else:
        require(not recover_from,'--recover-from applies only to rl_recovery, final_eval, label_prob, convert, plateau, loop3, vote1, formats, reason_grpo2 and reason2')
        origin=Path(runtime_run) if runtime_run else Path(load(ROOT/'fewshot_repair/parent_lock.json')['origin'])
    runtime=origin/'runtime'
    proof=load(runtime/'completed.json');require(proof['passed'],'Completed runtime required')
    for name,digest in proof['files'].items():require(sha(runtime/name)==digest,'Runtime changed')
    BASE.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix={'rl_recovery':'full_pipeline_rl_recovery_v2_','split':'split_rl_v1_','final_eval':'final_eval_v1_','reason1':'reason_part1_v1_','reason_grpo2':'reason_grpo2_v1_','reason2':'reason_part2_v1_','label_prob':'label_prob_v1_','convert':'reason_convert_v1_','plateau':'reason_plateau_v1_','loop3':f'reason_loop3_{seed}_v1_','loopn':f'reason_loop_r{round_number}_{seed}_v1_','vote1':'vote1_v1_','formats':'reason_formats_v1_','dgrpo':'direct_grpo_v1_','round1':'reason_round1_final_v1_'}.get(mode,'full_pipeline_v1_'),dir=BASE))
    dest=Path(tempfile.mkdtemp(prefix='submission_',dir=run))
    (run/'runtime').symlink_to(runtime.resolve(),target_is_directory=True)
    request=dict(mode=mode,runtime_receipt_sha256=sha(runtime/'completed.json'),
         runtime_origin=str(origin), student=load(origin/'models.json')['student'], source_files=upload)
    if mode=='reason_grpo2':
        request.update(recover_from=str(origin),sft_retrained=False)
    if mode=='reason2':
        request.update(recover_from=str(origin),teacher_from=str(teacher))
    if mode=='final_eval':
        request.update(recover_from=str(origin),models=['A','B'],evaluation_only=True)
    if mode=='label_prob':
        request.update(recover_from=str(origin),models=['A','B'],dev_only=True,evaluation_only=True)
    if mode=='convert':
        request.update(recover_from=str(origin),direct_from=str(direct),test_inference=False)
    if mode=='plateau':
        request.update(recover_from=str(origin),part1_run=previous['part1_run'],grpo_rerun=previous['grpo_rerun'],test_inference=True)
    if mode=='loop3':
        request.update(recover_from=str(origin),seed=seed,part1_run=previous['part1_run'],grpo_rerun=previous['grpo_rerun'],
                       part2_run=previous['part2_run'],test_inference=True)
    if mode=='loopn':
        request.update(recover_from=str(origin),seed=seed,round=round_number,test_inference=True)
    if mode=='formats':
        request.update(recover_from=str(origin),direct_from=str(direct),part1_run=str(part1),test_inference=False)
    if mode=='dgrpo':
        request.update(recover_from=str(origin),direct_from=str(direct),test_inference=True)
    if mode=='round1':
        request.update(recover_from=str(origin),part1_run=previous['part1_run'],grpo_rerun=previous['grpo_rerun'],test_inference=True,
                       evaluation_only=True)
    if mode=='vote1':
        request.update(recover_from=str(origin),recovery_run=str(recovery),five_epoch_run=str(full),test_inference=True)
    if mode=='rl_recovery':
        request.update(recover_from=str(origin),parent_epoch=parent_epoch,source_selection_sha256=sha(origin/'selection.json'),
                       sft_retrained=False)
    if mode=='historical':
        require(historical_model and historical_train,'Historical mode requires original Base model and training JSON paths')
        model=Path(historical_model).resolve();data=Path(historical_train).resolve()
        require((model/'config.json').is_file() and (model/'tokenizer_config.json').is_file(),'Missing historical model')
        require('base' in (str(model)+' '+str(load(model/'config.json').get('_name_or_path',''))).lower(),
                'Base checkpoint provenance unclear; never substitute instruct model')
        request['historical_inputs']=dict(model=str(model),train=str(data),model_files=artifacts(model),train_sha256=sha(data),
                                         declared_model_id='unsloth/Qwen3-4B-Base',declared_identity_not_external_hash_proof=True)
    save(run/'request.json',request)
    with tarfile.open(dest/'code.tar.gz','w:gz') as t:
        for p in packaged_files(root):t.add(p,arcname=str(p.relative_to(root)),recursive=False)
        t.add(root/'UPLOAD_SHA256.json',arcname='UPLOAD_SHA256.json',recursive=False)
    worker=dest/'worker.sh';worker.write_bytes((HERE/'worker.sh').read_bytes());worker.chmod(0o755)
    save(dest/'snapshot.json',dict(code_sha256=sha(dest/'code.tar.gz'),worker_sha256=sha(worker),sources=sources(),request_sha256=sha(run/'request.json')))
    text=jdl(dest,run)
    require(text.count('+CephFS_IO = "high"')==1,'Job template changed: CephFS_IO line not found')
    text=text.replace('+CephFS_IO = "high"','+CephFS_IO = "'+cephfs_io+'"')
    optional_kinds=None
    if mode=='plateau':
        # Take an H200 when one is free, an H100 otherwise; both satisfy the requirements.
        require(text.count('requirements = $(hardware)\n')==1,'Job template changed: requirements line not found')
        text=text.replace('requirements = $(hardware)\n','requirements = $(hardware)\nrank = (CUDADeviceName == "NVIDIA H200")\n')
        from .plateau import plateau_policy
        optional_kinds=tuple(k for k,ph in plateau_policy()['phases'].items() if ph.get('optional'))
    policies={'loop3':'reason_loop3_policy.json','loopn':'reason_loopn_policy.json','vote1':'vote1_policy.json','formats':'reason_formats_policy.json','dgrpo':'reason_dgrpo_policy.json','round1':'reason_round1_policy.json'}
    if mode in ('loopn','dgrpo'):
        # Two GRPO jobs on one node must not share accelerate's default port 29500 (clash of 23 November, fixed by hand then).
        old=f'environment = "RESTART_RUN={run} RESTART_SUBMISSION={dest}"'
        require(text.count(old)==1,'Job template changed: environment line not found')
        text=text.replace(old,old[:-1]+' MASTER_ADDR=localhost MASTER_PORT=$RANDOM_INTEGER(49152,65535)"')
    if mode in policies:
        # Same hardware preference as the plateau run, but a lower job priority, so that the plateau run's waiting jobs
        # take a free GPU first. Job priority only orders this user's own jobs.
        require(text.count('requirements = $(hardware)\n')==1,'Job template changed: requirements line not found')
        text=text.replace('requirements = $(hardware)\n','requirements = $(hardware)\nrank = (CUDADeviceName == "NVIDIA H200")\n'
                          f'priority = {int(load(HERE/policies[mode])["priority"])}\n')
    (dest/'job.jdl').write_text(text)
    gpu_jobs=load(HERE/'reason_plateau_policy.json')['gpu_jobs'] if mode=='plateau' else load(HERE/policies[mode])['gpu_jobs'] if mode in policies else 2 if mode in ('split','final_eval','reason1','reason_grpo2','reason2','label_prob','convert') else 1
    dag=dest/'pipeline.dag';dag.write_text('\n'.join(dag_lines(nodes(mode,parent_epoch,seed),dest/'job.jdl',gpu_jobs,optional_kinds))+'\n')
    save(dest/'scheduler_inputs.json',{p.name:sha(p) for p in (dag,worker,dest/'job.jdl')})
    r=subprocess.run(['condor_submit_dag',str(dag)],cwd=dest,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (dest/'scheduler_receipt.txt').write_text(r.stdout);print(r.stdout,flush=True);r.check_returncode()
    match=re.search(r'submitted to cluster (\d+)',r.stdout);require(match,'Missing scheduler ID; inspect receipt before resubmitting')
    save(run/'submission.json',dict(dag_cluster=int(match[1]),scheduler=scheduler,cephfs_io=cephfs_io,run=str(run),submission=str(dest),receipt_sha256=sha(dest/'scheduler_receipt.txt')))
    pointer=Path.home()/{'historical':'historical_pipeline_latest.env','rl_recovery':'full_pipeline_rl_recovery_v2_latest.env','split':'split_rl_latest.env','final_eval':'final_eval_latest.env','reason1':'reason_part1_latest.env','reason_grpo2':'reason_grpo2_latest.env','reason2':'reason_part2_latest.env','label_prob':'label_prob_latest.env','convert':'reason_convert_latest.env','plateau':'reason_plateau_latest.env','loop3':f'reason_loop3_{seed}_latest.env','loopn':f'reason_loop_r{round_number}_{seed}_latest.env','vote1':'vote1_latest.env','formats':'reason_formats_latest.env','dgrpo':'direct_grpo_latest.env','round1':'reason_round1_final_latest.env'}.get(mode,'full_pipeline_latest.env')
    if pointer.exists():save(run/'previous_pointer.json',dict(text=pointer.read_text()))
    vals=dict(FULL_RUN=str(run),FULL_SUBMISSION=str(dest),FULL_DAG=match[1],FULL_SCHEDULER=scheduler,FULL_SOURCE=str(root))
    pointer.write_text(''.join(f'export {k}={shlex.quote(v)}\n' for k,v in vals.items()))
    print('Run:',run,'\nStatus pointer:',pointer,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','baseline','audit','historical','rl_recovery','split','final_eval','reason1','reason_grpo2','reason2','label_prob','convert','plateau','loop3','loopn','vote1','formats','dgrpo','round1'],default='all',nargs='?')
    p.add_argument('--seed',type=int,help='Seed of a loop-3 run (3407, or 3408 after pass 1 of its GRPO run in the plateau run) or of a further loop round')
    p.add_argument('--round',type=int,help='loopn: the round to run (3 continues a loop-3 run, 4 continues round 3, ...)')
    p.add_argument('--historical-model');p.add_argument('--historical-train');p.add_argument('--runtime-run')
    p.add_argument('--recover-from',help='Completed full-pipeline run whose selected SFT parents are reused (rl_recovery only)')
    p.add_argument('--teacher-from',help='Finished GRPO rerun whose best Dev checkpoint is the distillation teacher (reason2 only)')
    p.add_argument('--direct-from',help='convert: final evaluation run whose frozen direct model A is converted; formats and dgrpo: split run with the direct SFT on half A')
    p.add_argument('--cephfs-io',choices=CEPHFS_IO,default='high',help='CephFS I/O class declared for every job (gpu002 accepts medium or lower)')
    a=p.parse_args()
    require(a.seed is None or a.mode in ('loop3','loopn'),'--seed applies only to loop3 and loopn')
    require(a.round is None or a.mode=='loopn','--round applies only to loopn')
    submit(a.mode,a.historical_model,a.historical_train,a.runtime_run,a.recover_from,a.teacher_from,a.direct_from,a.cephfs_io,a.seed,a.round)


if __name__=='__main__':main()
