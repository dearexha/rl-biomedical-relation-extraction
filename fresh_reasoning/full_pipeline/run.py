import argparse
from pathlib import Path
from ..diagnostic_continuation.core import versions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--epoch', type=int, default=1)
    p.add_argument('--kind', default='direct')
    a = p.parse_args(); r = a.run
    versions()
    # The rubric is part of the frozen experiment definition; older runs have none and keep the original.
    if (r / 'frozen/config.json').exists():
        from ..targets import set_rubric
        from ..contracts import load as _load
        set_rubric(_load(r / 'frozen/config.json').get('rubric', 'original'))
    if a.stage == 'hist_inventory':
        from .historical import inventory
        inventory(r)
    elif a.stage == 'hist_prepare':
        from .historical import prepare
        prepare(r)
    elif a.stage in ('hist_sft_dev','hist_grpo_dev'):
        from .historical_eval import evaluate
        evaluate(r,a.epoch,'sft' if a.stage=='hist_sft_dev' else 'grpo')
    elif a.stage == 'hist_report':
        from .historical_eval import report
        report(r)
    elif a.stage.startswith('hist_'):
        from .historical import execute
        execute(r,a.stage,a.epoch)
    elif a.stage == 'prepare':
        from .data import prepare
        prepare(r)
    elif a.stage == 'prepare_final':
        from .data import prepare
        prepare(r, final=True)
    elif a.stage == 'freeze_models':
        from .final_eval import freeze_models
        freeze_models(r)
    elif a.stage in ('final_test', 'final_bc8'):
        from .final_eval import evaluate
        evaluate(r, a.kind, a.seed, a.stage.split('_')[1])
    elif a.stage == 'final_report':
        from .final_eval import report
        report(r)
    elif a.stage == 'prepare_convert':
        from .data import prepare
        prepare(r, split=True, reason=True, convert=True)
    elif a.stage == 'convert_import':
        from .convert import convert_import
        convert_import(r)
    elif a.stage == 'convert_probe':
        from .convert import probe
        probe(r, a.kind)
    elif a.stage == 'convert_report':
        from .convert import report
        report(r)
    elif a.stage == 'prepare_plateau':
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, plateau=True)
    elif a.stage == 'plateau_import':
        from .plateau import plateau_import
        plateau_import(r)
    elif a.stage == 'plateau_probe':
        from .plateau import probe
        probe(r, a.seed)
    elif a.stage == 'rl_train_pass':
        from .plateau import train_pass
        train_pass(r, a.kind, a.seed, a.epoch)
    elif a.stage == 'plateau_dev':
        from .plateau import dev
        dev(r, a.kind, a.seed, a.epoch)
    elif a.stage == 'plateau_decide':
        from .plateau import decide_pass
        decide_pass(r, a.kind, a.seed, a.epoch)
    elif a.stage in ('plateau_freeze', 'plateau_freeze_optional'):
        from .plateau import freeze
        freeze(r, a.stage.endswith('optional'))
    elif a.stage in ('plateau_final_test', 'plateau_final_bc8'):
        from .plateau import final_eval
        final_eval(r, a.kind, a.seed, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'plateau_report':
        from .plateau import report
        report(r)
    elif a.stage == 'prepare_loop3':
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, loop3=True)
    elif a.stage == 'loop3_import':
        from .loop3 import loop3_import
        loop3_import(r)
    elif a.stage == 'loop3_distill':
        from .loop3 import distill
        distill(r)
    elif a.stage == 'loop3_merge':
        from .loop3 import merge
        merge(r)
    elif a.stage == 'loop3_probe':
        from .loop3 import probe
        probe(r)
    elif a.stage == 'loop3_freeze':
        from .loop3 import freeze
        freeze(r)
    elif a.stage in ('loop3_final_test', 'loop3_final_bc8'):
        from .loop3 import final_eval
        final_eval(r, a.kind, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'loop3_report':
        from .loop3 import report
        report(r)
    elif a.stage == 'prepare_loopn':
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, loopn=True)
    elif a.stage == 'loopn_import':
        from .loopn import loopn_import
        loopn_import(r)
    elif a.stage == 'loopn_distill':
        from .loopn import distill
        distill(r)
    elif a.stage == 'loopn_merge':
        from .loopn import merge
        merge(r)
    elif a.stage == 'loopn_probe':
        from .loopn import probe
        probe(r)
    elif a.stage == 'loopn_freeze':
        from .loopn import freeze
        freeze(r)
    elif a.stage in ('loopn_final_test', 'loopn_final_bc8'):
        from .loopn import final_eval
        final_eval(r, a.kind, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'loopn_report':
        from .loopn import report
        report(r)
    elif a.stage in ('prepare_lf1', 'prepare_lf2'):
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, lf=int(a.stage[-1]))
    elif a.stage == 'lf1_import':
        from .lfloop import round1_import
        round1_import(r)
    elif a.stage == 'lf1_probe':
        from .lfloop import probe
        probe(r)
    elif a.stage == 'lf2_import':
        from .lfloop import round2_import
        round2_import(r)
    elif a.stage == 'lf2_distill':
        from .lfloop import distill
        distill(r)
    elif a.stage == 'lf2_merge':
        from .lfloop import merge
        merge(r)
    elif a.stage == 'lf2_probe':
        from .lfloop import probe
        probe(r)
    elif a.stage == 'lf2_freeze':
        from .lfloop import freeze
        freeze(r)
    elif a.stage in ('lf2_final_test', 'lf2_final_bc8'):
        from .lfloop import final_eval
        final_eval(r, a.kind, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'lf2_report':
        from .lfloop import report
        report(r)
    elif a.stage == 'prepare_dgrpo':
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, dgrpo=True)
    elif a.stage == 'prepare_round1':
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, round1=True)
    elif a.stage == 'round1_import':
        from .round1 import round1_import
        round1_import(r)
    elif a.stage in ('round1_final_test', 'round1_final_bc8'):
        from .round1 import final_eval
        final_eval(r, a.kind, a.seed, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'round1_report':
        from .round1 import report
        report(r)
    elif a.stage == 'dgrpo_import':
        from .dgrpo import dgrpo_import
        dgrpo_import(r)
    elif a.stage == 'dgrpo_probe':
        from .dgrpo import probe
        probe(r, a.seed)
    elif a.stage == 'dgrpo_freeze':
        from .dgrpo import freeze
        freeze(r)
    elif a.stage in ('dgrpo_final_test', 'dgrpo_final_bc8'):
        from .dgrpo import final_eval
        final_eval(r, a.kind, a.seed, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'dgrpo_report':
        from .dgrpo import report
        report(r)
    elif a.stage == 'prepare_formats':
        from .data import prepare
        prepare(r, split=True, reason=True, formats=True)
    elif a.stage == 'formats_import':
        from .formats import formats_import
        formats_import(r)
    elif a.stage == 'zero_shot_dev':
        from .formats import zero_shot
        zero_shot(r)
    elif a.stage == 'formats_report':
        from .formats import report
        report(r)
    elif a.stage == 'prepare_vote':
        from .data import prepare
        prepare(r, final=True, vote=True)
    elif a.stage == 'vote_import':
        from .vote1 import vote_import
        vote_import(r)
    elif a.stage == 'vote_freeze':
        from .vote1 import vote_freeze
        vote_freeze(r)
    elif a.stage in ('vote_final_test', 'vote_final_bc8'):
        from .vote1 import vote_final
        vote_final(r, a.seed, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'vote_report':
        from .vote1 import vote_report
        vote_report(r)
    elif a.stage == 'prob_import':
        from .label_prob import prob_import
        prob_import(r)
    elif a.stage == 'prob_score':
        from .label_prob import score
        score(r, a.kind, a.seed)
    elif a.stage == 'prob_report':
        from .label_prob import report
        report(r)
    elif a.stage == 'prepare_guideline':
        from .data import prepare
        prepare(r, final=True, reason_sft=True, rubric='guideline')
    elif a.stage == 'prepare_reason_sft':
        from .data import prepare
        prepare(r, final=True, reason_sft=True)
    elif a.stage == 'trace_shard':
        from .reason_sft import trace_shard
        trace_shard(r, a.epoch - 1)
    elif a.stage == 'merge_traces':
        from .reason_sft import merge_traces
        merge_traces(r)
    elif a.stage == 'r_select':
        from .reason_sft import select
        select(r)
    elif a.stage == 'reason_freeze':
        from .reason_sft import freeze
        freeze(r)
    elif a.stage in ('reason_final_test', 'reason_final_bc8'):
        from .reason_sft import final_eval
        final_eval(r, a.kind, a.stage.rsplit('_', 1)[1])
    elif a.stage == 'reason_sft_report':
        from .reason_sft import report
        report(r)
    elif a.stage == 'prepare_loop2':
        from .data import prepare
        prepare(r, split=True, final=True, reason=True, loop2=True)
    elif a.stage == 'loop2_import':
        from .loop2 import loop2_import
        loop2_import(r)
    elif a.stage == 'distill':
        from .loop2 import distill
        distill(r, a.kind)
    elif a.stage == 'loop2_merge':
        from .loop2 import merge
        merge(r)
    elif a.stage == 'loop2_freeze':
        from .loop2 import freeze
        freeze(r)
    elif a.stage == 'loop2_final':
        from .loop2 import final_eval
        final_eval(r, a.kind)
    elif a.stage == 'loop2_report':
        from .loop2 import report
        report(r)
    elif a.stage == 'grpo2_import':
        from .grpo_fix import grpo2_import
        grpo2_import(r)
    elif a.stage == 'grpo2_report':
        from .grpo_fix import grpo2_report
        grpo2_report(r)
    elif a.stage == 'prepare_reason':
        from .data import prepare
        prepare(r, split=True, reason=True)
    elif a.stage == 'traces0':
        from .reason_stages import traces0
        traces0(r)
    elif a.stage == 'r_probe':
        from .reason_stages import probe
        probe(r, a.kind)
    elif a.stage == 'reason_report':
        from .reason_stages import report, export
        report(r); export(r)
    elif a.stage == 'prepare_split':
        from .data import prepare
        prepare(r, split=True)
    elif a.stage == 'signal_probe':
        from .split_stages import probe
        probe(r, a.seed)
    elif a.stage == 'rl_dev_step':
        from .evaluate import evaluate
        evaluate(r, 'direct', a.seed, 0, a.kind, checkpoint=a.epoch)
    elif a.stage == 'split_report':
        from .split_stages import report, export
        report(r); export(r)
    elif a.stage == 'token_audit':
        from .data import token_audit
        token_audit(r)
    elif a.stage == 'gpu_probe':
        from ..fewshot_restart.gpu_uuid import probe
        probe(r)
    elif a.stage == 'smoke':
        from ..gpu import train
        from .train import target_dir
        train(r/'frozen', target_dir(r, a.kind), r/'models.json', r/f'smoke_student_{a.kind}_{a.seed}', a.kind, a.seed, smoke=True)
    elif a.stage == 'train':
        from .train import train
        train(r, a.kind, a.seed)
    elif a.stage in ('dev', 'rl_dev'):
        from .evaluate import evaluate
        evaluate(r, a.kind if a.stage == 'dev' else 'direct', a.seed, a.epoch, 'sft' if a.stage == 'dev' else a.kind)
    elif a.stage == 'select':
        from .report import select
        select(r)
    elif a.stage == 'rl_prepare':
        from .rlcore import prepare
        prepare(r)
    elif a.stage == 'rl_smoke_part1':
        from .rltrain import train
        train(r, a.seed, a.kind, smoke=True, stop_after=1)
    elif a.stage in ('rl_smoke', 'rl_train'):
        from .rltrain import train
        train(r, a.seed, a.kind, smoke=a.stage == 'rl_smoke')
    elif a.stage == 'report':
        from .report import report, export
        report(r); export(r)
    elif a.stage == 'rl_import':
        from .recovery import rl_import
        rl_import(r)
    elif a.stage == 'parent_check':
        from .recovery import parent_check
        parent_check(r)
    elif a.stage == 'audit':
        from .saved_audit import audit
        audit(r)
    else:
        raise ValueError('Unknown stage: ' + a.stage)


if __name__ == '__main__': main()
