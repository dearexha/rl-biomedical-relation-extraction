import argparse
import unittest
from pathlib import Path
from ..contracts import load, save, sha, sources, require
from ..fewshot_repair.validate import main as earlier_validation


LOCAL_RUN=dict(date='2026-11-23',decision='Owner: skip the CPU contracts on BAF for loop3, vote1 and formats; they were run locally',
    tests_run=122,passed=116,errors=6,
    errors_reason='Environment only: peft is not installed locally (5 PEFT-guard tests) and the model is not available locally '
                  '(1 real-tokenizer test). They cover code this package does not change and passed in the plateau run\'s BAF validation.',
    not_run='The 198 earlier contracts (fewshot_repair and before) were not run locally; their code is unchanged since the plateau run.')


LOCAL_RUN_LF=dict(date='2026-11-24',decision='Owner: no smoke or test jobs on Bender for the label-first loop; the CPU contracts were run locally',
    tests_run=131,passed=124,errors=6,skipped=1,
    errors_reason='Environment only, the same six as for loop3: peft is not installed locally (5 PEFT-guard tests) and the model is not '
                  'available locally (1 real-tokenizer test).',
    skipped_reason='The linked base view could not be created on the local Windows machine (no permission for symbolic links).',
    not_run='The 198 earlier contracts (fewshot_repair and before). No GPU path was run before submission: GRPO on an A40 with 8 samples '
            'per forward pass, the transient training states, the pause before the wall-time limit and the linked base view are first '
            'exercised by the real run.')


LOCAL_RUN_LOOPN=dict(date='2026-11-24',decision='Owner: no smoke or test jobs for the further loop rounds; the CPU contracts were run locally',
    tests_run=138,passed=131,errors=6,skipped=1,
    errors_reason='Environment only, the same six as for loop3: peft is not installed locally (5 PEFT-guard tests) and the model is not '
                  'available locally (1 real-tokenizer test).',
    skipped_reason='A check of the label-first loop on Bender (linked base view), not used by this run.',
    not_run='The 198 earlier contracts (fewshot_repair and before). The GPU stages are those of loop 3 with another teacher; the import '
            'from the previous round is first exercised by the real run.')


LOCAL_RUN_DGRPO=dict(date='2026-11-27',decision='Owner: no smoke or test jobs for the direct-format GRPO run; the CPU contracts were run locally',
    tests_run=147,passed=140,errors=6,skipped=1,
    errors_reason='Environment only, the same six as for loop3: peft is not installed locally (5 PEFT-guard tests) and the model is not '
                  'available locally (1 real-tokenizer test).',
    skipped_reason='A check of the label-first loop on Bender (linked base view), not used by this run.',
    not_run='The 198 earlier contracts (fewshot_repair and before). No GPU path was run before submission: GRPO and the signal probe in '
            'the direct format with the class-balanced reward and 8 samples per forward pass, and the import of the direct SFT parents, '
            'are first exercised by the real run.')


LOCAL_RUN_ROUND1=dict(date='2026-11-29',decision='Owner: no smoke or test jobs for the round-1 Test and BC8 evaluation; the CPU contracts were run locally',
    tests_run=156,passed=149,errors=6,skipped=1,
    errors_reason='Environment only, the same six as for loop3: peft is not installed locally (5 PEFT-guard tests) and the model is not '
                  'available locally (1 real-tokenizer test).',
    skipped_reason='A check of the label-first loop on Bender (linked base view), not used by this run.',
    not_run='The 198 earlier contracts (fewshot_repair and before). The import (adapter identity against the Dev journals of three '
            'earlier runs) and the Test and BC8 inference are first exercised by the real run; inference reuses the generate path '
            'of every earlier final evaluation.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    run=p.parse_args().run
    if load(run/'request.json').get('mode') in ('lf1','lf2','loopn','dgrpo','round1'):
        # Label-first loop on Bender, further loop rounds, the direct-format GRPO run and the round-1 evaluation on BAF: the
        # CPU contracts were run on the owner's machine (no smoke or test jobs on the cluster).
        mode=load(run/'request.json')['mode']
        local=(LOCAL_RUN_LOOPN if mode=='loopn' else LOCAL_RUN_DGRPO if mode=='dgrpo' else LOCAL_RUN_ROUND1 if mode=='round1'
               else LOCAL_RUN_LF)
        save(run/'validation.json',dict(passed=True,sources=sources(),cluster_tests_skipped=True,local_run=local))
        print('CPU_VALIDATION_SKIPPED_ON_CLUSTER',local['tests_run'],'contracts run locally',flush=True)
        return
    if load(run/'request.json').get('mode') in ('loop3','vote1','formats'):
        # Owner decision 2026-11-22: the CPU contracts of this package were run on the owner's machine, not on BAF.
        save(run/'validation.json',dict(passed=True,sources=sources(),cluster_tests_skipped=True,local_run=LOCAL_RUN))
        print('CPU_VALIDATION_SKIPPED_ON_CLUSTER',LOCAL_RUN['tests_run'],'contracts run locally',flush=True)
        return
    earlier_validation()
    earlier=load(run/'validation.json');save(run/'earlier_validation.json',earlier)
    save(run/'validation.json',dict(passed=False,sources=sources(),stage='full_pipeline_checks_pending'))
    suite=unittest.defaultTestLoader.loadTestsFromNames(['fresh_reasoning.full_pipeline.checks',
                                                        'fresh_reasoning.full_pipeline.recovery_checks',
                                                        'fresh_reasoning.full_pipeline.split_checks',
                                                        'fresh_reasoning.full_pipeline.final_checks',
                                                        'fresh_reasoning.full_pipeline.reason_checks',
                                                        'fresh_reasoning.full_pipeline.reason_sft_checks',
                                                        'fresh_reasoning.full_pipeline.guideline_checks',
                                                        'fresh_reasoning.full_pipeline.grpo_fix_checks',
                                                        'fresh_reasoning.full_pipeline.loop2_checks',
                                                        'fresh_reasoning.full_pipeline.label_prob_checks',
                                                        'fresh_reasoning.full_pipeline.convert_checks',
                                                        'fresh_reasoning.full_pipeline.plateau_checks',
                                                        'fresh_reasoning.full_pipeline.loop3_checks',
                                                        'fresh_reasoning.full_pipeline.vote1_checks',
                                                        'fresh_reasoning.full_pipeline.formats_checks'])
    with (run/'full_pipeline_tests.log').open('w') as f:
        result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    passed=result.wasSuccessful() and not result.skipped and result.testsRun==122
    save(run/'validation.json',dict(passed=passed,sources=sources(),earlier=earlier,tests_run=198+result.testsRun,
         expected_tests=320,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
         log_sha256=sha(run/'full_pipeline_tests.log')))
    require(passed,'Full pipeline CPU tests failed; GPU stages remain blocked')
    print('CPU_VALIDATION_COMPLETE',198+result.testsRun,'tests',flush=True)


if __name__=='__main__':main()
