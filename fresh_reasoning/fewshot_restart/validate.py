"""BAF CPU node runs old regression suites and new scientific/operational contracts."""
import argparse
import importlib.metadata
import io
from pathlib import Path
import unittest
from ..contracts import load, require, save, sha, sources
from ..diagnostic_continuation.core import versions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    run = p.parse_args().run
    versions()
    save(run / 'dependencies.json', {d.metadata['Name']: d.version
        for d in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata['Name'].lower())})
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([loader.discover('fresh_reasoning/tests')])
    for name in ('gold_explanation', 'review_intake', 'conditioned_pipeline', 'sentence_evidence',
                 'evidence_recovery', 'production_evidence', 'student_continuation',
                 'reasoning_parallel', 'context_recovery', 'experiment_reset', 'diagnostic_continuation', 'fewshot_restart'):
        suite.addTests(loader.loadTestsFromName(f'fresh_reasoning.{name}.checks'))
    with (run / 'cpu_tests.log').open('w') as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    expected_tests = 182  # 178 previous contracts plus four UUID compatibility contracts.
    passed = result.wasSuccessful() and not result.skipped and result.testsRun == expected_tests
    save(run / 'validation.json', dict(passed=passed, sources=sources(), tests_run=result.testsRun,
        expected_tests=expected_tests, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        log_sha256=sha(run / 'cpu_tests.log')))
    require(passed, 'CPU tests failed/skipped; inspect cpu_tests.log; no GPU training unlocked')
    print('CPU_VALIDATION_COMPLETE', result.testsRun, 'tests', flush=True)


if __name__ == '__main__':
    main()
