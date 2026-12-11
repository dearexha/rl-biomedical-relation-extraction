"""All test execution belongs to this BAF CPU node."""
import argparse
import unittest
from pathlib import Path
from ..contracts import load, save, sha, sources, require
from ..fewshot_restart.validate import main as legacy_validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    run = parser.parse_args().run
    legacy_validation()  # Same --run arguments; all 182 legacy contracts must pass.
    previous = load(run / 'validation.json')
    save(run / 'legacy_validation.json', previous)
    # Fail closed if this stage is interrupted before the new checks finish.
    save(run / 'validation.json', dict(passed=False, sources=sources(), stage='repair_checks_pending'))
    suite = unittest.defaultTestLoader.loadTestsFromName('fresh_reasoning.fewshot_repair.checks')
    with (run / 'repair_tests.log').open('w') as f:
        result = unittest.TextTestRunner(stream=f, verbosity=2).run(suite)
    expected = 16
    passed = result.wasSuccessful() and not result.skipped and result.testsRun == expected
    save(run / 'validation.json', dict(passed=passed, sources=sources(), legacy=previous,
         repair_tests=result.testsRun, expected_repair_tests=expected,
         failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
         repair_log_sha256=sha(run / 'repair_tests.log')))
    require(passed, 'Repair CPU tests failed; inspect repair_tests.log')
    print('CPU_VALIDATION_COMPLETE', previous['tests_run'] + result.testsRun, 'tests', flush=True)


if __name__ == '__main__':
    main()
