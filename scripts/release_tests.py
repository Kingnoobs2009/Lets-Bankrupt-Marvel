"""Run unittest discovery in isolation and record exact counts and skip reasons."""

import argparse
import unittest
from pathlib import Path

from cinemarestore.runtime import write_json_exclusive


class CountingResult(unittest.TextTestResult):
    # Skip entries can refer to an entire class or to a subtest, so subtracting
    # their number from testsRun does not give a reliable success count.
    successes = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.successes += 1


def run_tests(suite, output, *, require_no_skips=False):
    result = unittest.TextTestRunner(verbosity=2, resultclass=CountingResult).run(suite)
    summary = {
        "tests_run": result.testsRun,
        "successes": result.successes,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "skip_reasons": [
            {"test": str(test), "reason": reason} for test, reason in result.skipped
        ],
    }
    write_json_exclusive(output, summary)
    if not result.successes:
        print("No tests passed. Check test discovery and runtime prerequisites.")
        return 1
    if require_no_skips and result.skipped:
        print("This release check requires all tests to run without skips.")
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-no-skips", action="store_true")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover("tests")
    raise SystemExit(
        run_tests(suite, args.output, require_no_skips=args.require_no_skips)
    )
