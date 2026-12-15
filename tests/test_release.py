"""Release checks must distinguish completed tests from skipped work."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import release_tests, validate_release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_imports_do_not_run_cli_or_load_optional_dependencies(self):
        probe = """
import sys
sys.modules['torch'] = sys.modules['PIL'] = None
sys.path.insert(0, sys.argv[1])
sys.argv = ['probe', 'accidental-directory']
import baseline
import run_model
import benchmark.phase_control
"""
        result = subprocess.run(
            [sys.executable, "-c", probe, str(Path(__file__).resolve().parents[1])],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_no_git_in_archive(self):
        with (
            patch.object(validate_release, "ROOT", self.root),
            patch("scripts.validate_release.subprocess.run") as git,
        ):
            self.assertIsNone(validate_release.git_output("rev-parse", "HEAD"))
            git.assert_not_called()
            (self.root / ".git").mkdir()
            git.side_effect = FileNotFoundError("missing git")
            self.assertIsNone(validate_release.git_output("rev-parse", "HEAD"))

    def test_empty_and_skipped_suites_fail_closed(self):
        def skipped():
            raise unittest.SkipTest("optional model")

        def success():
            pass

        for index, (tests, strict, expected) in enumerate(
            (
                ([], False, 1),
                ([skipped], False, 1),
                ([success, skipped], False, 0),
                ([success, skipped], True, 1),
                ([success], True, 0),
            )
        ):
            with (
                self.subTest(index=index),
                redirect_stderr(io.StringIO()),
                redirect_stdout(io.StringIO()),
            ):
                suite = unittest.TestSuite(
                    unittest.FunctionTestCase(test) for test in tests
                )
                path = self.root / f"{index}.json"
                self.assertEqual(
                    release_tests.run_tests(suite, path, require_no_skips=strict),
                    expected,
                )
                report = json.loads(path.read_text())
                self.assertEqual(report["tests_run"], len(tests))
                self.assertEqual(report["successes"], tests.count(success))
                self.assertEqual(report["skipped"], tests.count(skipped))
                if skipped in tests:
                    self.assertEqual(
                        report["skip_reasons"][0]["reason"], "optional model"
                    )
