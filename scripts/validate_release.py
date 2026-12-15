"""Run the CPU engineering gate; optional quality promotion remains independent."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cinemarestore.runtime import write_json_exclusive


def run_check(name, command, folder, *, required=True, timeout=900):
    started = time.perf_counter()
    log = folder / f"{name}.log"
    with log.open("x", encoding="utf-8") as handle:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                    # Motion controls rely on assertions, including when
                                    # the parent shell exports PYTHONOPTIMIZE=1.
                                    env={**os.environ, "PYTHONOPTIMIZE": "0"},
                                    text=True, timeout=timeout, check=False)
            code, error = result.returncode, None
        except (OSError, subprocess.TimeoutExpired) as exception:
            code, error = None, str(exception)
            handle.write(f"\n{error}\n")
    return {"name": name, "command": command, "required": required,
            "exit_code": code, "passed": code == 0, "error": error,
            "elapsed_seconds": time.perf_counter() - started, "log": log.name}


def git_output(*args):
    """Report unknown provenance for archives, even inside another checkout."""
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new report directory; never replaces a prior run")
    parser.add_argument("--require-no-skips", action="store_true",
                        help="fail if any test is skipped, including optional model checks")
    parser.add_argument("--include-experimental-quality", action="store_true")
    parser.add_argument("--require-quality", action="store_true",
                        help="also fail unless the experimental synthetic promotion gates pass")
    args = parser.parse_args(argv)
    output = args.output or ROOT / "reports" / ("local-release-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    python = sys.executable
    test_summary = output / "tests.json"
    test_command = [python, "-m", "scripts.release_tests", str(test_summary)]
    if args.require_no_skips:
        test_command.append("--require-no-skips")
    checks = [
        run_check("doctor", [python, "-m", "cinemarestore", "doctor", "--json"], output),
        run_check("unit-integration", test_command, output),
        run_check("motion-controls", [python, "benchmark/motion_inverse_controls.py", "--output",
                                      str(output / "motion-controls.json")], output),
        run_check("phase-control", [python, "benchmark/phase_control.py", str(output / "phase-control")], output),
    ]
    test_check = next(check for check in checks if check["name"] == "unit-integration")
    try:
        test_check["summary"] = json.loads(test_summary.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        test_check["passed"] = False
        test_check["error"] = test_check["error"] or f"Missing or invalid test summary: {error}"
    promotion = None
    if args.include_experimental_quality or args.require_quality:
        check = run_check("experimental-quality", [python, "benchmark/temporal_quality.py", "--output",
                                                    str(output / "temporal-quality.json")],
                          output)
        checks.append(check)
        if check["passed"]:
            report = json.loads((output / "temporal-quality.json").read_text(encoding="utf-8"))
            promotion = report.get("promote_over_archived") is True
            check["promotion_gates"] = report.get("gates")
            if args.require_quality:
                check["passed"] = promotion
    passed = all(check["passed"] for check in checks if check["required"])
    revision = git_output("rev-parse", "HEAD")
    status = git_output("status", "--porcelain")
    payload = {
        "schema_version": 1,
        "scope": "CPU engineering gate; a pass does not complete the T01-T32 research taskbook",
        "source_revision": revision,
        "working_tree_modified": bool(status) if status is not None else None,
        "engineering_passed": all(check["passed"] for check in checks if check["name"] != "experimental-quality"),
        "experimental_synthetic_promotion_passed": promotion,
        "require_quality": args.require_quality,
        "require_no_skips": args.require_no_skips,
        "all_requested_gates_passed": passed,
        "research_completion": "not certified; requires representative footage, trained-model quality and measured target hardware",
        "checks": checks,
    }
    write_json_exclusive(output / "readiness.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
