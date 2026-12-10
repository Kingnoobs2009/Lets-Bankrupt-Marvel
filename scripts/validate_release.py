"""Run the CPU engineering gate; optional quality promotion remains independent."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cinemarestore.runtime import write_json_exclusive


def run_check(name, command, folder, *, required=True, timeout=900):
    started = time.perf_counter()
    log = folder / f"{name}.log"
    with log.open("x", encoding="utf-8") as handle:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                    text=True, timeout=timeout, check=False)
            code, error = result.returncode, None
        except (OSError, subprocess.TimeoutExpired) as exception:
            code, error = None, str(exception)
            handle.write(f"\n{error}\n")
    return {"name": name, "command": command, "required": required,
            "exit_code": code, "passed": code == 0, "error": error,
            "elapsed_seconds": time.perf_counter() - started, "log": log.name}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new report directory; never replaces a prior run")
    parser.add_argument("--include-experimental-quality", action="store_true")
    parser.add_argument("--require-quality", action="store_true",
                        help="also fail unless the experimental synthetic promotion gates pass")
    args = parser.parse_args(argv)
    output = args.output or ROOT / "reports" / ("local-release-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    python = sys.executable
    checks = [
        run_check("doctor", [python, "-m", "cinemarestore", "doctor", "--json"], output),
        run_check("unit-integration", [python, "-m", "unittest", "discover", "-s", "tests", "-v"], output),
        run_check("motion-controls", [python, "benchmark/motion_inverse_controls.py", "--output",
                                      str(output / "motion-controls.json")], output),
        run_check("phase-control", [python, "benchmark/phase_control.py", str(output / "phase-control")], output),
    ]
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
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
    payload = {
        "schema_version": 1,
        "scope": "CPU engineering gate; a pass does not complete the T01-T32 research taskbook",
        "source_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "working_tree_modified": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "engineering_passed": all(check["passed"] for check in checks if check["name"] != "experimental-quality"),
        "experimental_synthetic_promotion_passed": promotion,
        "require_quality": args.require_quality,
        "all_requested_gates_passed": passed,
        "research_completion": "not certified; requires representative footage, trained-model quality and measured target hardware",
        "checks": checks,
    }
    write_json_exclusive(output / "readiness.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
