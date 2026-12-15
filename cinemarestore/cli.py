"""Installed commands; heavyweight restoration imports are intentionally lazy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import __version__


def _doctor(argv):
    from .runtime import doctor, write_json_exclusive
    parser = argparse.ArgumentParser(prog="cinemarestore doctor", description="Check installed runtime prerequisites")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    parser.add_argument("--output", type=Path, help="write a new JSON report without replacing an existing file")
    parser.add_argument("--require-cuda", action="store_true", help="fail when CUDA is unavailable")
    args = parser.parse_args(argv)
    report = doctor(require_cuda=args.require_cuda)
    if args.output:
        write_json_exclusive(args.output, report)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"CinemaRestore {__version__} | Python {report['python']}")
        print("CPU runtime:", "ready" if report["cpu_ready"] else "missing requirements")
        for name, value in {**report["dependencies"], **report["executables"]}.items():
            print(f"  {name}: {'OK' if value['available'] else 'MISSING'} ({value.get('version') or value.get('error', '')})")
        print("CUDA:", "available" if report["cuda"]["available"] else "unavailable")
        print("Checks cover execution prerequisites, not restoration quality or GPU performance.")
    return 0 if report["ready"] else 1


def _profile(argv):
    from .runtime import profile_video
    from neural.video_pipeline import Config, METHODS, NEURAL_METHODS
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument("--preset", type=Path)
    selected, _ = preset_parser.parse_known_args(argv)
    defaults = {}
    if selected.preset:
        preset = json.loads(selected.preset.read_text(encoding="utf-8"))
        fields = {"method", "device", "precision", "tile", "halo", "radius", "vram_budget_gib"}
        if not isinstance(preset, dict) or preset.get("schema_version") != 1:
            raise ValueError("unsupported profile preset")
        defaults = {key: value for key, value in preset.items() if key in fields}
        for key in ("tile", "radius", "halo"):
            if key in defaults and defaults[key] is not None and type(defaults[key]) is not int:
                raise ValueError(f"preset {key} must be an integer")
        for key, choices in {"method": METHODS,
                             "device": ("cpu", "cuda"), "precision": ("fp32", "fp16")}.items():
            if key in defaults and defaults[key] not in choices:
                raise ValueError(f"unsupported preset {key}")
        if "vram_budget_gib" in defaults and type(defaults["vram_budget_gib"]) not in (int, float):
            raise ValueError("preset VRAM budget must be numeric")
    parser = argparse.ArgumentParser(prog="cinemarestore profile", description="Measure one complete video restoration run")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile-report", type=Path)
    parser.add_argument("--preset", type=Path, help="JSON preset; explicit options take precedence")
    parser.add_argument("--method", choices=METHODS, default="bicubic")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--allow-unvalidated", action="store_true", help="opt into experimental refiner-x2")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--halo", type=int)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--audio", choices=("first", "all", "none"), default="first")
    parser.add_argument("--fps", help="output CFR, e.g. 24000/1001; default source average rate")
    parser.add_argument("--vram-budget-gib", type=float, default=32.)
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    import cv2
    cv2.setNumThreads(1)
    context = json.loads(args.context.read_text(encoding="utf-8")) if args.context else None
    fusion_tile = max(1, args.tile) if args.method in NEURAL_METHODS else args.tile
    result = profile_video(args.input, args.output, profile_path=args.profile_report,
                           vram_budget_gib=args.vram_budget_gib, method=args.method,
                           device=args.device, weights=args.weights, precision=args.precision,
                           tile=args.tile, halo=args.halo, crf=args.crf,
                           config=Config(radius=args.radius, tile=fusion_tile), context=context,
                           audio=args.audio, fps=args.fps, allow_unvalidated=args.allow_unvalidated)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 3 if result["allocator_budget_passed"] is False else 0


def _models(argv):
    from dataclasses import asdict
    from neural.model_registry import MODELS
    parser = argparse.ArgumentParser(prog="cinemarestore models", description="Show registered model hashes and provenance without downloading")
    parser.parse_args(argv)
    print(json.dumps({key: asdict(value) for key, value in MODELS.items()}, indent=2))
    return 0


def _fetch_model(argv):
    from neural.model_registry import MODELS, fetch_model
    parser = argparse.ArgumentParser(prog="cinemarestore fetch-model", description="Explicitly fetch one registered model and verify its pinned checksum")
    parser.add_argument("model", choices=tuple(MODELS))
    parser.add_argument("--directory", type=Path, default=Path("models"))
    args = parser.parse_args(argv)
    receipt = fetch_model(args.model, args.directory)
    print(json.dumps(receipt, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="cinemarestore", description="Measured video restoration tools")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("command", nargs="?", choices=("restore", "doctor", "profile", "models", "fetch-model", "train-refiner"),
                        help="use COMMAND --help for its options")
    try:
        if argv and argv[0] == "train-refiner":
            try:
                from .refiner_train import main as train_main
            except ImportError as error:
                raise RuntimeError("Training requires the optional PyTorch dependency") from error
            train_main(argv[1:])
            return 0
        if argv and argv[0] == "restore":
            from restore_video import main as restore_main
            result = restore_main(argv[1:])
            return result if isinstance(result, int) else 0
        if argv and argv[0] == "doctor":
            return _doctor(argv[1:])
        if argv and argv[0] == "profile":
            return _profile(argv[1:])
        if argv and argv[0] == "models":
            return _models(argv[1:])
        if argv and argv[0] == "fetch-model":
            return _fetch_model(argv[1:])
        parser.parse_args(argv)
        parser.print_help()
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f"cinemarestore: {error}", file=sys.stderr)
        return 2
