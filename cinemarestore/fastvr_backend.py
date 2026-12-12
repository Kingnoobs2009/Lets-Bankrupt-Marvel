"""Experimental, opt-in 2x FastVR adapter for an isolated CUDA environment."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from .media_contract import inspect_video, restore_audio


def _render(source, directory, args):
    # Resolving the interpreter symlink can silently exit a virtual environment.
    command = [
        str(args.python.absolute()),
        "-m",
        "fastvr.infer",
        "--ckpt_path",
        str(args.checkpoint.resolve()),
        "--input",
        str(source),
        "--output_dir",
        str(directory),
        "--upscale",
        "2",
        "--target_short_edge",
        "720",
        "--streaming",
        "--enable_denoise_tiling",
        "--low_memory",
        args.low_memory,
        "--save_formats",
        "mp4",
    ]
    subprocess.run(command, check=True)
    outputs = [p for p in directory.rglob("*.mp4") if p.is_file()]
    if len(outputs) != 1 or not outputs[0].resolve().is_relative_to(
        directory.resolve()
    ):
        raise RuntimeError(
            "Expected exactly one FastVR output inside its work directory"
        )
    return outputs[0]


def main(argv=None):
    """Accept an argument list from the adaptive scene controller or the shell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--python", required=True, type=Path, help="FastVR environment interpreter"
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--low-memory", choices=["auto", "on", "off"], default="on")
    args = parser.parse_args(argv)
    source = args.input.resolve()
    target = args.output.absolute()
    if (
        not source.is_file()
        or target.exists()
        or target.is_symlink()
        or target.suffix.lower() != ".mp4"
    ):
        parser.error("Input must exist and output must be a new MP4")
    if not args.checkpoint.is_dir() or not args.python.is_file():
        parser.error("FastVR interpreter and checkpoint directory must exist")

    original = inspect_video(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fastvr-", dir=target.parent) as tmp:
        work = Path(tmp)
        renders = work / "renders"
        renders.mkdir()
        candidate = _render(source, renders, args)
        final = work / "final.mp4"
        restore_audio(source, original, candidate, final)
        # Exclusive publication also protects files created during inference.
        target.hardlink_to(final)


if __name__ == "__main__":
    main()
