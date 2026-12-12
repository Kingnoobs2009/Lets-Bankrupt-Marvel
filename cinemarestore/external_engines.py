"""Opt-in external video restoration engines (no bundled model weights)."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from .media_contract import inspect_video, restore_audio


def run(cmd, *, cwd=None):
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def dimensions(path):
    video = inspect_video(path)
    return video.width, video.height


def build_command(
    engine,
    input_path,
    raw_output,
    python,
    upstream,
    *,
    checkpoint=None,
    preset="base",
    batch_size=9,
    temporal_compression=2,
    fps=24,
    padded_size=None,
):
    """Construct documented upstream CLI. All arguments passed as an argv array."""
    py = str(Path(python).absolute())
    inp = str(Path(input_path).resolve())
    out = str(Path(raw_output).resolve())
    root = Path(upstream).resolve()
    if engine == "seedvr2":
        # Standalone CLI (third-party), not the original ByteDance torchrun entrypoint.
        return [
            py,
            str(root / "inference_cli.py"),
            inp,
            "--resolution",
            "720",
            "--batch_size",
            str(batch_size),
            "--temporal_overlap",
            "3",
            "--video_backend",
            "ffmpeg",
            "--output",
            out,
        ]
    if engine == "flashvsr_plus":
        w, h = padded_size or dimensions(input_path)
        # Caller first pads source to a multiple of 128; 2x target is also 128-divisible.
        if w % 128 or h % 128:
            raise ValueError("FlashVSR+ input must be padded to multiples of 128")
        return [
            py,
            "-m",
            "inference.run_stream",
            "--input",
            inp,
            "--output",
            out,
            "--mode",
            preset,
            "--height",
            str(h * 2),
            "--width",
            str(w * 2),
            "--temporal-compression",
            str(temporal_compression),
            "--decode-every",
            "28",
        ]
    if engine == "realbasicvsr":
        if not checkpoint:
            raise ValueError("RealBasicVSR checkpoint required")
        return [
            py,
            str(root / "inference_realbasicvsr.py"),
            str(root / "configs/realbasicvsr_x4.py"),
            str(Path(checkpoint).resolve()),
            inp,
            out,
            "--max-seq-len",
            "30",
            "--fps",
            str(fps),
        ]
    raise ValueError("Unknown engine " + engine)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["seedvr2", "flashvsr_plus", "realbasicvsr"])
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--python", required=True)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--preset", choices=["base", "turbo", "v1"], default="base")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--batch-size", type=int, default=9)
    args = p.parse_args(argv)
    if not args.input.is_file():
        p.error("Input does not exist")
    if not args.upstream.is_dir():
        p.error("Upstream directory does not exist")
    if args.output.exists() or args.output.is_symlink():
        p.error("Output already exists (no overwrite)")
    if args.output.suffix.lower() != ".mp4":
        p.error("Output must be .mp4")
    if args.batch_size < 1:
        p.error("batch size must be positive")
    original = inspect_video(args.input)
    w, h = original.width, original.height
    if w % 2 or h % 2:
        p.error("Video dimensions must be even")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cinema-", dir=args.output.parent) as td:
        tmp = Path(td)
        source = args.input
        padded_size = None
        filters = []
        if args.engine == "flashvsr_plus":
            # Use even pad offsets because YUV 4:2:0 rounds odd offsets down.
            pw, ph = (-w) % 128, (-h) % 128
            left, top = 2 * (pw // 4), 2 * (ph // 4)
            padded_size = (w + pw, h + ph)
            source = tmp / "padded.mp4"
            if not args.dry_run:
                run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        args.input,
                        "-vf",
                        f"pad={w + pw}:{h + ph}:{left}:{top}:black",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-crf",
                        "0",
                        "-preset",
                        "ultrafast",
                        source,
                    ]
                )
            filters = [f"crop={w * 2}:{h * 2}:{left * 2}:{top * 2}"]
        elif args.engine == "realbasicvsr":
            filters = [f"scale={w * 2}:{h * 2}:flags=lanczos"]
        raw = tmp / "restored.mp4"
        cmd = build_command(
            args.engine,
            source,
            raw,
            args.python,
            args.upstream,
            checkpoint=args.checkpoint,
            preset=args.preset,
            batch_size=args.batch_size,
            fps=float(original.fps),
            padded_size=padded_size,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "engine": args.engine,
                        "command": cmd,
                        "target": [w * 2, h * 2],
                        "note": "No execution; third-party environments and weights are required",
                    },
                    indent=2,
                )
            )
            return
        run(cmd, cwd=args.upstream if args.engine == "flashvsr_plus" else None)
        if not raw.is_file():
            raise RuntimeError("Engine did not produce expected video")
        rendered = inspect_video(raw)
        if (rendered.frames, rendered.fps) != (original.frames, original.fps):
            raise ValueError("Upstream engine changed timing or frame count")
        if padded_size and (rendered.width, rendered.height) != tuple(
            2 * n for n in padded_size
        ):
            raise ValueError("Unexpected FlashVSR+ output dimensions before crop")
        final = tmp / "final.mp4"
        silent = tmp / "silent.mp4"
        filters.append("setsar=1")
        run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                raw,
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                ",".join(filters),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-preset",
                "medium",
                silent,
            ]
        )
        restore_audio(args.input, original, silent, final)
        args.output.hardlink_to(final)
        print(
            json.dumps(
                {"output": str(args.output), "engine": args.engine, "validated": True}
            )
        )


if __name__ == "__main__":
    main()
