"""Experimental isolated FastVR backend. Requires a separately installed FastVR CUDA environment."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def probe(path):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-count_frames", "-show_entries",
        "stream=width,height,nb_read_frames,avg_frame_rate",
        "-of", "json", str(path)], text=True))
    return data["streams"][0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--python", required=True, type=Path,
                   help="Python executable in the isolated FastVR environment")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--low-memory", choices=["auto", "on", "off"], default="on")
    args = p.parse_args()
    src, dst = args.input.resolve(), args.output.resolve()
    if not src.is_file() or dst.exists() or dst.suffix.lower() != ".mp4":
        p.error("Input must exist and output must be a new MP4")
    if not args.checkpoint.is_dir():
        p.error("Checkpoint directory must exist")
    original = probe(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp)
        subprocess.run([
            str(args.python.resolve()), "-m", "fastvr.infer",
            "--ckpt_path", str(args.checkpoint.resolve()),
            "--input", str(src), "--output_dir", str(work),
            "--upscale", "2", "--target_short_edge", "720",
            "--streaming", "--enable_denoise_tiling",
            "--low_memory", args.low_memory, "--save_formats", "mp4"
        ], check=True)
        outputs = list(work.rglob("*.mp4"))
        if len(outputs) != 1:
            raise RuntimeError("Expected exactly one FastVR output")
        result = probe(outputs[0])
        for key in ("width", "height"):
            if result[key] != 2 * original[key]:
                raise RuntimeError("Unexpected output dimensions")
        for key in ("nb_read_frames", "avg_frame_rate"):
            if result.get(key) != original.get(key) or not original.get(key):
                raise RuntimeError("Output timing or frame count mismatch")
        # Hard link publishes without overwriting a concurrently created file.
        dst.hardlink_to(outputs[0])


if __name__ == "__main__":
    main()
