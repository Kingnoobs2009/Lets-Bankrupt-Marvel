"""Reproduce the silent, fixed Sintel validation fixture, without a model.

Download NAME from MIRROR and unzip its single MKV separately. From the project
root use python -m benchmark.prepare_sintel data/sintel --source PATH_TO_MKV
or --verify reports/sintel-provenance.json against an existing fixture.
"""

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from benchmark.evaluate_video import probe_video, raw_frames, sha256, timestamps

NAME = "Sintel.2010.720p.mkv.zip"
MIRROR = "https://ftp.nluug.nl/pub/graphics/blender/demo/movies/" + NAME
GROUP = "blender-sintel-2010"
COUNT = 16


def describe(path, width, height):
    info = probe_video(path)
    if (info["width"], info["height"], info["fps"]) != (width, height, "24"):
        raise ValueError(f"Unexpected dimensions or frame rate for {path.name}")
    pts = list(timestamps(path))
    if len(pts) != COUNT or any(
        abs(t - Fraction(i, 24)) > Fraction(1, 1000) for i, t in enumerate(pts)
    ):
        raise ValueError(f"Unexpected frame times for {path.name}")
    digest = hashlib.sha256()
    count = 0
    for frame in raw_frames(path, info):
        digest.update(frame.tobytes())
        count += 1
    if count != COUNT:
        raise ValueError(f"Unexpected decoded frame count for {path.name}")
    return {
        "path": path.name,
        "frames": count,
        "sha256": sha256(path),
        "decoded_rgb24_sha256": digest.hexdigest(),
        "metadata": info,
    }


MOVIE_HASH = "60cff51761641626e82eeb4e1c248c471375b2536bb1089f49825b7fb58d8723"
ZIP_HASH = "4f013b146ec6480813b1a515bfb96a2ae3e350644e4338373b8365a06a024b84"
CLIPS = (
    (121, "Low-light interior with firelit hands and curved horns"),
    (310, "Two fast flying figures against sunlit clouds"),
    (540, "Facial close-up with head turning and blinking in shadow"),
)
ROI = [0, 88, 1280, 544]


def verify(folder, report):
    """Check all six decoded RGB streams against trusted hashes."""
    folder = Path(folder)
    data = json.loads(Path(report).read_text(encoding="utf-8"))
    if data["source"]["full_source_sha256"] != MOVIE_HASH:
        raise ValueError("Unexpected source")
    for item, (start, _) in zip(data["clips"], CLIPS, strict=True):
        key = f"sintel-{start}"
        if (
            item["id"] != key
            or item["group"] != GROUP
            or item["source_start_frame"] != start * 24
            or item["roi"] != ROI
        ):
            raise ValueError("Unexpected interval or group")
        for role, w, h in (("reference", 1280, 720), ("input", 640, 360)):
            path = folder / f"{key}-{role}.mkv"
            actual = describe(path, w, h)
            if actual["decoded_rgb24_sha256"] != item[role]["decoded_rgb24_sha256"]:
                raise ValueError(f"Unexpected decoded pixels in {path}")
    return data


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def encode(command):
    result = subprocess.run(command, capture_output=True, check=False, timeout=90)
    if result.returncode or result.stderr.strip():
        raise ValueError(
            result.stderr.decode(errors="replace")[-2000:] or "Media command failed"
        )


def prepare(folder, source):
    source, folder = Path(source), Path(folder)
    if sha256(source) != MOVIE_HASH:
        raise ValueError("Use the exact Blender 720p Sintel MKV release")
    stream = probe_video(source)
    if (stream["width"], stream["height"], stream["fps"]) != (1280, 544, "24"):
        raise ValueError("Unexpected source geometry or frame rate")
    folder.mkdir(parents=True, exist_ok=False)
    clips = []
    for start, description in CLIPS:
        key = f"sintel-{start}"
        high, low = folder / f"{key}-reference.mkv", folder / f"{key}-input.mkv"
        common = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-filter_threads", "1"]
        encoder = [
            "-map",
            "0:v:0",
            "-frames:v",
            str(COUNT),
            "-an",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-threads",
            "2",
            "-colorspace",
            "rgb",
            "-color_range",
            "pc",
            "-fflags",
            "+bitexact",
        ]
        encode(
            common
            + [
                "-ss",
                str(start),
                "-i",
                str(source),
                "-vf",
                "setpts=PTS-STARTPTS,pad=1280:720:0:88:black,format=bgr0",
            ]
            + encoder
            + [str(high)]
        )
        encode(
            common
            + ["-i", str(high), "-vf", "scale=640:360:flags=area,format=bgr0"]
            + encoder
            + [str(low)]
        )
        clips.append(
            {
                "id": key,
                "group": GROUP,
                "scope": "animated film",
                "description": description,
                "source_start_seconds": start,
                "source_start_frame": start * 24,
                "frames": COUNT,
                "cuts": [],
                "roi": ROI,
                "reference": describe(high, 1280, 720),
                "input": describe(low, 640, 360),
            }
        )
        print("Prepared", key, flush=True)
    data = {
        "schema_version": 1,
        "source": {
            "url": MIRROR,
            "canonical_url": "https://download.blender.org/demo/movies/" + NAME,
            "archive_sha256": ZIP_HASH,
            "full_source_sha256": MOVIE_HASH,
            "published_md5": "08d1108e0160b847f894acfdbce82305",
            "published_md5_url": MIRROR[:-4] + ".md5",
            "filename": NAME[:-4],
            "size_bytes": source.stat().st_size,
            "video": stream,
        },
        "attribution": "Sintel © Blender Foundation 2010 | www.sintel.org. Directed by Colin Levy.",
        "license": "CC-BY-3.0",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
        "license_evidence": "Film end card at 00:14:45 states Licensed as Creative Commons Attribution 3.0.",
        "license_corroboration": "https://archive.org/details/Sintel",
        "scope": "One compressed computer-animated film under controlled area downsampling. Exclude letterbox padding from metrics.",
        "selection_note": "Initial start times 120, 310 and 540 seconds. The first interval crossed a cut and moved forward one second to 121 before model access. All 48 selected frames visually checked for cuts.",
        "changes": "Removed audio and subtitles. Padded active 1280x544 picture by 88 black rows on each side vertically to 1280x720. Converted to RGB FFV1 with FFmpeg default decoding and applied 2x area reduction to 640x360.",
        "independent_source_groups": 1,
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "clips": clips,
    }
    write_json(folder / "provenance.json", data)
    manifest = {
        "schema_version": 1,
        "selection_frozen": True,
        "split": "validation",
        "scope_note": data["scope"],
        "provenance": "provenance.json",
        "clips": [
            {
                "id": x["id"],
                "group": GROUP,
                "scope": "synthetic",
                "input": x["input"]["path"],
                "reference": x["reference"]["path"],
                "cuts": [],
                "roi": ROI,
            }
            for x in clips
        ],
    }
    write_json(folder / "manifest.json", manifest)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--source", type=Path)
    opt.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.source:
        prepare(args.folder, args.source)
    else:
        verify(args.folder, args.verify)
        print("Verified 3 clips, 6 decoded pixel hashes")


if __name__ == "__main__":
    main()
