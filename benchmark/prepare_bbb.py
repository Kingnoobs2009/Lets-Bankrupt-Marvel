"""Generate and check three fixed, silent Big Buck Bunny animated controls.

Obtain bbb_sunflower_1080p_30fps_normal.mp4.zip from MIRROR and unzip its single
MP4. Run python -m benchmark.prepare_bbb data/independent --source PATH_TO_MP4.
Check against a saved, trusted reference with --verify PATH_TO_PROVENANCE_JSON
instead of --source. No downloads or checkpoint access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

NAME = "bbb_sunflower_1080p_30fps_normal.mp4.zip"
MIRROR = "https://ftp.nluug.nl/pub/graphics/blender/demo/movies/BBB/" + NAME
ZIP_HASH = "e320fef389ec749117d0c1583945039266a40f25483881c2ff0d33207e62b362"
MOVIE_HASH = "ae51005850b0ff757fe60c3dd7a12d754d3cd2397d87d939b55235e457f97658"
GROUP = "blender-big-buck-bunny-sunflower-2013"
CLIPS = (
    (100, "Character motion against a bright sky and foliage"),
    (235, "Three characters by a tree in detailed grass"),
    (400, "Close-up with fur, eye motion and sky"),
)
COUNT = 16


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(command):
    result = subprocess.run(command, check=False, capture_output=True, timeout=90)
    if result.returncode or result.stderr.strip():
        raise ValueError(
            result.stderr.decode(errors="replace")[-2000:] or "Media command failed"
        )
    return result.stdout


def probe(path):
    return json.loads(
        run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
    )["streams"]


def describe(path, width, height):
    streams = probe(path)
    if len(streams) != 1 or streams[0]["codec_name"] != "ffv1":
        raise ValueError(f"Expected one FFV1 video stream in {path}")
    metadata = streams[0]
    if (metadata["width"], metadata["height"], metadata["avg_frame_rate"]) != (
        width,
        height,
        "30/1",
    ):
        raise ValueError(f"Wrong geometry or rate in {path}")
    pixels = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-frames:v",
            str(COUNT + 1),
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    if len(pixels) != COUNT * width * height * 3:
        raise ValueError(f"Wrong number of frames in {path}")
    return {
        "path": path.name,
        "frames": COUNT,
        "width": width,
        "height": height,
        "fps": 30,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "decoded_rgb24_sha256": hashlib.sha256(pixels).hexdigest(),
    }


def verify(folder, report):
    """Match decoded pixels. Matroska metadata can vary with FFmpeg version."""
    folder = Path(folder)
    data = json.loads(Path(report).read_text(encoding="utf-8"))
    if data["source"]["full_source_sha256"] != MOVIE_HASH:
        raise ValueError("Unexpected source")
    for item, (start, _) in zip(data["clips"], CLIPS, strict=True):
        key = f"bbb-{start}"
        if (
            item["id"] != key
            or item["group"] != GROUP
            or item["source_start_frame"] != start * 30
        ):
            raise ValueError("Unexpected clip or group")
        for role, w, h in (("reference", 1280, 720), ("input", 640, 360)):
            path = folder / f"{key}-{role}.mkv"
            actual = describe(path, w, h)
            if actual["decoded_rgb24_sha256"] != item[role]["decoded_rgb24_sha256"]:
                raise ValueError(f"Unexpected decoded pixels in {path}")
    return data


def prepare(folder, source):
    source, folder = Path(source), Path(folder)
    if sha256(source) != MOVIE_HASH:
        raise ValueError("Use the exact Sunflower 1080p 30 fps normal MP4")
    stream = next(s for s in probe(source) if s["codec_type"] == "video")
    fields = ("width", "height", "avg_frame_rate", "time_base", "start_pts")
    if tuple(stream[k] for k in fields) != (1920, 1080, "30/1", "1/30000", 2000):
        raise ValueError("Unexpected source format")
    folder.mkdir(parents=True, exist_ok=False)
    clips = []
    for start, description in CLIPS:
        key = f"bbb-{start}"
        high, low = folder / f"{key}-reference.mkv", folder / f"{key}-input.mkv"
        # Video begins two frames after container zero. Address exact source PTS.
        pts = 2000 + start * 30000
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
        run(
            common
            + [
                "-ss",
                str(start - 1),
                "-copyts",
                "-i",
                str(source),
                "-vf",
                f"trim=start_pts={pts},setpts=PTS-STARTPTS,crop=1280:720:320:180,format=bgr0",
            ]
            + encoder
            + [str(high)]
        )
        run(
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
                "source_start_seconds_from_first_video_frame": start,
                "source_start_frame": start * 30,
                "source_start_pts": pts,
                "frames": COUNT,
                "cuts": [],
                "roi": [0, 0, 1280, 720],
                "reference": describe(high, 1280, 720),
                "input": describe(low, 640, 360),
            }
        )
        print("Prepared", key, flush=True)
    data = {
        "schema_version": 1,
        "source": {
            "url": MIRROR,
            "canonical_url": "https://download.blender.org/demo/movies/BBB/" + NAME,
            "archive_sha256": ZIP_HASH,
            "full_source_sha256": MOVIE_HASH,
            "filename": NAME[:-4],
            "size_bytes": source.stat().st_size,
            "video": {
                k: stream[k] for k in fields + ("pix_fmt", "codec_name", "nb_frames")
            },
        },
        "attribution": "Big Buck Bunny © Blender Foundation 2008. Sunflower version changes © Janus B. Kristensen 2013.",
        "license": "CC-BY-3.0",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
        "license_evidence": "https://bbb3d.renderfarming.net/",
        "scope": "One compressed computer-animated film under controlled area downsampling. No live action or physical screen capture.",
        "selection_note": "Intervals fixed before model access or scoring. Each is 16 consecutive frames at 30 fps.",
        "changes": "Removed audio. Center-cropped 1920x1080 to 1280x720 at (320,180), converted to RGB FFV1 with FFmpeg default decoding, then applied 2x area reduction to 640x360.",
        "source_crop_xywh": [320, 180, 1280, 720],
        "independent_source_groups": 1,
        "ffmpeg": run(["ffmpeg", "-version"]).decode().splitlines()[0],
        "clips": clips,
    }
    with (folder / "provenance.json").open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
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
