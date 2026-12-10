"""Prepare small paired controls from the official Tears of Steel movie.

This is controlled area downsampling of a compressed live-action/VFX release,
not a recorded cinema screen, a pristine camera master or independent films.
Remote acquisition requires --download and uses HTTP seeking, never a full-file
download. Source size is checked before invoking FFmpeg.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.evaluate_video import probe_video, raw_frames, sha256


SOURCE_URL = "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov"
SOURCE_GROUP = "blender-tears-of-steel-2012"
LICENSE_URL = "https://creativecommons.org/licenses/by/3.0/"
LICENSE_EVIDENCE = "https://mango.blender.org/about/"
ATTRIBUTION = "Tears of Steel (2012) — (CC) Blender Foundation | mango.blender.org; directed by Ian Hubert"
CLIPS = (("tos-060", 60, "scientist close-up, bright practical props"),
         ("tos-195", 195, "three-person interior, hand and body motion"),
         ("tos-345", 345, "face and optical device close-up, fine edges"))
FRAME_COUNT = 16
COLOR_OPTIONS = ["-colorspace", "rgb", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "pc"]


def acquire_source_metadata(source, download):
    remote = source.startswith("https://")
    if source.startswith("http://"):
        raise ValueError("use HTTPS for a remote source")
    if remote:
        if not download:
            raise ValueError("remote preparation requires explicit --download")
        if source != SOURCE_URL:
            raise ValueError("this attributed fixture supports only the official source URL or its local copy")
        request = urllib.request.Request(source, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            size = int(response.headers.get("Content-Length", 0))
            if not 0 < size <= 400_000_000:
                raise ValueError("official source must have a known size at most 400 MB")
            if response.headers.get("Accept-Ranges") != "bytes":
                raise ValueError("source must support bounded HTTP byte seeking")
            source_meta = {"url": source, "size_bytes": size, "etag": response.headers.get("ETag"),
                           "last_modified": response.headers.get("Last-Modified"),
                           "full_source_sha256": None,
                           "hash_note": "full file was not downloaded; ETag is server metadata, not a content hash"}
    else:
        path = Path(source).resolve()
        if not path.is_file() or path.stat().st_size > 400_000_000:
            raise ValueError("local official source must exist and be at most 400 MB")
        source_meta = {"url": SOURCE_URL, "size_bytes": path.stat().st_size,
                       "full_source_sha256": sha256(path), "hash_note": "local source file hashed in full"}
        source = str(path)
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                             "-of", "json", source], check=True, capture_output=True, text=True, timeout=90)
    stream = json.loads(result.stdout)["streams"][0]
    if (stream.get("width"), stream.get("height"), stream.get("avg_frame_rate")) != (1280, 534, "24/1"):
        raise ValueError("expected official 1280x534, 24 fps release; do not silently resize a different source")
    source_meta["video"] = {key: stream.get(key) for key in (
        "codec_name", "width", "height", "avg_frame_rate", "pix_fmt", "nb_frames", "duration",
        "color_space", "color_primaries", "color_transfer", "color_range")}
    return source, source_meta


def run_ffmpeg(command):
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)


def verify_video(path, dimensions):
    metadata = probe_video(path)
    if [metadata["width"], metadata["height"]] != dimensions or metadata["fps"] != "24":
        raise ValueError(f"incorrect output contract: {path.name}")
    count = 0
    decoded_hash = hashlib.sha256()
    with closing(raw_frames(path, metadata)) as frames:
        for frame in frames:
            decoded_hash.update(frame.tobytes())
            count += 1
    if count != FRAME_COUNT:
        raise ValueError(f"expected {FRAME_COUNT} frames in {path.name}, decoded {count}")
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path),
            "decoded_rgb24_sha256": decoded_hash.hexdigest(), "frames": count, "metadata": metadata}


def prepare(folder, *, source=SOURCE_URL, download=False, reuse=False, report=None):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    report_path = Path(report).resolve() if report else folder / "provenance.json"
    if report_path.exists():
        raise FileExistsError("provenance report exists; choose a fresh report or directory")
    source, source_meta = acquire_source_metadata(source, download)
    clips = []
    for clip_id, start, description in CLIPS:
        reference = folder / f"{clip_id}-reference.mkv"
        low = folder / f"{clip_id}-input.mkv"
        extraction = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-i", source,
                      "-map", "0:v:0", "-frames:v", str(FRAME_COUNT), "-an",
                      "-vf", "pad=1280:720:0:93:black,format=bgr0", "-c:v", "ffv1", "-level", "3",
                      "-threads", "2", *COLOR_OPTIONS, str(reference)]
        degradation = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(reference), "-map", "0:v:0", "-an",
                       "-vf", "scale=640:360:flags=area,format=bgr0", "-c:v", "ffv1", "-level", "3",
                       "-threads", "2", *COLOR_OPTIONS, str(low)]
        for path, command in ((reference, extraction), (low, degradation)):
            if path.exists():
                if not reuse:
                    raise FileExistsError(f"{path.name} exists; --reuse validates existing media")
            else:
                run_ffmpeg(command)
        commands = {"reference": extraction, "input": degradation}
        for command in commands.values():
            for index, value in enumerate(command):
                if value.startswith(str(Path.cwd()) + os.sep):
                    command[index] = str(Path(value).relative_to(Path.cwd()))
        clips.append({"id": clip_id, "group": SOURCE_GROUP, "scope": "real", "description": description,
                      "source_start_seconds": start, "source_start_frame": start * 24,
                      "frames": FRAME_COUNT, "cuts": [], "roi": [0, 93, 1280, 534],
                      "reference": verify_video(reference, [1280, 720]),
                      "input": verify_video(low, [640, 360]),
                      "commands": commands})
        print(f"Prepared {clip_id}: {FRAME_COUNT} frames, active 1280x534, LR 640x360", flush=True)
    provenance = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_meta, "attribution": ATTRIBUTION, "license": "CC-BY-3.0",
        "license_url": LICENSE_URL, "license_evidence": LICENSE_EVIDENCE,
        "rights_note": "video-only excerpts; adjacent official copyright.txt applies specifically to the separate soundtrack, which is not used",
        "changes": "16-frame extracts; 93-pixel black bars above/below; decoded 8-bit RGB FFV1 reference; 2x area-downsampled LR; no audio",
        "scope": "controlled downsampling of compressed live-action/VFX movie footage",
        "independent_source_groups": 1,
        "source_reference_note": "the compressed 1280x534 release is the decoded reference, not a pristine camera master or native 720-line image",
        "selection_note": "clip times fixed before model scores; no inference parameters selected from these reference frames",
        "color_note": "source lacks explicit color tags; FFmpeg default decode is frozen as reference. Encoder requests RGB/full range and BT.709; actual written tags are recorded per file, including missing tags",
        "degradation": {"method": "FFmpeg area downsample", "factor": 2, "added_noise": False, "added_blur": False},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                     "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]},
        "clips": clips,
        "limitations": ["one film is one source group, even though three distinct shots are present",
                        "48 short frames do not establish long-sequence stability or physical screen-capture restoration",
                        "synthetic downsampling of real footage is not an independent natural-degradation benchmark",
                        "film may occur in upstream model training; training-set independence is not established",
                        "letterbox pixels must be excluded from quality scoring using the recorded ROI",
                        "no full remote source hash is available when only excerpts were fetched"],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    for method in ("fsrcnn-x2", "realesrgan-x2plus", "scene-fusion"):
        manifest_path = folder / f"evaluate-{method}.json"
        if manifest_path.exists():
            raise FileExistsError(f"{manifest_path.name} exists")
        manifest = {"schema_version": 1, "split": "validation", "selection_frozen": True,
                    "provenance": os.path.relpath(report_path, folder),
                    "scope_note": provenance["scope"],
                    "clips": [{"id": item["id"], "group": SOURCE_GROUP, "scope": "real",
                               "reference": item["reference"]["path"],
                               "baseline": f"{item['id']}-bicubic.mkv", "candidate": f"{item['id']}-{method}.mkv",
                               "cuts": [], "roi": item["roi"]} for item in clips]}
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", default=SOURCE_URL, help="official URL or a downloaded local copy")
    parser.add_argument("--download", action="store_true", help="allow explicit official-source HTTP seeking")
    parser.add_argument("--reuse", action="store_true", help="validate existing fixtures instead of overwriting")
    parser.add_argument("--report", type=Path, help="fresh provenance report path; default FOLDER/provenance.json")
    args = parser.parse_args(argv)
    prepare(args.folder, source=args.source, download=args.download, reuse=args.reuse, report=args.report)


if __name__ == "__main__":
    main()
