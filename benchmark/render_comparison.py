"""Render a silent, explicitly labeled viewing comparison from fixed outputs.

Every panel is the same 640x360 center crop of a 1280x720 output at 1:1 pixels.
No panel resize, frame interpolation or crop-dependent quality score is used.
The viewing copy plays source 24 fps frames at 6 fps (0.25x speed).
"""
import argparse
from contextlib import ExitStack, closing
from fractions import Fraction
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.evaluate_video import assert_contract, probe_video, raw_frames, timestamps, timestamp_tolerances
from benchmark.prepare_validation import ATTRIBUTION, CLIPS, FRAME_COUNT, LICENSE_URL, SOURCE_URL


WIDTH, HEIGHT = 1280, 960
SOURCE_FPS, VIEW_FPS = 24, 6
CROP = (320, 180, 640, 360)
PANEL_ROLES = ("reference", "bicubic", "fsrcnn-x2", "realesrgan-x2plus")
PANEL_LABELS = ("REFERENCE | decoded compressed source", "BICUBIC | conservative baseline",
                "FSRCNN x2 | pretrained spatial model", "REAL-ESRGAN x2+ | pretrained spatial model")
# The canvas is RGB; values below are RGB, not OpenCV image-file BGR order.
BACKGROUND = (15, 20, 29)
SURFACE = (28, 35, 46)
TEXT = (235, 239, 244)
MUTED = (171, 183, 199)
ACCENT = (112, 218, 228)


def text_line(canvas, text, x, y, *, scale=.7, color=TEXT, thickness=1, max_width=1180):
    """Fit readable ASCII labels without changing any video-panel pixels."""
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > max_width:
        scale -= .025
        if scale < .35:
            raise ValueError("a label is too long to render legibly")
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def card(title, lines):
    canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    canvas[:] = BACKGROUND
    cv2.rectangle(canvas, (54, 60), (1226, 66), ACCENT, -1)
    text_line(canvas, title, 54, 130, scale=1.1, thickness=2, max_width=1170)
    y = 205
    for line in lines:
        if not line:
            y += 24
            continue
        text_line(canvas, line, 54, y, scale=.72, color=MUTED, max_width=1170)
        y += 55
    if y > HEIGHT - 25:
        raise ValueError("credit card has too many lines")
    return canvas


def intro_card(clips):
    count = len(clips)
    return card("CinemaRestore | Fixed-crop comparison", [
        f"Tears of Steel (2012): {count} short excerpt(s), {count * FRAME_COUNT} source frames, one film.",
        "Real live-action/VFX content with controlled area downsampling.",
        "Reference: compressed 1280x534 release, padded to a 1280x720 canvas.",
        "Observation: 640x360. Every restored output: 1280x720.",
        "Each panel shows the same 640x360 center crop at 1:1 output pixels.",
        "Playback: 0.25x speed (24 fps source shown at 6 fps). No interpolation.",
        "Silent H.264 viewing copy. Cropped views are not quantitative measurements.",
        "This is a limited control, not full cinema restoration or a general quality win.",
        "",
        "Reference | Bicubic", "FSRCNN x2 | Real-ESRGAN x2+",
    ])


def credit_card(clips):
    return card("Source, license and modifications", [
        "Tears of Steel (2012) - (CC) Blender Foundation | mango.blender.org",
        "Director and writer: Ian Hubert. No endorsement by the filmmakers.",
        "Film license: Creative Commons Attribution 3.0 Unported",
        LICENSE_URL,
        "Official compressed source:",
        SOURCE_URL,
        "Changes: short extracts, letterbox, area downsample, model reconstruction,",
        "center crop, slowed playback and silent H.264 viewing encode.",
        f"Scope: one film, {len(clips)} short excerpt(s), {len(clips) * FRAME_COUNT} original frames.",
        "Full project and original filmmaker credits: https://mango.blender.org/about/",
        "Metrics use the active-frame ROI, not these display crops.",
    ])


def comparison_frame(images, clip_id, start_seconds, index, clip_number, clip_count):
    if len(images) != 4:
        raise ValueError("four panel images are required")
    canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    canvas[:] = BACKGROUND
    text_line(canvas, "CinemaRestore | Fixed-crop comparison", 20, 32, scale=.86, thickness=2)
    source_time = start_seconds + index / SOURCE_FPS
    minute = int(source_time // 60)
    seconds = source_time - minute * 60
    line = (f"One source film | excerpt {clip_number}/{clip_count}: {clip_id} | "
            f"source {minute:02d}:{seconds:06.3f} | frame {index + 1:02d}/{FRAME_COUNT} | 0.25x playback")
    text_line(canvas, line, 20, 61, scale=.56, color=MUTED, max_width=1240)
    x, y, width, height = CROP
    for panel, (image, label) in enumerate(zip(images, PANEL_LABELS)):
        if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
            raise ValueError("comparison inputs must be uint8 RGB 1280x720")
        left, top = (panel % 2) * 640, 80 + (panel // 2) * 400
        canvas[top:top + 40, left:left + 640] = SURFACE
        text_line(canvas, label, left + 14, top + 27, scale=.59,
                  color=ACCENT if panel == 0 else TEXT, max_width=612)
        # Direct array copy: every displayed sample remains at 1:1 scale.
        # Titles, lines and scores are never drawn over source-image pixels.
        canvas[top + 40:top + 400, left:left + 640] = image[y:y + height, x:x + width]
    text_line(canvas, "Same center crop: x=320, y=180, 640x360; 1:1 output pixels in every panel.",
              20, 911, scale=.62, color=MUTED, max_width=1240)
    text_line(canvas, "Viewing copy only. Evaluation uses the active-frame ROI, not these crops. No audio.",
              20, 941, scale=.58, color=MUTED, max_width=1240)
    return canvas


def aligned_four_frames(paths, metadata):
    """Use native frames/clocks; refuse a dropped or shifted comparison panel."""
    reference = metadata["reference"]
    allowances = {}
    for role in PANEL_ROLES[1:]:
        pair = {"reference": reference, "baseline": reference, "candidate": metadata[role]}
        assert_contract(pair)
        allowances[role] = timestamp_tolerances(pair)["candidate"]
    missing = object()
    origins = None
    with ExitStack() as stack:
        readers = [stack.enter_context(closing(raw_frames(paths[role], metadata[role]))) for role in PANEL_ROLES]
        clocks = [stack.enter_context(closing(timestamps(paths[role]))) for role in PANEL_ROLES]
        for index, values in enumerate(zip_longest(*readers, *clocks, fillvalue=missing)):
            if any(value is missing for value in values):
                raise ValueError(f"comparison frame/timestamp counts differ at frame {index}")
            images, times = values[:4], values[4:]
            if origins is None:
                origins = times
            relative = [stamp - start for stamp, start in zip(times, origins)]
            if any(abs(relative[i] - relative[0]) > allowances[role]
                   for i, role in enumerate(PANEL_ROLES[1:], start=1)):
                raise ValueError(f"comparison panel timelines differ at frame {index}")
            yield images


def render(folder, output, *, clip_ids=None, poster=None, intro_seconds=2, credits_seconds=6):
    folder, output = Path(folder).resolve(), Path(output).resolve()
    poster = Path(poster).resolve() if poster else None
    if output.suffix.lower() != ".mp4":
        raise ValueError("viewing output must be .mp4")
    if poster and poster.suffix.lower() != ".png":
        raise ValueError("optional QA poster must be .png")
    if output.exists() or (poster and poster.exists()):
        raise FileExistsError("viewing output or QA poster exists; choose fresh names")
    if type(intro_seconds) is not int or type(credits_seconds) is not int or min(intro_seconds, credits_seconds) < 1:
        raise ValueError("intro and credit durations must be positive integer seconds")
    requested = [item[0] for item in CLIPS] if clip_ids is None else list(clip_ids)
    if not requested or len(requested) != len(set(requested)) or set(requested) - {item[0] for item in CLIPS}:
        raise ValueError("clips must be unique known fixture IDs")
    selected = [next(item for item in CLIPS if item[0] == name) for name in requested]
    inputs = []
    # Preflight every requested file before starting any encoder or publishing
    # output. Incomplete model runs cannot silently become missing panels.
    for clip_id, start, _ in selected:
        paths = {role: folder / f"{clip_id}-{role}.mkv" for role in PANEL_ROLES}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"comparison input is not ready: {path.name}")
            if path == output or path == poster:
                raise ValueError("comparison outputs must not replace source files")
        metadata = {role: probe_video(path) for role, path in paths.items()}
        if any((item["width"], item["height"], item["fps"]) != (1280, 720, "24") for item in metadata.values()):
            raise ValueError("fixture comparisons require 1280x720 outputs at 24 fps")
        inputs.append((clip_id, start, paths, metadata))
    output.parent.mkdir(parents=True, exist_ok=True)
    if poster:
        poster.parent.mkdir(parents=True, exist_ok=True)
    description = (
        f"One film, {len(selected)} short excerpts, {len(selected) * FRAME_COUNT} original source frames. "
        "Controlled 2x area downsampling of the compressed 1280x534 live-action/VFX release. "
        "1280x720 reference/output canvases; identical center crop x=320,y=180,w=640,h=360 shown at1:1 pixels. "
        "24fps source played at6fps (0.25x), no interpolation, no audio. "
        "Changes: extracts, letterbox, downsampling, model reconstruction, crops, slowed playback and H.264 viewing encode. "
        "Not full cinema restoration; no crop quality scores; no filmmaker endorsement."
    )
    tags = {"title": "CinemaRestore - Tears of Steel fixed-crop comparison", "artist": ATTRIBUTION,
            "copyright": "Tears of Steel (2012): (CC) Blender Foundation | mango.blender.org",
            "license": "CC BY 3.0", "license_url": LICENSE_URL, "source_url": SOURCE_URL,
            "description": description, "comment": "Source and full filmmaker credits: https://mango.blender.org/about/"}
    with tempfile.TemporaryDirectory(prefix=".comparison-", dir=output.parent) as temp:
        temp = Path(temp)
        video, poster_file = temp / "comparison.mp4", temp / "poster.png"
        command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{WIDTH}x{HEIGHT}", "-r", str(VIEW_FPS), "-i", "pipe:0", "-an",
                   "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-threads", "2",
                   "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-color_range", "tv", "-movflags", "+faststart+use_metadata_tags"]
        for key, value in tags.items():
            command += ["-metadata", f"{key}={value}"]
        command += [str(video)]
        count = 0
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                opening = intro_card(selected)
                for _ in range(intro_seconds * VIEW_FPS):
                    process.stdin.write(opening.tobytes())
                    count += 1
                for clip_number, (clip_id, start, paths, metadata) in enumerate(inputs, start=1):
                    frames_seen = 0
                    with closing(aligned_four_frames(paths, metadata)) as frames:
                        for index, images in enumerate(frames):
                            if index >= FRAME_COUNT:
                                raise ValueError(f"{clip_id} contains more than {FRAME_COUNT} frames")
                            frame = comparison_frame(images, clip_id, start, index, clip_number, len(selected))
                            process.stdin.write(frame.tobytes())
                            count += 1
                            frames_seen += 1
                            if poster and clip_number == 1 and index == 0:
                                if not cv2.imwrite(str(poster_file), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                                    raise RuntimeError("could not write QA poster")
                    if frames_seen != FRAME_COUNT:
                        raise ValueError(f"{clip_id} contains {frames_seen} frames; expected {FRAME_COUNT}")
                closing_card = credit_card(selected)
                for _ in range(credits_seconds * VIEW_FPS):
                    process.stdin.write(closing_card.tobytes())
                    count += 1
                process.stdin.close()
                if process.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors="replace"))
            finally:
                if not process.stdin.closed:
                    process.stdin.close()
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        check = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(video)
        ], text=True))
        streams = check["streams"]
        if len(streams) != 1 or streams[0].get("codec_type") != "video":
            raise RuntimeError("viewing copy unexpectedly contains non-video streams")
        stream = streams[0]
        if (stream["width"], stream["height"], Fraction(stream["avg_frame_rate"]), int(stream["nb_read_frames"])) != (
                WIDTH, HEIGHT, Fraction(VIEW_FPS), count):
            raise RuntimeError("viewing-copy dimensions/rate/frame count failed verification")
        saved_tags = check["format"].get("tags", {})
        if any(saved_tags.get(key) != value for key, value in tags.items()):
            raise RuntimeError("source/attribution metadata failed verification")
        published = []
        try:
            if poster:
                # The poster may be in a different directory/filesystem. Copy
                # exclusively; never replace any existing file.
                with poster.open("xb") as handle:
                    published.append(poster)
                    handle.write(poster_file.read_bytes())
            os.link(video, output)
            published.append(output)
        except BaseException:
            for path in published:
                path.unlink()
            raise
    return {"output": str(output), "width": WIDTH, "height": HEIGHT, "fps": VIEW_FPS,
            "frames": count, "duration_seconds": count / VIEW_FPS, "source_frames": len(selected) * FRAME_COUNT,
            "clips": requested, "source_groups": 1, "crop": list(CROP), "playback_speed": .25,
            "interpolation": False, "audio": False, "crf": 14,
            "poster": str(poster) if poster else None, "viewing_only": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/validation-tos"))
    parser.add_argument("--clips", nargs="+", choices=[item[0] for item in CLIPS], help="explicit subset for internal QA")
    parser.add_argument("--poster", type=Path, help="optional single PNG for internal layout QA")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    print(json.dumps(render(args.data_dir, args.output, clip_ids=args.clips, poster=args.poster), indent=2))


if __name__ == "__main__":
    main()
