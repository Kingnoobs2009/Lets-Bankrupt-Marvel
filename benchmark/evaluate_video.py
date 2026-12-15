"""Evaluate already-rendered, paired videos without exposing HR to inference.

No resize, time resampling, registration or method selection occurs here. A
manifest declares the evaluation split and independent source groups. Reports
are evidence for a quality decision, never automatic research-task completion.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import time
from contextlib import ExitStack, closing
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np

METRICS = ("psnr_db", "ssim", "luma_mae", "rgb_mae", "chroma_mae", "high_frequency_mae",
           "temporal_reference_mae", "motion_compensated_reference_mae")
LUMA = np.array([.299, .587, .114], np.float32)
ROLES = ("reference", "baseline", "candidate")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_manifest(value):
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int
            or value["schema_version"] != 1):
        raise ValueError("manifest schema_version must be 1")
    if value.get("split") not in ("validation", "test"):
        raise ValueError("manifest split must be validation or test")
    if type(value.get("selection_frozen", False)) is not bool:
        raise ValueError("selection_frozen must be a boolean")
    clips = value.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("manifest needs a nonempty clips list")
    seen = set()
    group_scopes = {}
    for clip in clips:
        if not isinstance(clip, dict):
            raise ValueError("each clip must be an object")
        for field in ("id", "group", *ROLES):
            if not isinstance(clip.get(field), str) or not clip[field].strip():
                raise ValueError(f"each clip needs nonempty {field}")
        if clip["id"] in seen:
            raise ValueError("clip IDs must be unique")
        seen.add(clip["id"])
        if clip.get("scope") not in ("real", "synthetic"):
            raise ValueError("each clip must explicitly declare real or synthetic scope")
        group = clip["group"]
        if group in group_scopes and group_scopes[group] != clip["scope"]:
            raise ValueError("one independent group cannot mix real and synthetic scope")
        group_scopes[group] = clip["scope"]
        validate_cuts(clip.get("cuts", []))
        validate_roi(clip.get("roi"))
    # Optional declarations can catch known leakage, but cannot prove that a
    # caller disclosed every source used for training or hyperparameter choice.
    for field in ("training_groups", "selection_groups"):
        groups = value.get(field, [])
        if not isinstance(groups, list) or any(not isinstance(g, str) or not g for g in groups):
            raise ValueError(f"{field} must be a list of source-group strings")
    evaluated = set(group_scopes)
    if evaluated.intersection(value.get("training_groups", [])):
        raise ValueError("evaluation source groups overlap declared training groups")
    if value["split"] == "test" and evaluated.intersection(value.get("selection_groups", [])):
        raise ValueError("test source groups overlap declared model-selection groups")
    return value


def validate_cuts(cuts):
    if (not isinstance(cuts, list) or any(type(c) is not int or c <= 0 for c in cuts)
            or cuts != sorted(set(cuts))):
        raise ValueError("cuts must be sorted, unique, positive frame indices")
    return cuts


def validate_roi(roi):
    if roi is not None and (not isinstance(roi, list) or len(roi) != 4
                            or any(type(v) is not int for v in roi)
                            or min(roi[:2]) < 0 or min(roi[2:]) < 16):
        raise ValueError("roi must be [x, y, width, height] integers with nonnegative origin and size at least 16")
    return roi


def probe_video(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"video does not exist: {path}")
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_streams", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("each file must contain a first video stream")
    stream = streams[0]
    if stream.get("disposition", {}).get("attached_pic"):
        raise ValueError("first video stream is cover art, not a video sequence")
    width, height = stream.get("width", 0), stream.get("height", 0)
    if min(width, height) < 16:
        raise ValueError("evaluation requires dimensions at least 16x16")
    if stream.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        raise ValueError("this evaluator supports SDR; prepare an explicit matched HDR workflow")
    if (stream.get("color_primaries") == "bt2020"
            or stream.get("color_space", "").startswith("bt2020")):
        raise ValueError("wide-gamut BT.2020 needs an explicit color-managed evaluation workflow")
    if stream.get("field_order") not in (None, "unknown", "progressive"):
        raise ValueError("interlaced video needs an explicit matched deinterlacing workflow")
    rotations = [float(stream.get("tags", {}).get("rotate", 0))]
    rotations.extend(float(item.get("rotation", 0)) for item in stream.get("side_data_list", []))
    if any(not np.isfinite(rotation) or rotation % 360 for rotation in rotations):
        raise ValueError("display-rotated videos must be prepared in the same orientation")
    try:
        rate = Fraction(stream.get("avg_frame_rate", "0/1"))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("invalid average frame rate") from error
    if rate <= 0:
        raise ValueError("a positive average frame rate is required")
    time_base = Fraction(stream.get("time_base", "0/1"))
    if time_base <= 0:
        raise ValueError("a positive stream time base is required")
    sar_text = stream.get("sample_aspect_ratio", "1:1")
    if sar_text in ("N/A", "0:1"):
        sar_text = "1:1"
    sar = Fraction(sar_text.replace(":", "/"))
    return {"width": width, "height": height, "fps": str(rate), "time_base": str(time_base),
            "sample_aspect_ratio": str(sar), "color_range": stream.get("color_range"),
            "color_space": stream.get("color_space"), "color_transfer": stream.get("color_transfer"),
            "color_primaries": stream.get("color_primaries")}


def assert_contract(metadata):
    first = metadata["reference"]
    for role in ("baseline", "candidate"):
        item = metadata[role]
        for field in ("width", "height", "fps", "sample_aspect_ratio"):
            if item[field] != first[field]:
                raise ValueError(f"{role} {field} does not match reference; no automatic normalization")
        # A known mismatch is not silently compared in different color spaces.
        # Missing tags remain explicitly visible in the report.
        for field in ("color_range", "color_space", "color_transfer", "color_primaries"):
            if item[field] and first[field] and item[field] != first[field]:
                raise ValueError(f"{role} {field} does not match reference")


def _finish(process):
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _check_decode(process, errors):
    # Both tools can report a truncated stream at log level "error" yet
    # return status zero. Never score a surviving prefix as a complete clip.
    code = process.wait()
    size = errors.seek(0, os.SEEK_END)
    if code or size:
        errors.seek(max(0, size - 8000))
        detail = errors.read().decode(errors="replace").strip()
        raise RuntimeError(f"Media decode failed ({process.args[0]}, status {code}): {detail}")


def timestamps(path):
    """Stream exact rational PTS; do not make a VFR clip look CFR."""
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
            "-show_entries", "frame=best_effort_timestamp_time", "-of", "compact=p=0:nk=0",
            str(path)], stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            previous = None
            for line in process.stdout:
                fields = dict(piece.split("=", 1) for piece in line.strip().split("|") if "=" in piece)
                if "best_effort_timestamp_time" not in fields:
                    # Compact writer can emit an additional blank side-data line.
                    if not line.strip():
                        continue
                    raise ValueError("reference frame timestamp is absent")
                try:
                    stamp = Fraction(fields["best_effort_timestamp_time"])
                except (ValueError, ZeroDivisionError) as error:
                    raise ValueError("a frame has no valid presentation timestamp") from error
                if previous is not None and stamp <= previous:
                    raise ValueError("frame timestamps must increase strictly")
                previous = stamp
                yield stamp
            _check_decode(process, errors)
        finally:
            process.stdout.close()
            _finish(process)


def raw_frames(path, metadata):
    """Read native frame count with no FPS filter, interpolation or scaling."""
    width, height = metadata["width"], metadata["height"]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([
            "ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-i", str(path),
            "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-threads", "1", "pipe:1"], stdout=subprocess.PIPE, stderr=errors)
        try:
            size = width * height * 3
            while True:
                data = process.stdout.read(size)
                if not data:
                    break
                if len(data) != size:
                    raise RuntimeError("decoder returned a truncated frame")
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
            _check_decode(process, errors)
        finally:
            process.stdout.close()
            _finish(process)


def timestamp_tolerances(metadata):
    """Bound rounding of both each timestamp and its subtracted first timestamp."""
    reference = metadata["reference"]
    reference_tick = Fraction(reference.get("time_base", "1/1000000"))
    frame_limit = Fraction(1, 10) / Fraction(reference["fps"])
    tolerances = {role: reference_tick + Fraction(metadata[role].get("time_base", "1/1000000"))
                       + Fraction(2, 1000000) for role in ("baseline", "candidate")}
    if any(value > frame_limit for value in tolerances.values()):
        raise ValueError("timestamp clocks are too coarse for strict synchronization; use a finer time base")
    return tolerances


def paired_frames(paths, metadata):
    """Compare relative PTS with native quantization tolerance, never resample."""
    sentinel = object()
    origins = None
    tolerances = timestamp_tolerances(metadata)
    with ExitStack() as stack:
        readers = [stack.enter_context(closing(raw_frames(paths[role], metadata[role]))) for role in ROLES]
        clocks = [stack.enter_context(closing(timestamps(paths[role]))) for role in ROLES]
        for index, values in enumerate(zip_longest(*readers, *clocks, fillvalue=sentinel)):
            if any(value is sentinel for value in values):
                raise ValueError(f"decoded frame/timestamp counts differ at frame {index}")
            images, times = values[:3], values[3:]
            if origins is None:
                origins = times
            relative = [stamp - start for stamp, start in zip(times, origins)]
            if any(abs(relative[i] - relative[0]) > tolerances[role]
                   for i, role in enumerate(("baseline", "candidate"), start=1)):
                raise ValueError(f"presentation timelines differ at frame {index}")
            yield images


def _spatial(reference, prediction, crop):
    if crop:
        reference, prediction = reference[crop:-crop, crop:-crop], prediction[crop:-crop, crop:-crop]
    error = prediction - reference
    mse = float(np.mean(error * error, dtype=np.float64))
    if mse == 0:
        return {"psnr_db": 120., "ssim": 1., "luma_mae": 0., "high_frequency_mae": 0.}
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ux, uy = blur(reference), blur(prediction)
    vx = np.maximum(blur(reference * reference) - ux * ux, 0)
    vy = np.maximum(blur(prediction * prediction) - uy * uy, 0)
    covariance = blur(reference * prediction) - ux * uy
    ssim = ((2 * ux * uy + .01 ** 2) * (2 * covariance + .03 ** 2)) / (
        (ux * ux + uy * uy + .01 ** 2) * (vx + vy + .03 ** 2))
    return {"psnr_db": float(-10 * np.log10(max(mse, 1e-12))),
            "ssim": float(np.mean(ssim, dtype=np.float64)),
            "luma_mae": float(np.mean(np.abs(error), dtype=np.float64)),
            "high_frequency_mae": float(np.mean(np.abs(cv2.Laplacian(prediction, cv2.CV_32F)
                                                       - cv2.Laplacian(reference, cv2.CV_32F)), dtype=np.float64))}


def reference_motion(previous, current, crop=4):
    """Reference-only pull warp and heuristic visibility shared by both methods."""
    a, b = [np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8) for frame in (current, previous)]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = flow.calc(a, b, None)
    backward = flow.calc(b, a, None)
    height, width = current.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    coordinates = np.stack((xx, yy), axis=-1) + forward
    remap = lambda image: cv2.remap(image, coordinates, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    cycle = np.linalg.norm(forward + remap(backward), axis=-1)
    valid = ((coordinates[..., 0] >= max(1, crop)) & (coordinates[..., 0] < width - max(2, crop))
             & (coordinates[..., 1] >= max(1, crop)) & (coordinates[..., 1] < height - max(2, crop))
             & np.isfinite(cycle) & (cycle <= 1.)
             & (np.abs(current - remap(previous)) <= .12))
    if crop:
        valid[:crop] = valid[-crop:] = False
        valid[:, :crop] = valid[:, -crop:] = False
    return coordinates, valid


def evaluate_frames(triplets, cuts=None, crop=4, roi=None):
    """Constant-memory metric accumulation, with a symmetric reference contract."""
    cuts = validate_cuts([] if cuts is None else cuts)
    roi = validate_roi(roi)
    if type(crop) is not int or crop < 0:
        raise ValueError("crop must be a nonnegative integer")
    totals = {role: {metric: 0. for metric in METRICS} for role in ("baseline", "candidate")}
    count = pairs = visible_pairs = visible_pixels = eligible_pixels = 0
    previous_reference = None
    previous_errors = None
    shape = None
    evaluation_shape = None
    for index, triplet in enumerate(triplets):
        if len(triplet) != 3:
            raise ValueError("each item must contain reference, baseline and candidate")
        for image in triplet:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError("evaluation expects uint8 RGB images")
            if shape is None:
                shape = image.shape
                if roi is not None:
                    x, y, width, height = roi
                    if x + width > shape[1] or y + height > shape[0]:
                        raise ValueError("evaluation ROI extends outside the decoded image")
                    evaluation_shape = (height, width)
                else:
                    evaluation_shape = shape[:2]
                if min(evaluation_shape) < max(16, 2 * crop + 11):
                    raise ValueError("image dimensions are too small for crop and SSIM window")
            if image.shape != shape:
                raise ValueError("all reference and output frames must have identical dimensions")
        if roi is not None:
            x, y, width, height = roi
            triplet = [image[y:y + height, x:x + width] for image in triplet]
        reference, baseline, candidate = [image.astype(np.float32) @ LUMA / 255 for image in triplet]
        errors = {"baseline": baseline - reference, "candidate": candidate - reference}
        for role, prediction in (("baseline", baseline), ("candidate", candidate)):
            for metric, score in _spatial(reference, prediction, crop).items():
                totals[role][metric] += score
        for role, rgb in (("baseline", triplet[1]), ("candidate", triplet[2])):
            rgb_error = (rgb.astype(np.float32) - triplet[0].astype(np.float32)) / 255
            if crop:
                rgb_error = rgb_error[crop:-crop, crop:-crop]
            chroma_error = rgb_error - (rgb_error @ LUMA)[..., None]
            totals[role]["rgb_mae"] += float(np.mean(np.abs(rgb_error), dtype=np.float64))
            totals[role]["chroma_mae"] += float(np.mean(np.abs(chroma_error), dtype=np.float64))
        if previous_reference is not None and index not in cuts:
            pairs += 1
            coordinates, visible = reference_motion(previous_reference, reference, crop)
            pixels = int(visible.sum())
            visible_pixels += pixels
            eligible_pixels += (evaluation_shape[0] - 2 * crop) * (evaluation_shape[1] - 2 * crop)
            visible_pairs += bool(pixels)
            for role in errors:
                change = errors[role] - previous_errors[role]
                if crop:
                    change = change[crop:-crop, crop:-crop]
                totals[role]["temporal_reference_mae"] += float(np.mean(np.abs(change), dtype=np.float64))
                if pixels:
                    old_error = cv2.remap(previous_errors[role], coordinates, None, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT)
                    totals[role]["motion_compensated_reference_mae"] += float(
                        np.sum(np.abs(errors[role] - old_error)[visible], dtype=np.float64))
        previous_reference, previous_errors = reference, errors
        count += 1
    if count == 0:
        raise ValueError("input decoded to zero frames")
    if cuts and cuts[-1] >= count:
        raise ValueError("a cut is outside the decoded frame range")
    for role in totals:
        for metric in METRICS:
            divisor = (pairs if metric == "temporal_reference_mae" else visible_pixels
                       if metric == "motion_compensated_reference_mae" else count)
            totals[role][metric] = totals[role][metric] / divisor if divisor else None
    return {"frames": count, "dimensions": [shape[1], shape[0]], "cuts": cuts,
            "roi": roi, "evaluation_dimensions": [evaluation_shape[1], evaluation_shape[0]],
            "temporal_pairs": pairs, "motion_visible_pairs": visible_pairs,
            "motion_visible_pixels": visible_pixels,
            "motion_visibility_fraction": visible_pixels / eligible_pixels if eligible_pixels else None,
            "methods": totals}


def bootstrap_deltas(rows, *, samples=2000, seed=1907):
    """Paired source-group bootstrap; related clips are not independent samples."""
    if type(samples) is not int or samples < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    rng = np.random.default_rng(seed)
    result = {}
    for metric in METRICS:
        groups = {}
        used = 0
        for row in rows:
            baseline, candidate = [row["methods"][role][metric] for role in ("baseline", "candidate")]
            if baseline is None or candidate is None:
                continue
            if not np.isfinite([baseline, candidate]).all():
                raise ValueError("metrics must be finite or explicitly unavailable")
            groups.setdefault(row["group"], []).append(candidate - baseline)
            used += 1
        values = np.array([np.mean(groups[name]) for name in sorted(groups)], dtype=np.float64)
        if len(values):
            estimates = np.array([rng.choice(values, size=len(values), replace=True).mean()
                                  for _ in range(samples)])
            interval = np.quantile(estimates, [.025, .975]).tolist() if len(values) >= 2 else None
            mean = float(values.mean())
        else:
            interval, mean = None, None
        result[metric] = {"candidate_minus_baseline": mean, "bootstrap_95_percent_interval": interval,
                          "independent_groups": len(groups), "clips_used": used,
                          "clips_without_metric": len(rows) - used,
                          "higher_is_better": metric in ("psnr_db", "ssim")}
    return result


def evaluate_manifest(manifest_path, output, *, crop=4, bootstrap_samples=2000, seed=1907):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("evaluation report exists; choose a fresh output name")
    manifest = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
    rows = []
    reference_groups = {}
    started = time.perf_counter()
    cv2.setNumThreads(1)
    for clip in manifest["clips"]:
        paths = {role: (manifest_path.parent / clip[role]).resolve() for role in ROLES}
        if output in paths.values() or output == manifest_path:
            raise ValueError("output report must not replace an input")
        metadata = {role: probe_video(path) for role, path in paths.items()}
        assert_contract(metadata)
        with closing(paired_frames(paths, metadata)) as frames:
            result = evaluate_frames(frames, cuts=clip.get("cuts", []), crop=crop, roi=clip.get("roi"))
        result.update(id=clip["id"], group=clip["group"], scope=clip["scope"],
                      input_sha256={role: sha256(path) for role, path in paths.items()},
                      video_contract=metadata,
                      pts_tolerances_seconds={role: float(value) for role, value in timestamp_tolerances(metadata).items()})
        reference_hash = result["input_sha256"]["reference"]
        if reference_hash in reference_groups and reference_groups[reference_hash] != clip["group"]:
            raise ValueError("identical reference files cannot count as different independent groups")
        reference_groups[reference_hash] = clip["group"]
        result["identical_file_comparison"] = (result["input_sha256"]["candidate"]
                                                == result["input_sha256"]["reference"])
        rows.append(result)
    scope_counts = {scope: sum(row["scope"] == scope for row in rows) for scope in ("real", "synthetic")}
    deltas = bootstrap_deltas(rows, samples=bootstrap_samples, seed=seed)
    # Separate populations: a synthetic improvement must not hide a regression
    # on actual footage. Individual rows remain available for failure analysis.
    by_scope = {scope: bootstrap_deltas([row for row in rows if row["scope"] == scope],
                                       samples=bootstrap_samples, seed=seed)
                for scope, count in scope_counts.items() if count}
    provenance = manifest.get("provenance")
    if isinstance(provenance, str):
        provenance = os.path.relpath((manifest_path.parent / provenance).resolve(), output.parent)
    report = {
        "schema_version": 1, "split": manifest["split"],
        "selection_frozen": manifest.get("selection_frozen", False),
        "dataset_context": {"scope_note": manifest.get("scope_note"), "provenance": provenance,
                            "provenance_path_base": "report directory"},
        "evaluator_sha256": sha256(Path(__file__)),
        "manifest_sha256": sha256(manifest_path), "scope_counts": scope_counts,
        "scope_declaration": "supplied by the manifest; content origin is not independently authenticated",
        "inference_access": "precomputed output files only; evaluator never invokes a restoration model",
        "metrics": {"luma_coefficients": LUMA.tolist(), "value_range": [0, 1], "border_crop": crop,
                    "rgb_mae": "mean absolute RGB channel error in decoded signal space",
                    "chroma_mae": "mean absolute error of RGB minus its luma; not a perceptual Delta E metric",
                    "psnr_cap_db": 120, "psnr_aggregation": "mean per-frame luma PSNR",
                    "temporal_reference_mae": "absolute consecutive error difference, excluding declared cuts",
                    "motion_compensated_reference_mae": "absolute current error minus warped previous error, visible pixels only",
                    "flow": "reference-only DIS MEDIUM, shared between baseline and candidate",
                    "visibility": "in bounds, forward-backward cycle <= 1 pixel, reference luma residual <= 0.12",
                    "pts_tolerance_rule": "sum of reference/output timebase ticks plus 2 microseconds accounts for current and origin rounding; clocks requiring more than one tenth of a frame are rejected; actual tolerances recorded per clip",
                    "aggregation": "equal clip weight within group, equal independent source-group weight"},
        "bootstrap": {"seed": seed, "replicates": bootstrap_samples, "unit": "independent source group",
                      "note": "95% percentile intervals; unavailable for fewer than two groups"},
        "paired_deltas": deltas, "paired_deltas_by_scope": by_scope,
        "rows": rows, "elapsed_seconds": time.perf_counter() - started,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__},
        "release_decision": "not made by this evaluator",
        "limitations": ["paired content must already be registered and synchronized; matching timestamps cannot prove visual registration",
                        "SDR 8-bit RGB decode, not a color-managed cinema-master or HDR evaluation",
                        "DIS visibility is heuristic, not calibrated; visibility coverage is reported",
                        "missing color tags are recorded and cannot establish color-management correctness",
                        "source-group and split declarations do not prove absence of undisclosed data leakage",
                        "these metrics do not establish effective 720p resolution, perceptual preference or real-film generalization"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing reports, including races after the
    # initial check. All evaluation has succeeded before any report is created.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1907)
    args = parser.parse_args(argv)
    report = evaluate_manifest(args.manifest, args.output, crop=args.crop,
                               bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    print(json.dumps({"scope_counts": report["scope_counts"], "paired_deltas": report["paired_deltas"],
                      "release_decision": report["release_decision"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
