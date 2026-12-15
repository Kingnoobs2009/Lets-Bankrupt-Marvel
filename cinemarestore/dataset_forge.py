"""CinemaRestore dataset factory: discover -> quarantine -> curate -> fill -> audit.

Examples:
  python -m cinemarestore.dataset_forge discover --query landscapes --out candidates.jsonl
  python -m cinemarestore.dataset_forge forge --candidates candidates.jsonl --download \
      --approvals reviewed.json --output ./dataset --synthetic-fill 4
  python -m cinemarestore.dataset_forge forge --output ./demo --synthetic-fill 3

External works NEVER become training pairs solely due to a scraped license field.
The rights/consent review must be supplied separately (see docs/DATASET_FORGE.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import fields
from itertools import cycle, islice
from pathlib import Path

from .dataset_quality import (
    hamming,
    hash_file,
    quality_scan,
    run,
    validate_pair,
)
from .dataset_sources import (
    ALLOWED_LICENSES,
    Candidate,
    PoliteClient,
    archive_candidates,
    commons_candidates,
    license_id,
    validate_url,
)
from .dataset_synthetic import build_pair
from .publish import publish_new

DEFAULT_COVERAGE = (
    "fast_motion",
    "low_light",
    "onscreen_text",
    "shot_cut",
    "mouth_motion",
    "fine_texture",
    "compression",
)
ALLOWED_EXTENSIONS = {".mp4", ".webm", ".ogv", ".ogg", ".mov", ".mkv"}


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp.replace(p)


def write_jsonl(path, items):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
        staged = Path(tmp) / "rows.jsonl"
        with staged.open("x", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        publish_new((staged, p))


def read_jsonl(path, max_records=3000):
    with Path(path).open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if n > max_records:
                raise ValueError("Too many candidate records")
            if len(line) > 200_000:
                raise ValueError("Oversized candidate record")
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected an object at line {n}")
                yield record


def approvals_map(path):
    if path is None:
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"approvals"} or not isinstance(doc["approvals"], list):
        raise ValueError('Expected {"approvals": [...] }')
    approved = {}
    for a in doc["approvals"]:
        if (
            not isinstance(a, dict)
            or not isinstance(a.get("source_id"), str)
            or not a["source_id"].strip()
            or not isinstance(a.get("reviewer"), str)
            or not a["reviewer"].strip()
            or a.get("rights_checked") is not True
            or a.get("people_voice_checked") is not True
            or a.get("training_use_ok") is not True
            or not isinstance(a.get("license_id"), str)
            or a["license_id"] not in ALLOWED_LICENSES
        ):
            raise ValueError(
                "Each approval must include reviewer and explicit rights, privacy and training checks"
            )
        if a["source_id"] in approved:
            raise ValueError("Duplicate approval ID")
        approved[a["source_id"]] = a
    return approved


def stable_split(group):
    n = (
        int(hashlib.sha256(("cinema-split-v1:" + group).encode()).hexdigest()[:8], 16)
        / 2**32
    )
    return "train" if n < 0.80 else "val" if n < 0.90 else "test"


def is_near_duplicate(candidate_hashes, prior_hashes, threshold=3):
    # Compare multiple temporal positions to avoid merging unrelated black-intro clips.
    return any(
        len(a) == len(b) and sum(hamming(x, y) <= threshold for x, y in zip(a, b)) >= 2
        for b in prior_hashes
        for a in (candidate_hashes,)
    )


def quality_value(scan, covered):
    tags = set(scan["coverage_tags"])
    novel = sum(1 for t in tags if covered[t] == 0)
    diversity = min(1.0, novel / 2.0)
    value = 0.78 * scan["quality_score"] + 0.22 * diversity
    return round(min(1.0, value), 4)


def reference_pair(source, target, *, fps=12, frames=24, width=1280, height=720):
    """Deterministic clean-reference normalization and controlled 2x degradation."""
    if (
        any(type(n) is not int for n in (width, height, fps, frames))
        or width % 4
        or height % 4
        or min(width, height) < 128
        or max(width, height) > 8192
        or not 1 <= fps <= 60
        or not 6 <= frames <= 240
        or frames > 180 * fps
    ):
        raise ValueError("Invalid pair configuration")
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".realpair-", dir=target.parent) as td:
        tmp = Path(td)
        high = tmp / "reference.mkv"
        low = tmp / "degraded.mp4"
        filt = (
            f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease:"
            f"flags=lanczos,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )
        run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-an",
                "-vf",
                filt,
                "-frames:v",
                str(frames),
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-pix_fmt",
                "bgr0",
                "-fflags",
                "+bitexact",
                str(high),
            ],
            timeout=240,
        )
        run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(high),
                "-filter_threads",
                "1",
                "-an",
                "-vf",
                f"scale={width // 2}:{height // 2}:flags=area,gblur=sigma=0.55,noise=alls=5:allf=t",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "1",
                "-crf",
                "29",
                "-pix_fmt",
                "yuv420p",
                str(low),
            ],
            timeout=240,
        )
        valid = validate_pair(high, low)
        shutil.move(tmp, target)
        return valid


def _get_own_files(directory, max_items=100):
    """Only explicit user-owned local inputs, never recursively spider personal files."""
    root = Path(directory).resolve(strict=True)
    files = []
    for item in sorted(root.iterdir()):
        if (
            len(files) >= max_items
            or item.is_symlink()
            or not item.is_file()
            or item.suffix.lower() not in ALLOWED_EXTENSIONS
        ):
            continue
        resolved = item.resolve()
        if resolved.parent != root:
            continue
        files.append(resolved)
    return files


def parse_candidate(record):
    names = {f.name for f in fields(Candidate)}
    fields_in = {k: record[k] for k in names if k in record}
    try:
        c = Candidate(**fields_in)
    except TypeError as exc:
        raise ValueError("Missing candidate fields") from exc
    if (
        any(not isinstance(getattr(c, name), str) for name in names - {"expected_bytes"})
        or c.provider not in ("commons", "archive")
        or not c.source_id.strip()
        or len(c.source_id) > 350
        or not isinstance(c.expected_bytes, int)
        or isinstance(c.expected_bytes, bool)
        or c.expected_bytes < 0
        or c.license_id not in ALLOWED_LICENSES
        or c.license_id != license_id(c.license_url)
    ):
        raise ValueError("Candidate license/provider/ID rejected")
    validate_url(c.media_url, c.provider, resolve_dns=False)
    validate_url(c.page_url, c.provider, resolve_dns=False)
    return c


def curate_external(
    candidate,
    root,
    client,
    approved,
    seen_hash,
    seen_visual,
    coverage,
    *,
    max_file_bytes=128 * 1024 * 1024,
    min_quality=0.48,
    min_short_edge=720,
    download=False,
    fps=12,
    frames=24,
    width=1280,
    height=720,
    annotate=False,
    skip_asr=False,
    skip_ocr=False,
    asr_language=None,
):
    record = {
        "source_id": candidate.source_id,
        "provider": candidate.provider,
        "title": candidate.title,
        "source_url": candidate.page_url,
        "license_id": candidate.license_id,
        "license_url": candidate.license_url,
        "author": candidate.author,
        "group_id": candidate.group_id or candidate.source_id,
        "status": "review",
        "reason": "not_processed",
    }
    approval = approved.get(candidate.source_id)
    if approval and approval["license_id"] != candidate.license_id:
        record.update(status="rejected", reason="approval_license_mismatch")
        return record, None
    if not download:
        record["reason"] = "discovery_only_no_media_download"
        return record, None
    if not approval:
        # Do not download files we cannot promote without rights/privacy review.
        record["reason"] = "rights_and_people_voice_review_required"
        return record, None
    if candidate.expected_bytes > max_file_bytes:
        record.update(status="rejected", reason="declared_file_too_large")
        return record, None
    with tempfile.TemporaryDirectory(prefix=".review-", dir=root) as td:
        tmp = Path(td) / (
            "source" + Path(candidate.media_url.split("?", 1)[0]).suffix.lower()
        )
        if tmp.suffix not in ALLOWED_EXTENSIONS:
            record.update(status="rejected", reason="unsupported_file_extension")
            return record, None
        try:
            with tmp.open("wb") as sink:
                client.get_bytes(
                    candidate.media_url,
                    candidate.provider,
                    max_bytes=max_file_bytes,
                    sink=sink,
                )
            if candidate.expected_bytes and tmp.stat().st_size != candidate.expected_bytes:
                raise ValueError("Downloaded file size differs from the reviewed candidate")
            result = quality_scan(tmp, min_short_edge=min_short_edge)
        except (ValueError, OSError, RuntimeError, TimeoutError) as exc:
            record.update(
                status="rejected",
                reason="download_or_decode_invalid",
                error=str(exc)[:240],
            )
            return record, None
        if result["sha256"] in seen_hash or is_near_duplicate(
            result["perceptual_hashes"], seen_visual
        ):
            record.update(status="rejected", reason="duplicate_content")
            return record, None
        if (
            not result["clean_reference_candidate"]
            or result["quality_score"] < min_quality
        ):
            record.update(status="rejected", reason="weak_reference", quality=result)
            return record, None
        value = quality_value(result, coverage)
        pair_id = hashlib.sha256(candidate.source_id.encode()).hexdigest()[:20]
        pair_root = root / "pairs" / pair_id
        try:
            valid = reference_pair(
                tmp, pair_root, fps=fps, frames=frames, width=width, height=height
            )
        except (ValueError, OSError, RuntimeError) as exc:
            record.update(
                status="rejected", reason="pair_generation_failed", error=str(exc)[:240]
            )
            return record, None
        annotation_result = None
        if annotate:
            try:
                from .dataset_annotations import annotate_approved_video

                annotation_result = annotate_approved_video(
                    tmp,
                    pair_root / "weak_labels.json",
                    language=asr_language,
                    skip_asr=skip_asr,
                    skip_ocr=skip_ocr,
                )
                annotation_result["path"] = str(
                    (pair_root / "weak_labels.json").relative_to(root)
                )
            except (ValueError, OSError, RuntimeError, ImportError) as exc:
                annotation_result = {"error": str(exc)[:240], "ground_truth": False}
        seen_hash.add(result["sha256"])
        seen_visual.append(result["perceptual_hashes"])
        for tag in result["coverage_tags"]:
            coverage[tag] += 1
        split = stable_split(candidate.group_id or candidate.source_id)
        record.update(
            status="accepted",
            reason="human_approved_and_media_validated",
            quality=result,
            value_score=value,
            split=split,
            pair_dir=str(pair_root.relative_to(root)),
            pair_validation=valid,
            approved_by=approval["reviewer"],
            weak_annotations=annotation_result,
        )
        pair = {
            "id": pair_id,
            "source_id": candidate.source_id,
            "origin": candidate.provider,
            "group_id": candidate.group_id or candidate.source_id,
            "reference": str((pair_root / "reference.mkv").relative_to(root)),
            "input": str((pair_root / "degraded.mp4").relative_to(root)),
            "reference_sha256": hash_file(pair_root / "reference.mkv"),
            "input_sha256": hash_file(pair_root / "degraded.mp4"),
            "split": split,
            "weight": round(1.0 + value, 3),
            "quality_score": result["quality_score"],
            "value_score": value,
            "coverage_tags": result["coverage_tags"],
            "license_id": candidate.license_id,
            "license_url": candidate.license_url,
            "source_url": candidate.page_url,
            "author": candidate.author,
            "people_voice_reviewed": True,
            "audio_transcribed": bool(annotation_result and annotation_result.get("segments")),
            "note": "Reference is a normalized high-quality source, not a restored real-world ground truth",
        }
        return record, pair


def curate_owned(
    source,
    root,
    seen_hash,
    seen_visual,
    coverage,
    *,
    min_quality=0.48,
    min_short_edge=720,
    fps=12,
    frames=24,
    width=1280,
    height=720,
    annotate=False,
    skip_asr=False,
    skip_ocr=False,
    asr_language=None,
):
    source = Path(source).resolve()
    record = {
        "source_id": "owned:" + source.name,
        "provider": "local-owned",
        "title": source.name,
        "status": "review",
        "reason": "not_processed",
    }
    result = quality_scan(source, min_short_edge=min_short_edge)
    if result["sha256"] in seen_hash or is_near_duplicate(
        result["perceptual_hashes"], seen_visual
    ):
        record.update(status="rejected", reason="duplicate_content")
        return record, None
    if result["quality_score"] < min_quality or not result["clean_reference_candidate"]:
        record.update(status="rejected", reason="weak_reference", quality=result)
        return record, None
    pair_id = "ownlocal-" + result["sha256"][:18]
    pair_root = root / "pairs" / pair_id
    valid = reference_pair(
        source, pair_root, fps=fps, frames=frames, width=width, height=height
    )
    value = quality_value(result, coverage)
    annotation_result = None
    if annotate:
        try:
            from .dataset_annotations import annotate_approved_video

            annotation_result = annotate_approved_video(
                source,
                pair_root / "weak_labels.json",
                language=asr_language,
                skip_asr=skip_asr,
                skip_ocr=skip_ocr,
            )
            annotation_result["path"] = str(
                (pair_root / "weak_labels.json").relative_to(root)
            )
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            annotation_result = {"error": str(exc)[:240], "ground_truth": False}
    seen_hash.add(result["sha256"])
    seen_visual.append(result["perceptual_hashes"])
    for tag in result["coverage_tags"]:
        coverage[tag] += 1
    split = stable_split(result["sha256"])
    record.update(
        status="accepted",
        reason="owner_attestation_and_media_validated",
        quality=result,
        value_score=value,
        split=split,
        pair_dir=str(pair_root.relative_to(root)),
        pair_validation=valid,
        weak_annotations=annotation_result,
    )
    pair = {
        "id": pair_id,
        "source_id": record["source_id"],
        "origin": "locally_owned",
        "group_id": "owned:" + result["sha256"],
        "reference": str((pair_root / "reference.mkv").relative_to(root)),
        "input": str((pair_root / "degraded.mp4").relative_to(root)),
        "reference_sha256": hash_file(pair_root / "reference.mkv"),
        "input_sha256": hash_file(pair_root / "degraded.mp4"),
        "split": split,
        "weight": round(1.0 + value, 3),
        "value_score": value,
        "quality_score": result["quality_score"],
        "coverage_tags": result["coverage_tags"],
        "license_id": "PROJECT-OWNED",
        "source_url": "local, not exported",
        "people_voice_reviewed": True,
        "audio_transcribed": bool(annotation_result and annotation_result.get("segments")),
    }
    return record, pair


def forge(
    *,
    output,
    candidates=None,
    approvals=None,
    download=False,
    own_media_dir=None,
    assert_ownership=False,
    synthetic_fill=4,
    max_file_bytes=128 * 1024 * 1024,
    min_quality=0.48,
    min_short_edge=720,
    width=1280,
    height=720,
    fps=12,
    frames=24,
    client=None,
    seed=100,
    annotate=False,
    skip_asr=False,
    skip_ocr=False,
    asr_language=None,
):
    """Build a reproducible manifest with a hard synthetic-only train split.

    Never silently promotes external metadata to trainable samples. No training
    model is updated by this function; its output is ready for independent review.
    """
    if (
        any(type(n) is not int for n in (width, height, fps, frames, seed, synthetic_fill))
        or synthetic_fill < 0
        or synthetic_fill > 40
        or seed < 0
        or not 0 <= min_quality <= 1
        or min_short_edge < 128
        or max_file_bytes < 1024
        or width % 4
        or height % 4
        or min(width, height) < 128
        or max(width, height) > 8192
        or (synthetic_fill and width * height > 1920 * 1080)
        or not 1 <= fps <= 60
        or not 6 <= frames <= 240
        or frames > 180 * fps
    ):
        raise ValueError("Invalid forge limits")
    if own_media_dir and not assert_ownership:
        raise ValueError("Owned-media import requires explicit --assert-ownership")
    target = Path(output).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing dataset (even empty)")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".forge-", dir=target.parent) as td:
        root = Path(td) / "dataset"
        root.mkdir()
        approved = approvals_map(approvals)
        if client is None and download:
            client = PoliteClient(budget_bytes=512 * 1024 * 1024, max_requests=250)
        records = []
        pairs = []
        coverage = Counter()
        seen_hash = set()
        seen_visual = []
        if candidates:
            for item in read_jsonl(candidates):
                try:
                    c = parse_candidate(item)
                    record, pair = curate_external(
                        c,
                        root,
                        client,
                        approved,
                        seen_hash,
                        seen_visual,
                        coverage,
                        max_file_bytes=max_file_bytes,
                        min_quality=min_quality,
                        min_short_edge=min_short_edge,
                        download=download,
                        fps=fps,
                        frames=frames,
                        width=width,
                        height=height,
                        annotate=annotate,
                        skip_asr=skip_asr,
                        skip_ocr=skip_ocr,
                        asr_language=asr_language,
                    )
                    records.append(record)
                    if pair:
                        pairs.append(pair)
                except (ValueError, OSError, RuntimeError) as exc:
                    records.append(
                        {
                            "source_id": str(item.get("source_id", "unknown"))[:200],
                            "status": "rejected",
                            "reason": "candidate_rejected",
                            "error": str(exc)[:240],
                        }
                    )
        if own_media_dir:
            for source in _get_own_files(own_media_dir):
                try:
                    record, pair = curate_owned(
                        source,
                        root,
                        seen_hash,
                        seen_visual,
                        coverage,
                        min_quality=min_quality,
                        min_short_edge=min_short_edge,
                        fps=fps,
                        frames=frames,
                        width=width,
                        height=height,
                        annotate=annotate,
                        skip_asr=skip_asr,
                        skip_ocr=skip_ocr,
                        asr_language=asr_language,
                    )
                    records.append(record)
                    if pair:
                        pairs.append(pair)
                except (ValueError, OSError, RuntimeError) as exc:
                    records.append(
                        {
                            "source_id": "owned:" + source.name,
                            "status": "rejected",
                            "reason": "owned_file_invalid",
                            "error": str(exc)[:240],
                        }
                    )
        # Use synthetic material to fill weak categories, NOT to validate real performance.
        synthetic = []
        coverage_alias = {"fast_motion": "motion", "shot_cut": "scene_cut_candidate"}
        needs = [x for x in DEFAULT_COVERAGE if coverage[coverage_alias.get(x, x)] == 0]
        # Cycle through missing categories with a new seed on every pass.
        for n, scenario in enumerate(islice(cycle(needs), synthetic_fill)):
            result = build_pair(
                root,
                scenario,
                seed=seed + n,
                width=width,
                height=height,
                fps=fps,
                frames=frames,
            )
            data = result["record"]
            path = Path(result["path"])
            valid = validate_pair(path / "reference.mkv", path / "degraded.mp4")
            synthetic.append(
                {
                    "id": data["id"],
                    "origin": "synthetic",
                    "scenario": scenario,
                    "source_id": data["id"],
                    "group_id": data["id"],
                    "reference": str((path / "reference.mkv").relative_to(root)),
                    "input": str((path / "degraded.mp4").relative_to(root)),
                    "reference_sha256": data["reference_sha256"],
                    "input_sha256": data["input_sha256"],
                    "split": "train",
                    "weight": 1.4,
                    "coverage_tags": [scenario],
                    "license_id": "PROJECT-OWNED",
                    "annotations": data["annotations"],
                    "pair_validation": valid,
                    "evaluation_use": "train_only",
                }
            )
            coverage[scenario] += 1
        pairs.extend(synthetic)
        write_jsonl(root / "catalog.jsonl", records)
        write_jsonl(root / "train_pairs.jsonl", pairs)
        write_jsonl(
            root / "review_queue.jsonl", [x for x in records if x["status"] == "review"]
        )
        attribution = ["CinemaRestore source / attribution ledger", ""]
        for record in records:
            if record.get("status") == "accepted":
                attribution.extend(
                    [
                        f"Source: {record.get('source_url', '')}",
                        f"Author: {record.get('author', '')}",
                        f"License: {record.get('license_id', '')} ({record.get('license_url', '')})",
                        "",
                    ]
                )
        (root / "ATTRIBUTIONS.txt").write_text(
            "\n".join(attribution) + "\n", encoding="utf-8"
        )
        remaining = sorted(
            tag
            for tag in DEFAULT_COVERAGE
            if not (coverage[tag] or coverage[coverage_alias.get(tag, tag)])
        )
        audit = {
            "schema_version": 1,
            "external_discovered": len(
                [x for x in records if x.get("provider") in ("commons", "archive")]
            ),
            "accepted_real": len([x for x in records if x["status"] == "accepted"]),
            "review_needed": len([x for x in records if x["status"] == "review"]),
            "rejected": len([x for x in records if x["status"] == "rejected"]),
            "synthetic_pairs": len(synthetic),
            "total_training_pairs": len(pairs),
            "train_pairs": sum(x["split"] == "train" for x in pairs),
            "validation_pairs": sum(x["split"] == "val" for x in pairs),
            "test_pairs": sum(x["split"] == "test" for x in pairs),
            "coverage": dict(coverage),
            "remaining_gaps": remaining,
            "never_replace_weak_real_with_fake_ground_truth": True,
            "independent_real_holdout_required": True,
            "real_speech_gap": "Not filled by procedural video; requires consented speech and reviewed transcripts",
            "models_trained": False,
            "actual_neural_improvement_measured": False,
            "data_policy": "External sources require separate rights and people/voice review; synthetic is train only.",
        }
        write_json(root / "audit.json", audit)
        root.rename(target)
        return audit


def discover(*, query, providers=("commons", "archive"), limit=12, output, client=None):
    if not query.strip() or limit < 1 or limit > 50:
        raise ValueError("Invalid discovery query or limit")
    if Path(output).exists() or Path(output).is_symlink():
        raise FileExistsError("Choose a new catalog output path")
    cli = client or PoliteClient(max_requests=120, delay=2.0, budget_bytes=15_000_000)
    found = []
    for source in providers:
        if source == "commons":
            found.extend(commons_candidates(cli, query, limit))
        elif source == "archive":
            found.extend(archive_candidates(cli, query, limit))
        else:
            raise ValueError("Unknown provider " + source)
    # Preserve unsupported/unknown licenses for audit/review, not ingestion.
    unique = {c.source_id: c.to_dict() for c in found}
    write_jsonl(output, list(unique.values()))
    return {
        "candidates": len(unique),
        "recognized_licenses": sum(
            x["license_id"] in ALLOWED_LICENSES for x in unique.values()
        ),
        "output": str(Path(output).resolve()),
        "downloaded_media": False,
    }


def audit_existing(root, *, check_media=False):
    root = Path(root).resolve()
    pairs = list(read_jsonl(root / "train_pairs.jsonl"))
    groups = {}
    sources = {}
    hashes = {}
    ids = set()
    errors = []
    for index, pair in enumerate(pairs, 1):
        key = pair.get("id")
        source = pair.get("source_id")
        group = pair.get("group_id") or source
        if not all(
            isinstance(value, str) and value.strip() for value in (key, source, group)
        ):
            errors.append(f"invalid_identity:row{index}")
            continue
        if key in ids:
            errors.append("duplicate_id:" + key)
        ids.add(key)
        split = pair.get("split")
        if split not in ("train", "val", "test"):
            errors.append("unknown_split:" + key)
        if (
            groups.setdefault(group, split) != split
            or sources.setdefault(source, split) != split
        ):
            errors.append("source_leakage:" + group)
        origin = pair.get("origin")
        if origin not in ("synthetic", "locally_owned", "commons", "archive"):
            errors.append("unknown_origin:" + key)
        elif origin != "synthetic" and pair.get("people_voice_reviewed") is not True:
            errors.append("missing_review:" + key)
        if origin in ("commons", "archive"):
            declared = pair.get("license_id")
            if (
                not isinstance(declared, str)
                or declared not in ALLOWED_LICENSES
                or declared != license_id(pair.get("license_url"))
            ):
                errors.append("invalid_license:" + key)
        if origin == "synthetic" and split != "train":
            errors.append("synthetic_holdout_leakage:" + key)
        elif pair.get("evaluation_use") == "train_only" and split != "train":
            errors.append("train_only_leakage:" + key)
        paths = {}
        for kind in ("reference", "input"):
            name = pair.get(kind)
            if not isinstance(name, str) or not name:
                errors.append(f"missing_media:{key}:{kind}")
                continue
            rel = Path(name)
            path = (root / rel).resolve()
            if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(root):
                errors.append("path_escape:" + key)
                continue
            if not path.is_file():
                errors.append(f"missing_media:{key}:{kind}")
                continue
            if check_media:
                digest = hash_file(path)
                if hashes.setdefault(digest, split) != split:
                    errors.append(f"cross_split_duplicate:{key}:{kind}")
                if digest != pair.get(kind + "_sha256"):
                    errors.append(f"hash_mismatch:{key}:{kind}")
                    continue
            paths[kind] = path
        if check_media and len(paths) == 2:
            try:
                validate_pair(paths["reference"], paths["input"])
            except (ValueError, OSError) as exc:
                errors.append(f"invalid_pair:{key}:{exc}")
    return {"count": len(pairs), "errors": errors, "passed": not errors}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("discover", help="API discovery; no media download")
    d.add_argument("--query", required=True)
    d.add_argument("--providers", default="commons,archive")
    d.add_argument("--limit", type=int, default=10)
    d.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("forge", help="Curate approved clips and fill gaps procedurally")
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--candidates", type=Path)
    f.add_argument("--approvals", type=Path)
    f.add_argument("--download", action="store_true")
    f.add_argument("--owned-media-dir", type=Path)
    f.add_argument("--assert-ownership", action="store_true")
    f.add_argument(
        "--synthetic-fill", type=int, default=4,
        help="Generate 0–40 training pairs by cycling uncovered scenarios with distinct seeds",
    )
    f.add_argument("--max-file-mb", type=int, default=128)
    f.add_argument("--min-quality", type=float, default=0.48)
    f.add_argument("--width", type=int, default=1280)
    f.add_argument("--height", type=int, default=720)
    f.add_argument("--fps", type=int, default=12)
    f.add_argument("--frames", type=int, default=24)
    f.add_argument("--seed", type=int, default=100)
    f.add_argument(
        "--annotate-approved",
        action="store_true",
        help="Opt in to optional ASR/OCR weak labels on approved sources",
    )
    f.add_argument("--skip-asr", action="store_true")
    f.add_argument("--skip-ocr", action="store_true")
    f.add_argument("--asr-language", default=None)
    a = sub.add_parser(
        "audit", help="Check catalog integrity and train/holdout leakage"
    )
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--check-media", action="store_true")
    args = p.parse_args(argv)
    if args.command == "discover":
        result = discover(
            query=args.query,
            providers=tuple(x.strip() for x in args.providers.split(",")),
            limit=args.limit,
            output=args.out,
        )
    elif args.command == "forge":
        result = forge(
            output=args.output,
            candidates=args.candidates,
            approvals=args.approvals,
            download=args.download,
            own_media_dir=args.owned_media_dir,
            assert_ownership=args.assert_ownership,
            synthetic_fill=args.synthetic_fill,
            max_file_bytes=args.max_file_mb * 1024 * 1024,
            min_quality=args.min_quality,
            width=args.width,
            height=args.height,
            fps=args.fps,
            frames=args.frames,
            seed=args.seed,
            annotate=args.annotate_approved,
            skip_asr=args.skip_asr,
            skip_ocr=args.skip_ocr,
            asr_language=args.asr_language,
        )
    else:
        result = audit_existing(args.output, check_media=args.check_media)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "audit" and not result["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
