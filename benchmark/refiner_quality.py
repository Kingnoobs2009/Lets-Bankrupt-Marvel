"""Fixed CPU comparisons for the experimental temporal refiner.

Run `python -m benchmark.refiner_quality prepare` once for procedural fixtures.
Then use `python -m benchmark.refiner_quality score --weights MODEL.pt --output DIR`.
Pass --tos-provenance reports/validation-tos-provenance.json and
--data data/validation-tos to score pre-existing licensed film excerpts instead.
No downloads, training, model selection or automatic promotion.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2

from benchmark.evaluate_video import evaluate_manifest, sha256
from cinemarestore import dataset_synthetic
from neural.video_pipeline import REFINER_METHODS, Config
from restore_video import run

GEOMETRY = {"width": 640, "height": 360, "fps": 12, "frames": 12}
CASES = (
    ("fast_motion", 7100),
    ("low_light", 7101),
    ("onscreen_text", 7102),
    ("shot_cut", 7103),
    ("mouth_motion", 7104),
    ("fine_texture", 7105),
    ("compression", 7106),
)
DATA = Path("data/refiner-benchmark")


def _save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, allow_nan=False, indent=2)
        file.write("\n")


def prepare(data):
    data.mkdir(parents=True, exist_ok=False)
    clips = []
    for scenario, seed in CASES:
        pair = dataset_synthetic.build_pair(data, scenario, seed=seed, **GEOMETRY)
        record = pair["record"]
        clips.append(
            {
                "id": record["id"],
                "seed": seed,
                "scenario": scenario,
                "cuts": [GEOMETRY["frames"] // 2] if scenario == "shot_cut" else [],
                "reference_sha256": record["reference_sha256"],
                "input_sha256": record["input_sha256"],
            }
        )
        print(f"Prepared {record['id']}", flush=True)
    _save(
        data / "fixture.json",
        {
            "schema_version": 1,
            "geometry": GEOMETRY,
            "generator_sha256": sha256(dataset_synthetic.__file__),
            "clips": clips,
        },
    )


def _synthetic(data):
    fixture = json.loads((data / "fixture.json").read_text(encoding="utf-8"))
    rows = fixture["clips"]
    if fixture["geometry"] != GEOMETRY or len(rows) != len(CASES):
        raise ValueError("Unexpected synthetic geometry or clip count")
    for row, (scenario, seed) in zip(rows, CASES, strict=True):
        key = f"own-{scenario}-{seed}"
        cuts = [6] if scenario == "shot_cut" else []
        if (row["id"], row["scenario"], row["seed"], row["cuts"]) != (
            key,
            scenario,
            seed,
            cuts,
        ):
            raise ValueError(f"Unexpected synthetic case, expected {key}")
        folder = data / "synthetic" / key
        reference = folder / "reference.mkv"
        source = folder / "degraded.mp4"
        if (
            sha256(reference) != row["reference_sha256"]
            or sha256(source) != row["input_sha256"]
        ):
            raise ValueError(f"Synthetic fixture changed for {key}")
        yield {
            "id": key,
            "group": "procedural-family",
            "scope": "synthetic",
            "reference": reference,
            "source": source,
            "cuts": cuts,
        }


def _film(data, provenance):
    from benchmark.prepare_validation import CLIPS, SOURCE_GROUP, verify_video

    rows = json.loads(provenance.read_text(encoding="utf-8"))["clips"]
    for row, (key, _, _) in zip(rows, CLIPS, strict=True):
        if row["id"] != key or row["group"] != SOURCE_GROUP:
            raise ValueError("Unexpected Tears of Steel clip or source")
        reference = data / f"{key}-reference.mkv"
        source = data / f"{key}-input.mkv"
        for role, path, size in (
            ("reference", reference, [1280, 720]),
            ("input", source, [640, 360]),
        ):
            # Container metadata can differ between identical FFV1 encodes.
            if (
                verify_video(path, size)["decoded_rgb24_sha256"]
                != row[role]["decoded_rgb24_sha256"]
            ):
                raise ValueError(f"Unexpected pixels in {path.name}")
        yield {
            "id": key,
            "group": SOURCE_GROUP,
            "scope": "real",
            "reference": reference,
            "source": source,
            "cuts": [],
            "roi": [0, 93, 1280, 534],
        }


def _check_training(weights, digest, clips):
    """Identify declared overlap. A receipt is not independent proof of a split."""
    report = json.loads(weights.with_suffix(".train.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("checkpoint_sha256") != digest:
        raise ValueError("Training report does not match checkpoint")
    groups = report.get("dataset_group_sha256")
    if (
        not isinstance(groups, list)
        or not groups
        or any(
            not isinstance(group, str)
            or len(group) != 64
            or not set(group) <= set("0123456789abcdef")
            for group in groups
        )
    ):
        raise ValueError("Missing training and development groups")
    for clip in clips:
        for name in (clip["id"], clip["group"]):
            if hashlib.sha256(name.encode("utf-8")).hexdigest() in groups:
                raise ValueError(f"Training or development overlaps {name}")


def score(
    data,
    output,
    weights,
    *,
    method="refiner-x2",
    tos_provenance=None,
    bbb_provenance=None,
    sintel_provenance=None,
):
    if method not in (*REFINER_METHODS, "fsrcnn-x2"):
        raise ValueError("Unknown comparison method")
    if output.exists():
        raise FileExistsError("Use a new output directory")
    film = bbb_provenance or tos_provenance or sintel_provenance
    if sum(map(bool, (bbb_provenance, tos_provenance, sintel_provenance))) > 1:
        raise ValueError("Compare only one film per run")
    if bbb_provenance or sintel_provenance:
        if sintel_provenance:
            from benchmark.prepare_sintel import verify
        else:
            from benchmark.prepare_bbb import verify

        provenance = verify(data, film)
        clips = [
            {
                "id": row["id"],
                "group": row["group"],
                "cuts": [],
                "scope": "synthetic",
                **({"roi": row["roi"]} if sintel_provenance else {}),
                "reference": data / (row["id"] + "-reference.mkv"),
                "source": data / (row["id"] + "-input.mkv"),
            }
            for row in provenance["clips"]
        ]
        scope = (
            "Three shots from Sintel (CC BY 3.0, Blender Foundation). "
            "Controlled downsampling. Only the active picture is scored."
            if sintel_provenance
            else "Three shots from Big Buck Bunny, an animated film. "
            "The source was excluded from refiner training and model selection. "
            "This is a computer-rendered control, not a physical recording."
        )
    elif tos_provenance:
        clips = list(_film(data, tos_provenance))
        scope = (
            "Three short excerpts from one film, Tears of Steel (CC BY 3.0, Blender Foundation). "
            "Active picture only. Controlled downsampling of a compressed release."
        )
    else:
        clips = list(_synthetic(data))
        scope = (
            "Seven new seeds from one procedural scene generator. "
            "Template overlap with training limits generalization claims."
        )
    digest = sha256(weights)
    options = {}
    if method in REFINER_METHODS:
        _check_training(weights, digest, clips)
        options["allow_unvalidated"] = True
    manifest = {
        "schema_version": 1,
        "split": "validation",
        "selection_frozen": True,
        "scope_note": scope,
        "provenance": os.path.relpath(film or data / "fixture.json", output),
        "method": method,
        "checkpoint_sha256": digest,
        "clips": [],
    }
    output.mkdir(parents=True, exist_ok=False)
    for clip in clips:
        key = clip["id"]
        source = clip.pop("source")
        baseline = output / f"{key}-bicubic.mkv"
        candidate = output / f"{key}-{method}.mkv"
        context = {"cuts": clip["cuts"]}
        base = run(source, baseline, context=context, method="bicubic")
        model = run(
            source,
            candidate,
            context=context,
            method=method,
            weights=weights,
            config=Config(radius=1),
            tile=128,
            **options,
        )
        if any(
            result["frames"] != (16 if film else GEOMETRY["frames"])
            for result in (base, model)
        ):
            raise ValueError(f"Unexpected rendered frame count for {key}")
        if base["input_sha256"] != model["input_sha256"] or sha256(weights) != digest:
            raise ValueError("Input or checkpoint changed during comparison")
        manifest["clips"].append(
            {
                **clip,
                "reference": os.path.relpath(clip["reference"], output),
                "source_sha256": base["input_sha256"],
                "baseline": baseline.name,
                "candidate": candidate.name,
            }
        )
        print(f"Rendered {key} with bicubic and {method}", flush=True)

    manifest_path = output / "manifest.json"
    _save(manifest_path, manifest)
    report = evaluate_manifest(manifest_path, output / "evaluation.json")
    rows = report["rows"]
    # Each of these fixtures has exactly one source group, with equal clip weights.
    means = {}
    for role, name in (("baseline", "bicubic"), ("candidate", method)):
        means[name] = {}
        for metric in report["paired_deltas"]:
            scores = [row["methods"][role][metric] for row in rows]
            means[name][metric] = (
                sum(scores) / len(rows) if None not in scores else None
            )
    summary = {
        "scope": scope,
        "checkpoint_sha256": digest,
        "method": method,
        "frames": sum(row["frames"] for row in rows),
        "means": means,
        "paired_deltas": report["paired_deltas"],
        "manifest_sha256": report["manifest_sha256"],
        "evaluator_sha256": report["evaluator_sha256"],
        "release_decision": report["release_decision"],
    }
    _save(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--data", type=Path, default=DATA)
    compare = commands.add_parser("score")
    compare.add_argument("--data", type=Path, default=DATA)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--weights", type=Path, required=True)
    compare.add_argument(
        "--method", choices=(*REFINER_METHODS, "fsrcnn-x2"), default="refiner-x2"
    )
    film = compare.add_mutually_exclusive_group()
    film.add_argument("--tos-provenance", type=Path)
    film.add_argument("--bbb-provenance", type=Path)
    film.add_argument("--sintel-provenance", type=Path)
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    if args.action == "prepare":
        prepare(args.data)
    else:
        result = score(
            args.data,
            args.output,
            args.weights,
            method=args.method,
            tos_provenance=args.tos_provenance,
            bbb_provenance=args.bbb_provenance,
            sintel_provenance=args.sintel_provenance,
        )
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
