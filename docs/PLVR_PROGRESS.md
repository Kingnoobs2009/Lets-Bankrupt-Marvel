# PLVR implementation — research preview

Date: 2026-12-01. This is a new, isolated implementation increment, not a completed PLVR pipeline or an update to the archived T01–T32 acceptance decisions.

## Implemented and locally tested

- `neural/plvr_fusion.py`: robust evidence-weighted fusion of up to 20 **already aligned** observations. Includes weighted median initialization, residual downweighting, fallback, support, disagreement, effective sample count and strongest-source index.
- `tests/test_plvr_fusion.py`: five passing local unit tests (agreement, outliers, invalid observations/fallback, invalid arguments and very small positive weights).
- `benchmark/motion_inverse_controls.py`: standalone synthetic controls for adjoint correctness at three blur settings, duplicate fallback, shot-cut isolation and reduced confidence in occluded regions. All assertions passed locally.

Run from repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark/motion_inverse_controls.py --output reports/local-motion-controls.json
```

[Measured synthetic control output](../reports/motion-inverse/standalone_controls.json).

## Next integration gates

| Stage | Remaining work |
|---|---|
| Source evidence | Immutable frame IDs, deduplication, timestamps and shot-local observation selection |
| Registration | Subpixel alignment, forward/backward confidence, occlusion and sampling diversity |
| Regional fusion | Tiled memory-efficient integration and held-out comparisons against the existing aligned baseline |
| Structural layers | Multiple edge estimates, soft consensus, geometry, color and illumination |
| Temporal memory | Visibility-aware tracking, reset at cuts, bidirectional consistency |
| Texture bank | Prefer observed textures of the same object; track inference and provenance |
| Generative refinement | Optional and localized only; reject unsupported changes |
| Independent verification | Fidelity, temporal error, uncertainty, source consistency and fallback |

The fusion prototype does not align input, reconstruct missing frequencies, produce 720p detail, or establish that 20 observations are independent. The reported support counts and strongest-source index are diagnostics, not calibrated authenticity probabilities or complete provenance. Full-video and VRAM benchmarks remain pending.

## Archived results

- [Motion inverse benchmark](../reports/motion-inverse/summary.json): exploratory nine-scene synthetic regression; inverse PSNR trails aligned fast by 0.261 dB.
- [T06 metrics](../reports/T06/report.json): adaptive downstream test PSNR 27.444 versus fixed 27.489; acceptance gate failed.
- [T04–T05 report](../README-T04-T05.fa.md), [T06 report](../README-T06.fa.md).

No natural movie footage, trained weights or complete archive is distributed by this update. No change to the default restoration path is made.

## Increment 2 — source evidence and tiled integration

- [`neural/plvr_evidence.py`](../neural/plvr_evidence.py): deterministic selection of up to 20 decoded frame references from the anchor's contiguous shot, SHA-256 deduplication, timestamp/radius limits and original frame indices. Identical frames do not inflate sample count.
- `fuse_tiled`: invokes the existing robust fusion per spatial tile and maps the strongest source back to its original frame index. Fallback pixels retain `-1` as the source-map sentinel.
- [`tests/test_plvr_evidence.py`](../tests/test_plvr_evidence.py): five new local tests passed under NumPy 2.3.5. Covered shot isolation (including repeated shot labels), exact duplicate removal, non-mutation, time limits, invalid timestamps and IDs, and agreement with untiled fusion at tile sizes 1, 7 and 128 (absolute tolerance 1e-6 for numeric maps, exact source-map equality).

```bash
python -m unittest discover -s tests -p test_plvr_evidence.py -v
```

This increment reduces the size of intermediate fusion working arrays, not the memory footprint of full inputs and outputs. No measured RAM/VRAM gain or video-quality gain is claimed. Decoded-frame hashes detect exact duplicates only; shot IDs, alignment and visibility weights must be supplied by upstream processing. Complete provenance, subpixel registration, natural-video validation and full-pipeline integration remain open. The original taskbook statuses and default restoration path are unchanged.

## Increment 4 — bounded video integration and measured non-promotion

2026-12-09: `restore_video.py` exports SDR video/audio and frame-level provenance.
`neural/video_pipeline.py` connects DIS forward/backward registration, confidence,
shot isolation, deduplication and tiled robust RGB fusion. Explicit scene/script
ranges remain metadata; no cross-shot semantic retrieval is implemented.

The new 144-frame synthetic suite compares bicubic, the archived aligned method
and scene fusion. Fusion improves mean PSNR over archived aligned but fails
mean temporal parity and bicubic fidelity, so it remains opt-in. The command
defaults to bicubic. See [measurements](../reports/temporal-quality.json) and
[research review and usage](SCENE_RESTORATION.fa.md). No T01–T32 acceptance
status, trained model or real-film validation is claimed.
