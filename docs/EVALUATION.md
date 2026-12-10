# Paired video evaluation

`benchmark/evaluate_video.py` measures two **already rendered outputs** against
one matched reference. It does not call a restoration model, select inference
parameters, register images, resize frames, duplicate frames or normalize FPS.
The reference therefore stays outside the inference path. Preparing registered
reference footage remains the caller's responsibility.

This command provides tooling for real-footage validation. Adding the command
does not mean real footage, GPU performance or a research task has passed.

## Run

Install `requirements-cpu.txt` and FFmpeg/ffprobe. Create a JSON manifest; paths
are relative to that manifest's directory, and absolute local paths also work:

```json
{
  "schema_version": 1,
  "split": "test",
  "selection_frozen": true,
  "training_groups": ["training-scene-01"],
  "selection_groups": ["validation-scene-01"],
  "clips": [
    {
      "id": "moving-scene-01",
      "group": "independent-capture-01",
      "scope": "real",
      "reference": "reference/moving-scene-01.mkv",
      "baseline": "baseline/moving-scene-01.mkv",
      "candidate": "candidate/moving-scene-01.mkv",
      "cuts": [48, 96]
    },
    {
      "id": "moving-scene-02",
      "group": "independent-capture-02",
      "scope": "real",
      "reference": "reference/moving-scene-02.mkv",
      "baseline": "baseline/moving-scene-02.mkv",
      "candidate": "candidate/moving-scene-02.mkv",
      "cuts": []
    }
  ]
}
```

These are example paths, not included footage or a claim that those captures
exist. Use `"scope": "synthetic"` for generated test clips. Evaluation never
infers origin from an extension or filename. In a mixed manifest, both the
aggregate and separate real/synthetic results are reported.

```bash
python benchmark/evaluate_video.py paired-test.json \
  --output reports/local-evaluation/test.json
python -m unittest discover -s tests -p test_evaluation.py -v
```

`--crop 4` excludes the same four-pixel spatial border from both outputs.
`--bootstrap-samples 2000` and `--seed 1907` are reproducible defaults. An existing
report is never replaced. A failed clip rejects the evaluation and creates no
success report.

## Required data contracts

Reference, baseline and candidate must have identical decoded dimensions,
average FPS and sample aspect ratio. Every decoded frame must have a valid,
strictly increasing presentation timestamp. Every timestamp is compared after
subtracting that file's first timestamp. Native quantization tolerance is the
sum of the reference/output timebase ticks, plus two microseconds of text
rounding. Both the current timestamp and the subtracted first timestamp can
have rounding error. If that allowance exceeds one tenth of the frame interval,
the clocks are explicitly rejected as too coarse; the evaluator does not claim
fine synchronization from insufficient timing precision. The actual tolerance
for each output is recorded. This permits matching fractional-FPS MKV/MP4 files
whose container clocks have different precision while rejecting meaningful
timestamp shifts; it never resamples either video. Frame counts and timestamp
counts must match. A known
color-tag mismatch is rejected. Missing tags are recorded as unknown.

The current evaluator requires a positive average-rate tag, so a VFR container
with an unknown rate is rejected. If VFR has valid matching average-rate tags,
its actual frame timestamps still have to match: an average alone is insufficient.
No decode-time `fps` filter hides missing or duplicated frames.

For letterboxed material, an optional per-clip `"roi": [x, y, width, height]`
selects the same active image rectangle from all three decoded videos before
metrics and motion estimation. This must be fixed from source geometry, never
chosen after inspecting candidate errors. The report retains full decoded
dimensions and the ROI dimensions. For a 1280×534 image padded to 1280×720,
`"roi": [0, 93, 1280, 534]` excludes the black bars; the regular four-pixel crop
then applies inside that rectangle. Nothing is resized.

Inputs are SDR decoded as 8-bit RGB. HDR and display-rotation metadata are
rejected. These are comparison previews, not an HDR or color-managed cinema
master evaluation. Matching dimensions, tags and timestamps cannot prove that
the video content is correctly registered. Check correspondence before scoring.

Cuts are explicit, sorted, unique frame indices with zero-based numbering.
Index `48` excludes the temporal pair from frame 47 to 48. Cuts outside the
decoded frame range fail validation. There is no auto-cut detector in evaluation;
the same declared boundaries apply to both outputs.

## Metrics and their limits

Images are converted to luma in `[0, 1]` with coefficients
`[0.299, 0.587, 0.114]`. They remain in decoded signal space; this is not physical
linear-light radiometry. RGB and chroma errors are measured separately so an
approximately isoluminant color cast cannot hide behind good luma scores.
Metrics are:

| Metric | Better | Definition |
| --- | --- | --- |
| `psnr_db` | Higher | Mean per-frame luma PSNR; exact identity is capped at 120 dB so JSON stays finite |
| `ssim` | Higher | Mean local SSIM using an 11×11 Gaussian window, sigma 1.5, constants 0.01² and 0.03² |
| `luma_mae` | Lower | Mean absolute luma error |
| `rgb_mae` | Lower | Mean absolute error across decoded RGB channels |
| `chroma_mae` | Lower | Mean absolute error of `RGB − luma`; this is not a perceptual Delta E metric |
| `high_frequency_mae` | Lower | Mean absolute difference between output and reference Laplacians |
| `temporal_reference_mae` | Lower | Mean absolute change of reconstruction error between consecutive frames, excluding cuts |
| `motion_compensated_reference_mae` | Lower | Mean absolute change of reconstruction error after warping the previous error into the current reference frame, on visible pixels |

For a prediction `P`, reference `R`, error `E = P − R`, and reference-derived
warp `W`, the compensated quantity is `abs(E[t] − W(E[t−1]))`. True reference
motion or lighting changes are not themselves restoration errors. The simpler
uncompensated measure is also retained because a flow mask may exclude difficult
regions.

Motion is estimated from **reference frames only**, using forward/backward DIS
MEDIUM. Candidate and baseline share the exact same warp and visibility mask.
Visibility requires coordinates in bounds, forward/backward cycle error at most
one pixel, and reference photometric residual at most 0.12. This is a heuristic,
not an occlusion oracle or calibrated confidence probability. Strong lighting
changes can reduce visibility. The report therefore includes the valid-pixel
fraction and number of pairs/pixels used. A clip with no eligible temporal pairs
has `null` temporal metrics, not a misleading zero. Exact identity has zero
reconstruction and temporal errors, including constant scenes.

Do not optimize a model using a test reference. Declare a `validation` split for
model/parameter selection, then freeze the choice before a separate `test` run.
The evaluator detects overlap with declared training/selection source groups;
it cannot discover undisclosed data usage. `selection_frozen` records the user's
declaration, not an independent audit.

## Paired confidence intervals

Every reported delta is **candidate minus baseline**. Positive PSNR/SSIM deltas
favor the candidate; negative error deltas favor the candidate. Keep these signs
in mind when reading intervals.

Clips from one original scene/capture share a `group`, even when they are
different crops, degradation levels or consecutive excerpts. The command first
averages paired clip deltas inside each group, then bootstraps independent
source groups with equal weight. This avoids treating thousands of adjacent
frames or related clips as thousands of independent samples. Identical
reference-file hashes assigned to different groups are rejected.

The report includes a 95% percentile bootstrap interval, group count, clips used
and clips lacking each metric. Fewer than two groups produces no interval. A
small number of groups still gives weak evidence; bootstrapping cannot create
dataset diversity. Real and synthetic populations receive separate summaries so
one cannot conceal regression in the other.

No result automatically promotes a model or closes T01–T32. Inspect per-clip
failures, fidelity, temporal behavior, visibility coverage and independent
confidence intervals together. These measurements do not establish true 720p
detail, preference in a blind visual test, or generalization to arbitrary films.
The JSON records file hashes, manifest and evaluator source hashes, versions, elapsed time and the
complete metric contract. A candidate identical to its reference file is flagged
as a self-comparison instead of being presented as restoration evidence.

## Primary API references

- [FFprobe documentation](https://ffmpeg.org/ffprobe.html): stream metadata,
  frame metadata and structured writers.
- [OpenCV DISOpticalFlow documentation](https://docs.opencv.org/4.x/de/d4f/classcv_1_1DISOpticalFlow.html):
  optical-flow presets and parameters. The metric and visibility thresholds
  above are this project's explicit evaluation choices, not a claim that DIS
  supplies ground-truth motion.
