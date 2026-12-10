# Open-footage paired validation fixture

This fixture uses three short video-only extracts from **Tears of Steel (2012)**,
a live-action/VFX film by the Blender Foundation. Its reference is the decoded
compressed public release. The low-resolution observation is a controlled 2×
area downsample. This is a useful real-image-content control, not a physical
screen/cinema recording or a pristine camera-master benchmark.

## Attribution and source

**Tears of Steel (2012) — (CC) Blender Foundation | mango.blender.org; directed by
Ian Hubert.** Film license: [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
The official [project About page](https://mango.blender.org/about/) identifies
the film and license. The compressed source is the
[official Blender 720p MOV](https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov).

Changes in this fixture: short extracts, 93-pixel black bars above/below,
8-bit RGB FFV1 encoding, 2× area-downsampled observations and restored comparison
outputs. No soundtrack is used. The adjacent download-directory `copyright.txt`
explicitly concerns the separate original soundtrack and is not the license
evidence for the video excerpts.

Keep the attribution, license link and modification description with derivative
comparison files. Neither Blender nor the film's creators endorse this project.

## Fixed source selection

| Clip | Source start | First source frame at 24 fps | Frames | Content |
| --- | ---: | ---: | ---: | --- |
| `tos-060` | 60 seconds | 1440 | 16 | Scientist close-up and brightly lit props |
| `tos-195` | 195 seconds | 4680 | 16 | Three-person interior with hand/body motion |
| `tos-345` | 345 seconds | 8280 | 16 | Face and optical device close-up with fine edges |

These intervals were fixed before scoring model outputs. No inference parameters
were adjusted based on their reference-frame scores. The excerpts all have one
independent source group, `blender-tears-of-steel-2012`. Therefore the evaluator
does **not** invent a confidence interval from 48 correlated frames or treat the
three shots as three independent films. Upstream models may have seen this film;
training-set independence is not established. Manifests use the `validation`
split, not a claim of unseen test data.

The source's filename says 720p, but probing finds an active image of **1280×534
at 24 fps**. The fixture preserves that aspect ratio and pads to a 1280×720
canvas. LR is 640×360. Evaluation selects `roi: [0, 93, 1280, 534]` from every
reference, baseline and candidate before its standard four-pixel crop. Black
bars do not improve scores. A 720-line canvas does not establish 720-line detail.

The original release lacks explicit color tags. Its fixed FFmpeg decode defines
the reference pixels. The FFV1 encoder requests RGB/full range and BT.709 tags;
the actual metadata, including any omitted tags, is recorded rather than
assuming color management has been proved.

## Reproduce the fixture

```bash
python benchmark/prepare_validation.py data/validation-tos --download \
  --report reports/local-tos/provenance.json
```

Remote acquisition requires the explicit `--download` flag, verifies an official
resource of at most 400 MB with HTTP-range support, then uses FFmpeg seeks to
decode only the selected short excerpts. The current source resource is
372,178,639 bytes; the three stored reference extracts total about 16.7 MB.
The whole movie is not saved. A server may transfer more compressed bytes than
the resulting excerpts, but no multi-gigabyte master is requested.

Alternatively supply an already downloaded local copy:

```bash
python benchmark/prepare_validation.py data/validation-tos \
  --source /path/to/tears_of_steel_720p.mov \
  --report reports/local-tos/provenance.json
```

An existing fixture is never overwritten. `--reuse` checks its dimensions and
frame counts and records its hashes; it does not independently authenticate
existing media against the remote source. Use a fresh provenance/report path for another run.
Container encoders may vary metadata such as file IDs across runs, so both file
SHA-256 and decoded RGB-frame SHA-256 are stored. With remote seeks the full
source SHA-256 is explicitly unavailable; its ETag is only server metadata.

The committed [provenance report](../reports/validation-tos-provenance.json)
records actual acquisition metadata, commands, source timestamps, hashes,
dimensions, frame counts, versions and limitations. Video files live in ignored
`data/` and are not included in the repository.

## Run and compare fixed models

Produce baseline outputs named `tos-060-bicubic.mkv`, `tos-195-bicubic.mkv`,
`tos-345-bicubic.mkv` in the fixture directory. Candidate names use the same stem
with `-fsrcnn-x2.mkv` or `-realesrgan-x2plus.mkv`. The preparation command creates
one evaluation manifest per candidate and an optional scene-fusion manifest.
Models are run on `*-input.mkv` only; no reference goes into restoration.

```bash
python benchmark/evaluate_video.py data/validation-tos/evaluate-fsrcnn-x2.json \
  --output reports/local-tos/fsrcnn-quality.json
python benchmark/evaluate_video.py data/validation-tos/evaluate-realesrgan-x2plus.json \
  --output reports/local-tos/realesrgan-quality.json
```

The [committed FSRCNN evaluation manifest](validation-tos-fsrcnn.json) also
contains repository-relative fixture paths. See [evaluation documentation](EVALUATION.md)
for metric definitions, timing contracts, active-region selection and bootstrap
interpretation. Model weights and exact inference configurations are recorded by
the restoration command's own sidecar reports.

The 48 frames cover short motion and lighting examples only. Long-sequence
stability, unobserved scenes, physical display capture, independent pretrained
data and target-GPU performance remain separate gates. Do not select or promote
a restoration default merely because one control improves.

## First measured comparison: FSRCNN x2

The fixed, official-weight FSRCNN candidate was compared with bicubic on all 48
frames, scoring only the active image. Its mean PSNR improved by **0.260906 dB**,
while SSIM decreased by **0.000659** and motion-compensated reference error
increased by **0.0001881**. The simpler uncompensated temporal error decreased
by 0.0001213. RGB MAE increased by 0.0002706 and chroma MAE by 0.0001010.
Different metrics therefore give a mixed result, not a blanket
quality win. One close-up (`tos-345`) loses 0.247246 dB; the other two gain
0.389945 and 0.640020 dB. Visibility coverage is approximately 94.9–98.3%.

The [complete FSRCNN report](../reports/open-footage-fsrcnn-quality.json) records
per-clip metrics and hashes. Its source-group confidence intervals are `null`
because there is only one film. No task status or restoration default is
promoted by these measurements.

## Complete fixed comparison: three methods, three excerpts

All three Real-ESRGAN outputs finished with the same preselected CPU FP32,
tile-128/halo-32 configuration. No model, tile, precision, crop or evaluator
setting was fitted to these reference scores. All three methods therefore have
48 output frames from the same three observations. The evaluator source hash,
reference hashes, baseline hashes and all baseline scores agree exactly between
the FSRCNN and Real-ESRGAN reports.

| Mean active-image metric | Better | Bicubic | FSRCNN x2 | Real-ESRGAN x2+ |
| --- | --- | ---: | ---: | ---: |
| Luma PSNR (dB) | Higher | 44.134382 | 44.395288 | 36.405798 |
| SSIM | Higher | 0.988605 | 0.987946 | 0.959734 |
| Luma MAE | Lower | 0.00352165 | 0.00373427 | 0.00925032 |
| RGB MAE | Lower | 0.00422310 | 0.00449366 | 0.01144344 |
| Chroma MAE | Lower | 0.00236622 | 0.00246726 | 0.00652955 |
| High-frequency MAE | Lower | 0.01213760 | 0.01311959 | 0.01952802 |
| Temporal reference MAE | Lower | 0.00418862 | 0.00406735 | 0.00846262 |
| Motion-compensated reference MAE | Lower | 0.00279950 | 0.00298758 | 0.00575214 |

FSRCNN has a mixed result. Real-ESRGAN regresses on all eight measured metrics
in each of these three excerpts. Its mean PSNR delta is **−7.728584 dB**, with
per-clip deltas **−6.973054**, **−6.585123** and **−9.627575 dB**. Mean
motion-compensated error increases by **0.00295264**. No default-method promotion
is justified by this comparison.

This finding concerns one fixed, relatively clean area-downsampled condition
from one compressed film. It does not rank the models across arbitrary natural
degradations, establish unseen-film generalization, or measure preference in a
blind perceptual study. The confidence intervals remain `null` because the three
excerpts are one independent source group. Source primaries/transfer remain
untagged, as already documented; the Real-ESRGAN outputs introduce no additional
timing, geometry or known color-tag mismatch in this comparison.

The [complete Real-ESRGAN report](../reports/open-footage-realesrgan-quality.json)
contains every score and file hash. Its [repository-relative manifest](validation-tos-realesrgan.json)
can reproduce the same evaluation after regenerating the fixture and outputs.

## Actual CPU runtime records

The [runtime report](../reports/open-footage-runtime.json) embeds all **nine
original profiler records and nine original restoration records**, unchanged,
plus their file hashes. Input media, output media and restoration-report hashes
were verified against the files before aggregation. Each run contains 16 frames;
the total is 48 unique source frames and 144 output frames across the methods.

| Method | Total CPU end-to-end time for 48 frames | Aggregate throughput | Recorded model settings |
| --- | ---: | ---: | --- |
| Bicubic | 7.853790 s | 6.111699 frames/s | CPU; no learned model |
| FSRCNN x2 | 12.338122 s | 3.890381 frames/s | CPU FP32; tile 128; halo 8 |
| Real-ESRGAN x2+ | 971.251761 s | 0.049421 frames/s | CPU FP32; tile 128; halo 32 |

Throughput is total frames divided by the sum of actual end-to-end elapsed
times, not the arithmetic mean of per-run FPS. These short runs include model
initialization, decoding, restoration and encoding. Process caches and host
load can differ, so this is not a warmed steady-state or full-length benchmark.
Reported RAM figures are process-lifetime high-water RSS; child maxima do not
measure simultaneous aggregate RAM and must not be added to self RSS.

Every recorded run used CPU and reports no CUDA measurement. These numbers do
not predict RTX 6000 speed, VRAM occupancy, or whether the provisional 32 GiB
budget passes. The exact model identities, weight hashes, backend versions,
configuration and measured values remain available in the embedded records.

## Render a viewable comparison

After all three baseline, FSRCNN and Real-ESRGAN outputs exist:

```bash
python benchmark/render_comparison.py reports/local-tos/CinemaRestore-comparison.mp4 \
  --data-dir data/validation-tos
```

The renderer refuses to start if a required input is missing. It checks matching
native dimensions, frame counts and presentation timestamps before aligning the
four views. Each panel is the **same center 640×360 crop at 1:1 output pixels**
from a 1280×720 reference/output canvas. The panels are not resized. Labels stay
outside the image pixels, and no numerical quality scores are drawn over crops.

The silent H.264 CRF14 viewing copy is 1280×960 at 6 fps. All 48 source frames
are shown once at quarter speed, with no interpolation. A two-second introduction
and six-second source/license card make the full comparison **16 seconds**.
The license, creator credit, full official source URL and modifications are also
embedded in the MP4 metadata. It describes one film and three short excerpts;
the crop montage is not a full-cinema restoration or quantitative benchmark.

`--clips tos-060` explicitly selects one excerpt for internal QA. An optional
`--poster path.png` writes one lossless PNG for layout inspection. The first-shot
QA run verified that every panel in that poster equals its native source crop
pixel for pixel. MP4 is a lossy viewing copy and is never used for metric scoring.
