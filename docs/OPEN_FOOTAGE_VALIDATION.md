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
