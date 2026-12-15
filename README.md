<div align="center">

# LET'S BANKRUPT MARVEL

![Animated Loki-inspired pixel art: a coffee-powered terminal and the 360p to 720p research target](assets/loki-pixel-motion.svg)

### CinemaRestore AI · The pixels strike back.

**Marvel has billions. We have Python, mathematics, AI, coffee and absolutely no patience.**

![Status: Research](https://img.shields.io/badge/status-research-orange)
![Input: 360p](https://img.shields.io/badge/input-360p-blue)
![Target: 720p](https://img.shields.io/badge/target-720p-green)
![Coffee: Critical](https://img.shields.io/badge/coffee-critical-brown)

**English** · [فارسی](docs/i18n/README.fa.md) · [Deutsch](docs/i18n/README.de.md) · [Español](docs/i18n/README.es.md)

</div>

> Hollywood has render farms. We have a terminal, a suspicious amount of caffeine, and a personal disagreement with blurry pixels.

They have entire studios, thousands of specialists, billion-dollar contracts and supercomputers. We have Python, mathematics, AI, coffee, a GPU on life support and confidence with absolutely no financial backing.

As far as we're concerned, this is a perfectly fair fight.

## Trained 2× refiners · 0.3.0.dev1

Two temporal luminance models now run through the same video pipeline as the
existing backends. Training saves an atomic recovery checkpoint each epoch.
Use the [Persian installation and training guide](docs/REFINER.fa.md) and
[paired results](docs/REFINER_RESULTS.fa.md). This branch includes both [trained models](models/),
their training receipts and recovery states, the [original procedural pairs](data/train-v2/)
and the [installable wheel](dist/). See [START.fa.md](START.fa.md) for a quick start.
Open `RESULTS.fa.html` locally to compare the four evaluation sets offline.

```bash
python -m pip install .  # install a compatible PyTorch build separately
python -m cinemarestore.dataset_forge forge --output data/fresh --synthetic-fill 28 --width 384 --height 216 --fps 12 --frames 16 --seed 1200
cinemarestore train-refiner --dataset data/fresh --output models/new.pt --texture --epochs 32 --steps 240 --batch-size 6 --patch 28 --dev-count 7 --seed 241215
cinemarestore restore input.mp4 output.mkv --method refiner-x2 --weights models/new.pt --allow-unvalidated --audio all
```

The second model improved spatial scores on short controlled examples. Motion
errors still increased in some shots. For a more conservative correction use
`--method refiner-detail-x2` with the same v2 weights. This mode suppresses
low-frequency luminance shifts and reduces changes in low-contrast areas.
See the [Sintel control](docs/SINTEL_VALIDATION.md) for a separate source
selected before this comparison. Bicubic remains the default. The release
check supports `--require-no-skips` when all optional models are available.

## Why are we doing this?

Apparently, Hollywood has a budget for everything except releasing movies sooner. When a pixel disappears, Marvel probably schedules a meeting. We write another algorithm.

Because waiting is boring. Because a blurry frame might contain more information than it appears to. Because a billion-dollar budget should not be a prerequisite for interesting research.

**CinemaRestore AI** is a research project investigating how to restore degraded video, including authorized recordings of cinema screens, and how to recover detail from low-resolution footage. Our initial target is 360p → 720p, with an emphasis on fidelity rather than merely making the picture look sharper.

We want to push video restoration beyond ordinary upscaling. The revolution is the ambition; the benchmark is the judge. And no, bankrupting Marvel is not an actual business plan. It is the joke that got us into the lab.

## Our philosophy: pixels before promises

- **Recover before generating.** The original footage is evidence, not an inconvenience to paint over.
- **A frame is not an island.** The missing detail might be hiding in neighboring frames.
- **Consensus is a clue, not proof.** Multiple models can hallucinate the same thing.
- **Only fix what needs fixing.** Keep trustworthy structure, color and motion intact.
- **Never call an invention a recovery.** Separate observed, reconstructed and inferred details.
- **The benchmark gets the last word.** If the clever model loses to a simple baseline, the clever model goes back to the lab.

## Hollywood vs. us

| Resources | Hollywood | Us |
|---|---|---|
| Budget | Billions | Please don't ask about our bank balance |
| Infrastructure | Render farms | A laptop under pressure |
| Investors | Major corporations | The local coffee shop |
| Patience | Years | Approximately zero |
| Plan B | Increase the budget | Increase the number of Python loops |
| Confidence | High | Financially unjustifiable |

Our GPU, unfortunately, has no voting rights.

## Research objectives

The aim is not merely to resize video. We want evidence-backed 2× reconstruction, improved temporal stability, selective restoration, traceable uncertainty, and reproducible comparisons against the strongest available baseline. Read the [detailed architecture and acceptance goals](docs/RESEARCH_GOALS.md). The animation represents a research target, not a live benchmark.

## The research architecture

```mermaid
flowchart TD
    A[Authorized degraded video] --> B[Immutable source + shot boundaries]
    B --> C[Multi-frame alignment and subpixel recovery]
    B --> D[Layer analysis: edges, geometry, color, light]
    B --> E[Temporal tracking and object memory]
    C --> F[Evidence-weighted regional fusion]
    D --> F
    E --> F
    F --> G[Selective texture and neural restoration]
    G --> H[Independent verification]
    B --> H
    H -->|Reject or refine| F
    H -->|Accept| I[720p target + provenance and uncertainty]
```

This is the **proposed research direction**, not a claim that every block has already shipped.

| Research track | Approach |
| --- | --- |
| Multi-frame recovery | Up to 20 aligned observations per region; robust fusion and examination of large disagreements |
| Structural recovery | Multiple edge detectors, soft consensus, cross-layer corrections |
| Progressive restoration | Recover structure, color, illumination and texture while preserving original evidence |
| Reference selection | Swap candidate frames when measured evidence or reconstruction improves |
| Texture retrieval | Prefer the same object in the same footage; constrain external reference texture transfer |
| Temporal memory | Bidirectional reconstruction, occlusion masks, adaptive reset and residual updates |
| Generative refinement | Optional, localized, confidence-aware reconstruction of uncertain regions |
| Verification | Re-degradation, independent evaluation, provenance, uncertainty and rollback |
| Semantic research | Treat licensed references and public descriptions as hypotheses, not visual ground truth |

## Standing on the shoulders of giants (and arguing with their benchmarks)

Research inspiration, not a claim of integrated dependencies or endorsement:

- [Google multi-frame super-resolution](https://research.google/pubs/handheld-multi-frame-super-resolution/) — complementary subpixel observations.
- [BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus) and [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR) — temporal propagation, alignment and pre-cleaning.
- [VRT](https://github.com/JingyunLiang/VRT) — video restoration transformer.
- [SeedVR](https://github.com/ByteDance-Seed/SeedVR) and [Upscale-A-Video](https://arxiv.org/abs/2312.06640) — generative restoration and temporal consistency.
- [EdgeConnect](https://github.com/knazeri/edge-connect) and [SRNTT](https://github.com/ZZUTK/SRNTT) — structural guidance and texture transfer.
- [NVIDIA RTX Video SDK](https://developer.nvidia.com/rtx-video-sdk) — practical enhancement reference.

## Receipts, not hype

Snapshot from the supplied project archive, **2026-12-01**. The detail pilot evaluated 20 synthetic test clips (120 frames) with native 720p references; metrics were computed on luminance. These are not results on a full theatrical film.

| Method | PSNR ↑ | SSIM ↑ | High-frequency error ↓ | Temporal error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Bicubic | 26.062 | 0.7511 | 8.118 | 12.695 |
| Aligned multi-frame fusion | **26.426** | **0.7853** | **7.500** | **11.637** |
| Full experimental CNN fusion | 26.231 | 0.7546 | 8.113 | 12.478 |

The aligned baseline gained 0.364 dB over bicubic. A subsequent motion-inverse experiment on a separate nine-clip subset lost to the previous aligned method by 0.261 dB and was rejected for production. We publish failures because deleting an inconvenient number does not improve the pixels.

**Reality check:** 720p output dimensions are not proof of recovered 720p detail. Stable, authentic restoration at that quality is still a research goal. The proposed PLVR architecture is not fully integrated.

The existing taskbook has 32 tasks: T01–T04 passed their recorded criteria, T05 is blocked, T06 failed its gate, and T07–T32 remain pending in the archived status file.

## Latest development — PLVR research preview

- New [robust regional fusion prototype](neural/plvr_fusion.py) for up to 20 already aligned observations; five local unit tests passed.
- New [standalone motion-inverse controls](benchmark/motion_inverse_controls.py); duplicate fallback, cut isolation, adjoint and occlusion assertions passed.
- Published [motion-inverse metrics](reports/motion-inverse/summary.json) and [T06 metrics](reports/T06/report.json), including failed gates.
- See [implementation progress and remaining integration gates](docs/PLVR_PROGRESS.md). This is an isolated prototype, not a verified 720p engine.

- **Increment 2:** [shot-local evidence selection and tiled fusion](neural/plvr_evidence.py) — up to 20 unique decoded frames, original frame-index mapping and bounded spatial working tiles. [Five additional local tests](tests/test_plvr_evidence.py) passed; this is not yet a full video or VRAM benchmark.

- **Increment 3:** [directional PSF operator](neural/directional_psf.py) and [blind phase-holdout selection](benchmark/psf_blind_select.py). A known-PSF upper bound improved from 33.224 to 34.893 dB on six new synthetic scenes. Without the true PSF, selection improved from 33.616 to 33.809 dB on 12 separate synthetic scenes, winning four; it correctly chose no blur in six no-blur controls. See the [known-PSF report](README-directional-psf.fa.md) and [blind-selection report](README-psf-blind-select.fa.md). These are small synthetic controls, not evidence of restoration on Doomsday footage; no production path was changed.

## Runnable restoration preview — 2026-12-10

The project now has an installable, end-to-end video path, three checksum-verified
pretrained models, lossless output, explicit audio alignment, independent video
evaluation and actual CPU profiling. This section describes the **0.2.0 research preview**.
The full T01–T32 trained temporal reconstruction program is still incomplete;
see the [current completion ledger](CURRENT_STATUS.json) and
[Persian implementation/remaining-work review](docs/COMPLETION.fa.md).

| Method | Actual implementation | Default / scope |
| --- | --- | --- |
| `bicubic` | Conservative 2× RGB interpolation | Default; does not recover missing detail |
| `scene-fusion` | Shot-local DIS alignment, visibility weighting and robust fusion | Experimental; failed overall quality promotion |
| `fsrcnn-x2` | Verified pretrained FSRCNN, CPU OpenCV DNN, tiled luminance inference | Opt-in spatial neural method |
| `realesrgan-x2plus` | Verified pretrained RRDB x2, PyTorch CPU/CUDA, tiled RGB inference | Opt-in perceptual spatial model; not temporally trained |
| `basicvsr-reds4-x2` | Verified BasicVSR v1 + learned SPyNet flow, up to five shot-isolated frames; native 4× area-reduced to 2× | Opt-in trained temporal baseline; FP32; not BasicVSR++ |

### Install and run

Use Python 3.11+ and install FFmpeg/ffprobe on `PATH`:

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install .
cinemarestore doctor
cinemarestore restore input.mp4 output.mp4 --progress

# Actual pretrained CPU model; downloading is an explicit separate operation.
cinemarestore fetch-model fsrcnn-x2
cinemarestore restore input.mp4 fsrcnn.mp4 \
  --method fsrcnn-x2 --weights models/FSRCNN_x2.pb

# Lossless RGB FFV1, all audio tracks, and normalized CFR provenance.
cinemarestore restore input.mp4 archival.mkv --audio all
```

The CPU package does not require PyTorch. The historical `requirements.txt`
includes optional PyTorch; `requirements-cpu.txt` and `pip install .` are the
small CPU installation. OpenCV is pinned below 5 because the frozen FSRCNN graph
requires its TensorFlow importer. Neural inference never downloads weights
implicitly and refuses a missing or mismatched checkpoint.

MP4 is an H.264/AAC viewing output. MKV preserves the processed 8-bit RGB pixels
losslessly with FFV1 and uses FLAC for selected audio. Original files and existing
outputs are protected. Every completed run includes `.report.json` and
`.frames.jsonl` sidecars with hashes, method/model settings, shot IDs, normalized
frame timestamps and evidence support. Audio is aligned to the first video
presentation, including sources with delayed audio or shifted absolute clocks.
CFR conversion is explicit and can duplicate/drop variable-rate source frames.
See [media contracts and limitations](docs/VIDEO_IO.md).

### Models, target GPU and measurements

The [model guide](docs/MODELS.md) records exact official URLs, SHA256 identities,
licenses, tile geometry and device/precision contracts. It explains how to
install the appropriate PyTorch build and fetch Real-ESRGAN. The provisional
32 GiB configuration is executable:

```bash
cinemarestore fetch-model realesrgan-x2plus
cinemarestore doctor --require-cuda
cinemarestore profile input.mp4 measured.mp4 \
  --preset configs/rtx-32gb.json \
  --weights models/RealESRGAN_x2plus.pth
```

A CPU run has been measured; a CUDA run has **not** been measured in this
environment. GPU requests fail when CUDA is unavailable. The profile records the
actual detected hardware and peak PyTorch allocated/reserved memory when run on
a CUDA host. A 32 GiB budget is a provisional constraint, not a claim about an RTX
6000 variant. See [runtime and profiling](docs/RUNTIME.md).

### Reproduce quality evidence

```bash
python scripts/validate_release.py --output reports/local-validation \
  --include-experimental-quality
python benchmark/model_quality.py --help
python -m benchmark.evaluate_video paired-test.json \
  --output reports/local-evaluation/test.json
```

The evaluator reads previously rendered reference, baseline and candidate files
symmetrically. It checks geometry, frame counts and timestamps; reports spatial,
reference-relative temporal and motion-compensated errors; and keeps real and
synthetic populations separate. Related shots share one statistical source
group. It does not expose HR to inference or promote a model automatically.
Read the [evaluation contract](docs/EVALUATION.md).

New evidence includes [actual pretrained CPU execution](reports/pretrained-smoke.json)
and the [12-clip / 144-frame pretrained synthetic comparison](reports/pretrained-synthetic-quality.json).
These results did not justify changing the default method. Historical metrics
above remain archived observations from their original environments, not values
to subtract from the new runtime's scores.

The [licensed live-action/VFX control](docs/OPEN_FOOTAGE_VALIDATION.md) adds
three 16-frame excerpts from one source film, with fixed area downsampling and
the same active-picture evaluation region for every method. Its
[FSRCNN results](reports/open-footage-fsrcnn-quality.json),
[Real-ESRGAN results](reports/open-footage-realesrgan-quality.json) and
[measured CPU runtimes](reports/open-footage-runtime.json) remain separate from
the synthetic controls. A reproducible four-panel viewing copy uses identical
1:1 center crops and slowed playback; its compressed pictures are not the metric
inputs. These are limited controlled degradations, not captured cinema footage.

The [BasicVSR comparison](reports/basicvsr-synthetic-quality.json) uses its own
predeclared six-clip subset. [Upstream source parity](reports/basicvsr-source-parity.json)
and [65 passing local tests](reports/release-engineering.json) establish execution
correctness within their tested scope; they do not establish a general quality win.

### Project map

| Path | Purpose |
| --- | --- |
| [restore_video.py](restore_video.py) | Streaming MP4/MKV export and media/provenance checks |
| [cinemarestore/](cinemarestore/) | Installed CLI, diagnostics, actual run profiling |
| [neural/](neural/) | Verified spatial and temporal model backends and experimental reconstruction |
| [benchmark/](benchmark/) | Synthetic controls, pretrained regression suite, paired-video evaluation |
| [CURRENT_STATUS.json](CURRENT_STATUS.json) | Current implementation and unresolved acceptance gates |
| [TASK_STATUS.json](TASK_STATUS.json) | Preserved historical T01–T32 decisions |
| [Taskbook (Persian)](CinemaRestore_Neural_Restoration_Taskbook_FA.md) | Full research acceptance criteria |
| [Research goals](docs/RESEARCH_GOALS.md) | Proposed PLVR architecture and release gates |

The older `run_model.py` VRT adapter still requires its separately verified
upstream source/checkpoint. It is not the installed default video command. The
full historical archive is not reproduced by adding the new execution path.
Scene/script labels remain metadata, not neural scene understanding. BasicVSR has upstream pretrained temporal weights; no custom
CinemaRestore network has been trained by this increment.

## Join the pixel rebellion

We welcome research ideas, criticism, failed experiments and reproducible pull requests. You do not need a Hollywood budget to make a useful contribution.

1. Pick a problem: alignment, blur estimation, patch fusion, edge recovery, temporal stability, texture retrieval, uncertainty or efficiency.
2. Open an issue describing the hypothesis, expected benefit and how to test it.
3. Keep the experiment isolated; compare against bicubic and the strongest relevant baseline on the same held-out clips.
4. Report quality, failure cases, runtime, memory and provenance. Do not silently change the default path.

A bug report with a reproducible failure is worth more than a thousand lines of impressive-looking code. Stars are welcome. Evidence is better.

## Rights, safety and independence

Use footage you own, have permission to process or that is appropriately licensed. This project is not a service for obtaining or distributing unauthorized recordings of copyrighted films. Do not upload leaked movies or restricted reference assets to the repository. Review third-party code, model and dataset licenses before integration or redistribution. Use trusted checkpoints and verify their provenance.

No affiliation with Marvel, Disney or NVIDIA is claimed. The repository name is satire, not an allegation or a real plan to harm a company. No top-level code license was identified in the supplied archive; choose and add one before representing the project as licensed open source.

---

## A message to Marvel

You have billions, thousands of employees and entire render farms. We have GitHub, coffee, a dying GPU and absolutely nothing to lose.

You underestimated the internet's most dangerous combination: bored programmers, too much free time and an unreasonable amount of confidence.

**Keep your billions. We'll keep our algorithms.**

**See you in the benchmarks. Not at the box office.**

*Dear Marvel, it's nothing personal. Your release schedule just annoyed the wrong programmers.*

**Less waiting. More research. Fewer blurry pixels.**

*Hollywood, relax. Our GPU is already overheating.*
