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

## Runnable video preview — 2026-12-09

A bounded-window SDR video command now exports 2x MP4, first-track audio, a JSON report and per-frame shot/scene provenance. Install FFmpeg/ffprobe and `requirements-cpu.txt`, then run:

```bash
python restore_video.py input.mp4 output.mp4
# Experimental motion-aware fusion (not promoted by the quality gates):
python restore_video.py input.mp4 experiment.mp4 --method scene-fusion --context scene-context.json
python benchmark/video_demo.py reports/local-demo
```

Bicubic remains the new command's conservative default. On 12 new synthetic clips (144 frames), scene fusion reached 28.442 dB versus archived aligned 28.283 and bicubic 28.511; it did **not** pass every fidelity/temporal gate. See the [complete measurements](reports/temporal-quality.json) and [implementation, research comparison and limitations (Persian)](docs/SCENE_RESTORATION.fa.md). No movie-quality, effective-720p-detail or GPU/VRAM claim is made. Scene/script labels are supplied metadata, not neural scene understanding. The archived T01–T32 decisions remain unchanged.

## Getting started

**Public research preview:** the core experimental Python modules, VRT and FSRCNN adapters, known-phase control, taskbook and archived reports are published. The complete historical archive, datasets, model weights and remaining benchmark scripts are not included. The historical neural pipeline is not a turnkey converter; the separate CPU video preview above is runnable without weights.

Open the repository folder in VS Code. Use Python 3.12; install the appropriate PyTorch build for your hardware. The idealized synthetic test requires no external footage or checkpoint.

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python benchmark/phase_control.py reports/local-phase-control
```

The phase control was re-run locally: 16.057 dB bicubic / repeated-frame control, 48.723 dB known-phase inverse. This is an idealized test of complementary samples, not a result on real cinema footage.

| Path | Purpose |
| --- | --- |
| [neural/](neural/) | Experimental reconstruction, degradation and model adapters |
| [benchmark/phase_control.py](benchmark/phase_control.py) | Reproducible known-phase control |
| [TASK_STATUS.json](TASK_STATUS.json) | Archived T01–T32 status and acceptance gates |
| [Taskbook (Persian)](CinemaRestore_Neural_Restoration_Taskbook_FA.md) | Archived neural research plan |
| [Detail pilot report](README-detail-pilot.fa.md) | Methodology and measured results |
| [Motion-inverse report](README-motion-inverse.fa.md) | Latest archived inverse experiment; not all reproduction files published |
| [Directional PSF pilot](README-directional-psf.fa.md) | Reproducible known-blur synthetic upper bound |
| [Blind PSF selection](README-psf-blind-select.fa.md) | Held-out low-resolution selection and independent synthetic evaluation |
| [Research goals](docs/RESEARCH_GOALS.md) | Proposed PLVR architecture and release gates |

`run_model.py` requires separately obtained, verified VRT source and weights. The full benchmark commands in the archived reports refer to the original archive, not all of which is published here. No trained weights or film footage are distributed in this preview.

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
