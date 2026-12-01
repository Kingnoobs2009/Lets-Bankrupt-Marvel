# CinemaRestore AI — Research architecture and acceptance goals

**Status:** experimental research, not a finished consumer upscaler. The initial target is a 2× spatial reconstruction from degraded 360p input to a 720p output. This does not imply true 720p information recovery.

## Objectives

| Priority | Objective | How to measure it |
|---|---|---|
| P0 | Recover observed detail before generating anything | Compare PSNR, SSIM, high-frequency error and edge accuracy on paired held-out video |
| P0 | Preserve the scene, geometry and original colors | Measure alignment, structure and color error; retain the immutable source |
| P0 | Avoid temporal flicker, ghosts and detail drift | Measure motion-compensated temporal error on visible regions and inspect fast motion/cuts |
| P0 | Separate evidence from guesses | Store source frame IDs, confidence and provenance per reconstructed region |
| P1 | Adapt to blur, noise, screen artifacts and compression | Benchmark each degradation class separately |
| P1 | Restore only damaged regions | Compare masked restoration against full-frame processing and the strongest baseline |
| P1 | Make experiments reproducible | Save configs, seeds, dependencies, metrics, runtime, memory and negative results |
| P2 | Explore 20-frame regional fusion and texture retrieval | Ablate each addition on the same held-out split |
| P2 | Reduce computational cost | Measure peak RAM/VRAM and latency with overlap-tiled or sequential processing |

## Proposed pipeline

```mermaid
flowchart TD
    A[Authorized input and immutable frames] --> B[Shot boundaries and degradation estimates]
    B --> C[Multi-frame alignment and subpixel evidence]
    B --> D[Edges and layered structure]
    B --> E[Tracking and dynamic memory]
    C --> F[Local robust fusion]
    D --> F
    E --> F
    F --> G[Reference selection and texture matching]
    G --> H[Optional selective neural restoration]
    H --> I[Independent verification]
    A --> I
    I -->|Reject| F
    I -->|Accept| J[720p output with confidence and provenance]
```

1. Preserve original frames and metadata; never overwrite evidence.
2. Select observations by scene, local match quality, sampling diversity and visibility. Twenty frames are an experimental maximum, not a mandatory window.
3. Align observations and reconstruct with a degradation-aware observation model. Do not equate mean averaging with recovering subpixel frequencies.
4. Use a soft edge consensus and repair only uncertain layers. Preserve details that survive in the source.
5. Prefer references from the same object and shot; external reference textures and public descriptions are hypotheses, never proof.
6. Maintain temporal state with cut resets, occlusion handling and confidence decay.
7. Use generative restoration only when evidence-based methods are insufficient, label generated details and keep a conservative fallback.
8. Require independent evaluation against a strong baseline. Re-degradation consistency is necessary but cannot uniquely establish the missing high-frequency detail.

## Milestones

- Existing prototype: five-frame alignment and fusion, small CNN detail pilot, and known-phase/inverse-imaging controls.
- Next: calibrated degradation estimates, robust reference selection, adaptive regional fusion and better motion validation.
- Later: layered restoration, object memory, texture bank, uncertainty/provenance maps and selective generative refinement.
- Release gate: improved fidelity on a fresh held-out set, no material temporal degradation, reproducible tests, documented limitations and license review. No numeric quality target is a measured achievement until independently evaluated.

## Evidence already recorded

On 20 synthetic clips, the aligned fusion baseline reached 26.426 dB PSNR against 26.062 dB bicubic. The CNN pilot reached 26.231 dB. The subsequent inverse experiment on a separate nine-clip subset lost to the aligned baseline by 0.261 dB and was rejected for production. See the archived reports for scope and limitations.

Use only owned, authorized or appropriately licensed footage. Do not upload unauthorized cinema recordings or unreviewed external weights. This project is independent; its name and pixel art are satire.
