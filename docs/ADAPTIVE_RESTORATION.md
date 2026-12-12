# CinemaRestore: Experimental external engines + Dialogue Guidance

**Integration patch, not a merged repository release.** Add the two Python modules to the existing `cinemarestore/` package and the test file to `tests/`. All new engines are **opt-in**, not a replacement for validated defaults. The core package can remain CPU-only; each external model runs in its own Python environment.

## External backends

* `seedvr2`: requires a compatible **SeedVR2 standalone CLI** checkout (`inference_cli.py`) and installed weights. This is **not** ByteDance's original `torchrun` CLI. Confirm the exact standalone fork and model license before installing.
* `flashvsr_plus`: the official FlashVSR+ checkout, installed in its own CUDA environment with models in `ckpts/`. The adapter pads 360p inputs rather than cropping away image content, runs the upstream CLI, then crops the double-resolution result to exact 720p. It publishes only after checking decoded frame count, FPS and size.
* `realbasicvsr`: the official RealBasicVSR checkout plus model checkpoint, config and legacy MMEditing dependencies. It runs the upstream x4 model, then reduces its output to x2 with Lanczos.

Example:

```bash
python -m cinemarestore.external_engines seedvr2 input.mp4 output.mp4 \
  --upstream /opt/SeedVR2-CLI --python /opt/seedvr2/bin/python --dry-run
python -m cinemarestore.external_engines flashvsr_plus input.mp4 output.mp4 \
  --upstream /opt/FlashVSR_Plus --python /opt/flashvsr/bin/python --preset base
python -m cinemarestore.external_engines realbasicvsr input.mp4 output.mp4 \
  --upstream /opt/RealBasicVSR --python /opt/realbasic/bin/python \
  --checkpoint /opt/RealBasicVSR/checkpoints/RealBasicVSR.pth
```

Output audio is remuxed from the input and encoded to AAC. This integration only validates average FPS and decoded frame counts, **not per-frame PTS alignment or lip-sync**. Do not treat it as release-ready. FlashVSR+ has upstream 128-divisible output constraints. Run on original source clips and inspect boundary artifacts. RealBasicVSR has legacy dependency constraints. CUDA execution has not been verified in this delivery.

## Dialogue / text guidance

Optional environment:

```bash
pip install faster-whisper easyocr opencv-python-headless
python -m cinemarestore.dialogue_guidance input.mp4 --output dialogue.json \
  --language fa --ocr-langs en
```

Produces `dialogue.json` with timestamped transcribed speech, word timestamps, volume-based **delivery cues**, video OCR boxes with timestamps, and suggested restoration strengths (`preserve_lips`, `temporal_strength`, `detail_strength`). Produces a readable `dialogue.srt` subtitle draft too. Set `--skip-ocr` or `--skip-asr` when appropriate. **These are advisory settings only; the current backends do not yet consume the timeline.** Acoustic energy does *not* establish emotions; there is no claim of precise emotion detection. Review ASR/OCR manually before using subtitles. No neural network modifies or rewrites spoken dialogue.

## Quality and deployment gates

1. Lock upstream model revisions and hash model weights; review code and model licenses.
2. CUDA smoke-test 360p -> exact 720p; test sound, A/V sync, full-frame preservation, fades and shot boundaries.
3. Compare against CinemaRestore bicubic/FSRCNN/BasicVSR on reference video with PSNR, SSIM and motion-compensated temporal error, plus face and OCR preservation.
4. Evaluate tail latency and GPU peak memory on the actual GPU (32 GB is provisional).
5. Implement consumption of `dialogue.json` by a conservative adaptive selector and user-approved subtitle rendering. Do not turn subjective acoustic cues into uncontrolled changes of scene content.

## NEW: Dialogue-driven scene routing (implemented and locally tested)

`cinemarestore/adaptive_restoration.py` now **consumes** the `dialogue.json` produced
by `dialogue_guidance.py`, detects hard shot cuts with FFmpeg, chooses an **opt-in**
engine on each shot, runs it, and assembles one MP4 with the original source
soundtrack remuxed/re-encoded. It retains the original subtitles as metadata only;
it does not paint/rewrite the words or change original speech. Plans are machine-
readable (`*.plan.json`) and are generated even for `--plan-only` runs.

Safety policy: speech above 3.4 words/sec, energetic speech, or any observed
OCR text near a shot defaults that **whole shot** to bicubic. A normal shot may
use your explicitly enabled preferred external neural engine. A profile (`normal`,
`motion_safe`, `text_safe`) is recorded; **it is not a learned style/emotion
controller** and does not silently change undocumented upstream weights.
This deliberately prioritizes avoiding invented details over claiming maximum quality.

```bash
# 1) Analyze sound and on-screen text (optional ASR/OCR dependencies required).
python -m cinemarestore.dialogue_guidance input.mp4 \
    --language fa --ocr-langs en --output dialogue.json

# 2) Inspect shot decisions WITHOUT loading any model checkpoints.
python -m cinemarestore.adaptive_restoration input.mp4 output.mp4 \
    --guidance dialogue.json --engines bicubic,fastvr,flashvsr_plus \
    --prefer fastvr --plan-only

# 3) Safest end-to-end output using only FFmpeg and the same guidance.
python -m cinemarestore.adaptive_restoration input.mp4 output.mp4 \
    --guidance dialogue.json --engines bicubic

# 4) Only after installing upstream model environments and checkpoints,
#    opt into the model for non-protected shots.
python -m cinemarestore.adaptive_restoration input.mp4 output.mp4 \
    --guidance dialogue.json --engines bicubic,fastvr --prefer fastvr \
    --engine-config runtimes.json
```

Sample `runtimes.json` (absolute executable and checkpoint paths required):

```json
{
  "fastvr": {
    "python": "/opt/fastvr/bin/python",
    "checkpoint": "/opt/checkpoints/FastVR",
    "low_memory": "on"
  },
  "flashvsr_plus": {
    "python": "/opt/flashvsr/bin/python",
    "upstream": "/opt/FlashVSR_Plus",
    "preset": "base"
  },
  "realbasicvsr": {
    "python": "/opt/realbasic/bin/python",
    "upstream": "/opt/RealBasicVSR",
    "checkpoint": "/opt/RealBasicVSR/checkpoints/RealBasicVSR.pth"
  },
  "seedvr2": {
    "python": "/opt/seedvr2/bin/python",
    "upstream": "/opt/SeedVR2-CLI"
  }
}
```

For hand-verified shot boundaries, pass `--scenes cuts.json` containing e.g.
`[0, 72, 141, 300]` (frame indices). For no scene detection, specify
`--no-scene-detect`. Scene detection uses FFmpeg hard-cut scores and may miss
fades/dissolves. Input must be CFR; VFR is rejected. Current implementation
checks dimensions, decoded frame counts and nominal FPS, but **not full PTS /
A/V lip-sync parity** or model-based restoration quality. Model checkpoints,
CUDA execution and live neural validation remain pending.

Local smoke tests:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

Tests include synthetic multiple scene output, hard-cut detection, text safety,
rapid/energetic dialogue routing, and strict opt-in. No model checkpoint is
required to run these tests.
