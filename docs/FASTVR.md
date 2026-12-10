# Experimental FastVR backend

Upstream: https://github.com/chenxx89/FastVR (Apache-2.0 code).
Weights: https://huggingface.co/chenxx89/FastVR (review model and dependency licenses separately).

Install upstream in an isolated CUDA Python environment following its README.
Record the upstream commit and checkpoint hashes before benchmarking. No weights
are redistributed by CinemaRestore.

Run from the installed CinemaRestore environment:

```bash
python -m cinemarestore.fastvr_backend input.mp4 output.mp4 \
  --python /absolute/path/to/fastvr-env/bin/python \
  --checkpoint /absolute/path/to/checkpoints/FastVR
```

The adapter uses 2x output, 720-pixel processing short edge, streaming,
denoise tiling and low-memory mode by default. It checks dimensions, decoded
frame count and average FPS before publishing. Audio and per-frame timestamps
are not independently validated by this adapter. Do not treat it as a
replacement for the existing verified media pipeline.

GPU acceptance pending: compare against bicubic and existing models on identical
360p inputs, measuring reference fidelity, motion-compensated temporal error,
face/text preservation, runtime and peak VRAM. Test shot cuts and long clips.
The 32 GB target is provisional. No CUDA execution or quality improvement is
claimed. Keep the existing default unchanged.
