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

The adapter requests streaming, denoise tiling, a processing short edge of
720 pixels and 2× output. Low-memory mode defaults to on. The isolated
interpreter path is preserved even if it is a virtual environment symlink.

Use one progressive SDR video stream with constant frame timing. The adapter
checks every decoded presentation timestamp, frame count, exact rational
rate and dimensions. Variable timing and nonzero candidate start times are
rejected. All source audio tracks are aligned to the first source video frame
and transcoded to AAC. Candidate audio is discarded. Existing outputs are
never replaced. These checks do not establish perceptual lip sync or quality.

Run the CPU adapter tests without upstream weights or CUDA with
`python -m unittest discover -s tests -p test_fastvr_backend.py -v`.

GPU acceptance pending: compare against bicubic and existing models on identical
360p inputs, measuring reference fidelity, motion-compensated temporal error,
face/text preservation, runtime and peak VRAM. Test shot cuts and long clips.
The 32 GB target is provisional. No CUDA execution or quality improvement is
claimed. Keep the existing default unchanged.
