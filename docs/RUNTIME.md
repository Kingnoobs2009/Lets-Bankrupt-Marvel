# Installation, runtime checks and measurement

Use Python 3.11 or newer and install FFmpeg plus ffprobe on `PATH`. The CPU
package installs NumPy, SciPy and headless OpenCV without requiring PyTorch:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
cinemarestore doctor
cinemarestore restore input.mp4 output.mp4
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.
`python -m cinemarestore` provides the same commands if the installed executable
directory is not on `PATH`. Running `cinemarestore restore --help` displays the
video command's current options. The installed wheel includes the restoration
and benchmark modules, so the command can run outside the repository directory.

`cinemarestore doctor --json --output runtime.json` writes a new diagnostic
report. It tests dependency imports, DIS optical flow, FFmpeg/ffprobe execution,
the H.264 and AAC encoders, and the optional PyTorch/CUDA installation. Optional
neural import capabilities are reported separately. `--require-cuda` gives a
nonzero exit code when CUDA is unavailable, even if the CPU runtime works. The
doctor does not load a model, download weights, or certify image quality.

## Measure the real video path

CPU measurements work without an accelerator:

```bash
cinemarestore profile input.mp4 measured.mp4 --method bicubic
```

This writes the video, its usual restoration/provenance sidecars, and
`measured.profile.json`. The profile contains the source/output/report hashes,
frame count, dimensions, elapsed time and end-to-end throughput. CPU runs record
`cuda: null`; zero GPU memory is never substituted for a measurement.
Choose an `.mkv` output for lossless RGB FFV1, or `.mp4` for a viewing copy.
`--audio first|all|none` and `--fps` expose the same choices as restoration.
For a full-frame neural reference, `--tile 0` disables spatial tiling and can
use substantially more memory; the CPU fusion tile retains a valid size.

For GPU runs, install a PyTorch build compatible with the **actual** GPU and
driver, following the [official selector](https://pytorch.org/get-started/locally/).
The optional package dependency is `python -m pip install '.[neural]'`.
Obtain the registry-verified model as described in [MODELS.md](MODELS.md), then:

```bash
cinemarestore models
cinemarestore fetch-model realesrgan-x2plus --directory models
cinemarestore doctor --require-cuda
cinemarestore profile input.mp4 gpu-measured.mp4 \
  --preset configs/rtx-32gb.json \
  --weights models/RealESRGAN_x2plus.pth
```

The preset is a **provisional 32 GiB budget**, not a claim about a particular
RTX 6000 variant's specifications. Explicit options override the JSON values.
The preset selects FP32, 128-pixel working tiles and a 32-pixel halo as starting
settings; they are not validated throughput or visual-quality recommendations.

For the optional learned temporal backend, fetch `basicvsr-reds4-x2` and override
the method while keeping FP32:

```bash
cinemarestore fetch-model basicvsr-reds4-x2 --directory models
cinemarestore profile input.mp4 temporal-measured.mp4 \
  --preset configs/rtx-32gb.json --method basicvsr-reds4-x2 \
  --weights models/basicvsr_reds4_20120409-0e599677.pth --radius 2
```

This BasicVSR integration accepts CPU/CUDA FP32 only and at most five shot-local
source frames. Its native 4× output is area-reduced to 2×; it is not a native 2×
checkpoint or a cinema-specific trained model. The same profiling limits apply.

GPU timing is synchronized and covers a single complete run including model
loading, decoding and encoding. The report records the detected GPU, available
memory, and both peak tensor allocation and peak allocator reservation. The
allocator budget gate uses reserved bytes because allocation alone excludes
the caching allocator's retained memory. This gate excludes CUDA driver/context
memory and other processes, so passing it does not guarantee that the total
board use fits the budget. The meanings of these measurements follow the
[PyTorch CUDA memory documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management).
CUDA requests fail when unavailable; they never fall back silently to CPU.

The CPU RSS statistic is the process-lifetime high-water mark supplied by the
operating system. The child statistic is a maximum, not simultaneous aggregate
FFmpeg memory. Use a fresh CLI process for comparable measurements. The profile
does not claim peak host RAM for a single stage and does not establish restored
detail, lack of hallucination, or temporal stability.

Existing output videos, sidecars and profile reports are never replaced. Choose
a new output basename for each run. Exit code `3` from the profile command means
the run completed but exceeded the specified PyTorch allocator budget; the
outputs and measurements remain available for diagnosis.

The installed model listing and fetch commands work outside the source checkout.
Only `fetch-model` performs a network request. It checks the registry's exact
byte count and SHA256 before publishing a checkpoint, and refuses to replace an
existing mismatched file.

## Run the engineering gate

```bash
python scripts/validate_release.py --output reports/local-validation
python scripts/validate_release.py --output reports/local-quality \
  --include-experimental-quality
```

Each command creates a new report directory and retains the command logs. The
required CPU gate checks the runtime, unit/integration suite, motion controls
and idealized known-phase controls. The optional synthetic quality suite records
the experimental method's promotion decision independently. Add
`--require-quality` to make failing promotion criteria fail the command as well.
Passing the CPU gate does not complete the archived T01–T32 research program.

CI builds a wheel, runs installed commands outside the checkout, and executes
the CPU gate on Python 3.11 and 3.12 with the small pinned FSRCNN checkpoint.
A separate Python 3.12 job installs CPU-only PyTorch, verifies all three checkpoints,
requires spatial and temporal actual-checkpoint tests without skips, checks video/profiling
integration, and exports a two-frame sample through each learned backend. The
download receipts, runtime records and test logs are retained as CI artifacts.
It does not claim a GPU run or a real-footage quality pass. The package metadata follows the
[Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).
