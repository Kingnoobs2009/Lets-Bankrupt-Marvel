# Verified pretrained 2× inference

The video pipeline can now run **actual pretrained models** from three explicit,
verified local checkpoints. All remain opt-in. FSRCNN and Real-ESRGAN operate on
one frame. BasicVSR uses learned bidirectional propagation within an isolated
window of up to five frames. These are not verified blind cinema restoration,
learned semantic scene memory, or proof of authentic 720p detail. Bicubic remains
the default until independent evaluation justifies promoting a candidate.

| Model ID | Processing | Dependencies | Devices | Checkpoint |
| --- | --- | --- | --- | --- |
| `fsrcnn-x2` | Learned luminance; bilinear chroma; 2× output | CPU dependencies, OpenCV 4.x DNN | CPU FP32 | 38,973 bytes |
| `realesrgan-x2plus` | RRDB x2 RGB; 23 blocks; EMA weights | CPU dependencies plus PyTorch | CPU FP32 or CUDA FP32/FP16 | 67,061,725 bytes |
| `basicvsr-reds4-x2` | SPyNet + BasicVSR recurrence; native 4× explicitly area-reduced to 2× | CPU dependencies plus PyTorch; no MMCV/DCN | CPU or CUDA FP32 | 25,229,171 bytes |

## Install and fetch explicitly

```bash
python -m pip install .
cinemarestore fetch-model fsrcnn-x2
python restore_video.py input.mp4 fsrcnn.mp4 --method fsrcnn-x2 --weights models/FSRCNN_x2.pb
```

For a source checkout without installation, `python scripts/fetch_models.py MODEL`
provides the same explicit download operation. `cinemarestore models` lists the
registry without network access.

The CPU dependency range is `opencv-python-headless>=4.8,<5`: OpenCV 5.1 removed
the TensorFlow graph importer used by this frozen graph. Import failures provide
an actionable error rather than silently switching models.

For Real-ESRGAN, install the PyTorch build suitable for the machine following the
[official installation instructions](https://pytorch.org/get-started/locally/).
The backend needs PyTorch, not torchvision or the full BasicSR package. A CPU
installation can be made with:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
cinemarestore fetch-model realesrgan-x2plus
python restore_video.py input.mp4 rrdb.mp4 --method realesrgan-x2plus --weights models/RealESRGAN_x2plus.pth --device cpu --tile 128
```

On an actual CUDA host with a matching PyTorch build:

```bash
python restore_video.py input.mp4 rrdb-cuda.mp4 --method realesrgan-x2plus --weights models/RealESRGAN_x2plus.pth --device cuda --tile 128 --precision fp32
```

FP16 is explicitly selectable on CUDA. It is not assumed to be numerically
equivalent to FP32, and needs validation on the target GPU before production use.
No CUDA device, speed or 32 GiB memory claim is inferred from CPU testing.

### Checkpoint identity

| Model | SHA256 |
| --- | --- |
| FSRCNN x2 | `366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c` |
| RealESRGAN x2plus | `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb` |
| BasicVSR REDS4 | `0e59967787d309cee4f126c38e08ec644ca35933430996a7014954a45e373a31` |

The registry records the source URL, exact size, digest, architecture and license.
FSRCNN's URL is pinned to a Git commit. Real-ESRGAN uses the official release
asset and a pinned digest. These hashes were checked against downloaded upstream
bytes on 2026-12-10; they are reproducibility pins, not publisher signatures.
Weights are not committed. Running restoration never fetches weights implicitly.
Downloads use a temporary file, reject size/hash changes, and publish without
overwriting an existing path. Existing incorrect checkpoints require a new path
or an explicit user correction.

PyTorch checkpoints are loaded with `weights_only=True`, and the state dictionary
must match the fixed architecture exactly. The backend verifies the exact byte
buffer passed to the loader. No dynamic source or arbitrary model plugin is
loaded by this path. See the [third-party notices](../licenses/NOTICE.md).

## Memory and tile behavior

`--tile` is the input tile's core side length. A halo is added around it to reduce
edge artifacts. FSRCNN uses an eight-pixel default halo, with a six-pixel minimum
covering its receptive field. Real-ESRGAN uses a 32-pixel default halo. Its much
larger receptive field means tiled results can differ from full-frame inference;
check those differences on representative footage. The report states that
limitation. Use `--halo` to increase context if needed.

Only one model input tile and its activations are on the chosen compute device at
a time; the final frame is assembled on CPU. The model weights remain resident.
CPU memory still includes the full decoded input and 2× output, and FFmpeg has
its own buffers. This is bounded spatial model inference, not a fixed total-memory
guarantee. `--tile 0` explicitly requests full-frame inference and removes that
spatial activation bound.

The RRDB input is padded to even dimensions and tile origins align with the
pixel-unshuffle grid. This prevents a one-pixel tile offset from swapping sampling
phases. Output is cropped to exactly twice the original dimensions, including
odd input sizes. Halo pixels are discarded after inference; an output pixel is
written once. Nonfinite neural output or wrong dimensions abort the run.

CUDA allocation failures tell the caller to reduce the tile. The backend does
not silently change the device, model, or numeric precision. Each output report
records the actual device, precision, tile, halo, model identity and framework.

## Integration API

```python
from neural.sr_backend import create_backend

backend = create_backend(
    'fsrcnn-x2', 'models/FSRCNN_x2.pb',
    device='cpu', tile=128, halo=None, precision='fp32',
)
output = backend.enhance(rgb_uint8)  # HWC RGB -> exactly 2H × 2W RGB uint8
backend.reset()                     # stateless, safe at a shot boundary
metadata = backend.metadata()
```

FSRCNN and Real-ESRGAN operate on the original current frame. BasicVSR receives
original frames within the same shot. No neural method feeds previously restored
RGB output back into the input stream. Scene descriptions continue to be metadata,
not neural conditioning.

## Bounded temporal inference with BasicVSR

```bash
cinemarestore fetch-model basicvsr-reds4-x2
cinemarestore restore input.mp4 temporal.mkv --method basicvsr-reds4-x2 --weights models/basicvsr_reds4_20120409-0e599677.pth --radius 2 --tile 128 --device cpu --precision fp32
```

This checkpoint is the official OpenMMLab BasicVSR REDS4 model, including its
trained SPyNet. Both recurrent directions use the original 30 residual blocks.
The inference adaptation requires only PyTorch; it does not depend on MMCV,
MMEngine or compiled deformable convolutions. Loading strips the documented
`generator.` prefix and strictly checks all 316 state tensors.

The native network predicts **4×** frames. This integration explicitly averages
each 2×2 block of native float output to deliver **2×**, then clips and quantizes.
This conversion is recorded in every model report. It is not a native 2× model
or a model trained for blind cinema degradations.

`enhance_window(frames_uint8_NHWC, anchor_index)` accepts one to five frames.
The stream must isolate shots and limit radius to two. Each call recomputes
forward and backward features inside that window; no recurrent state survives
between calls or shots. This bounds history but differs from full-shot recurrent
inference. A one-frame window uses empty flow sequences without introducing
duplicated evidence. Spatial patches smaller than 64 pixels are explicitly
reflection-padded and cropped. Tiled flow and recurrence are approximate relative
to full-frame inference; the halo does not make them identical.

Only FP32 is supported initially, including on CUDA. CPU execution has been
verified. CUDA and 720p temporal throughput still require measurement on the
target machine. Source parity was measured before the 4× to 2× adaptation:

```bash
python -m unittest discover -s tests -p test_temporal_backend.py -v
python benchmark/verify_basicvsr_source.py --upstream /path/to/mmagic-checkout --output reports/local-basicvsr/source-parity.json
python benchmark/temporal_model_quality.py --output reports/local-basicvsr/quality.json
```

The verifier requires the exact upstream files from commit
`0a560bba9b79ebe78574e1d4cbbdd0e798e63568`, checks their SHA256 values before
executing selected definitions, and compares actual pretrained inference to the
unmodified upstream forward methods with minimal framework wrappers. The
[recorded source parity report](../reports/basicvsr-source-parity.json) gives
zero float32 output difference for three independent frames and four
mirror-extended frames, all 64×64, on CPU. This validates the adaptation's
computations in those controls, not image quality or GPU behavior.

The separate temporal quality runner predeclares six existing regression clips:
clean/noise/cut, both published seeds, all 12 frames each. That subset was chosen
before observing metrics because of measured CPU cost. It does not evaluate the
suite's blur, lighting or occlusion cases and makes no automatic promotion.

## Verification

```bash
python -m unittest discover -s tests -p test_model_backend.py -v
```

The suite checks checksum rejection before parsing, explicit download cleanup,
existing-file protection, spatial coverage, odd-size geometry and sampling phase,
invalid output rejection, dependency isolation, and device/precision validation.
If the pinned weights are present it also executes the actual trained FSRCNN
and RRDB checkpoints, checking deterministic CPU output and FSRCNN tile seams.
Those integration tests report a skip when their optional checkpoint/dependency
is absent; skipped tests are not evidence of model execution.

The [CPU smoke report](../reports/pretrained-smoke.json) records actual runs of
both pinned checkpoints, including odd-size output, runtime and tile differences.
It does not measure video quality. The existing synthetic regression suite can
also be run through all four production methods:

```bash
python benchmark/model_quality.py --output reports/local-model-quality/report.json --torch-threads 2
```

The [recorded run](../reports/pretrained-synthetic-quality.json) used all 12 fixed
clips and 144 frames, without parameter tuning or a reduced neural subset:

| Method | Mean luma PSNR (dB) ↑ | Temporal reference MAE ↓ |
| --- | ---: | ---: |
| Bicubic | 28.6461 | 0.040982 |
| Scene fusion | 28.5731 | 0.040112 |
| FSRCNN x2 | 28.5887 | 0.040838 |
| Real-ESRGAN x2plus | 24.8261 | 0.048406 |

None satisfies a general fidelity-and-temporal promotion over bicubic on this
suite. These are previously published synthetic fixtures with 72×48 inputs,
not an unseen test set or a representative film dataset. The figures use
OpenCV 4.14 and quantized production outputs for every method, so compare
methods **within this report**, not as a gain over archived reports from a
different runtime/baseline. Independent real-video evaluation remains necessary.

## Primary upstream references

- [FSRCNN TensorFlow source and frozen graphs](https://github.com/Saafke/FSRCNN_Tensorflow/tree/6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d)
- [Real-ESRGAN inference model selection](https://github.com/xinntao/Real-ESRGAN/blob/a4abfb2979a7bbff3f69f58f58ae324608821e27/inference_realesrgan.py)
- [Official Real-ESRGAN model zoo](https://github.com/xinntao/Real-ESRGAN/blob/a4abfb2979a7bbff3f69f58f58ae324608821e27/docs/model_zoo.md)
- [BasicSR RRDB architecture](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/archs/rrdbnet_arch.py)
- [PyTorch restricted checkpoint loading](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
