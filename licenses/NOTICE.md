# Third-party model and architecture notices

Model checkpoints are downloaded separately and are not committed or redistributed
as part of this source repository. A checksum records exact bytes fetched from the
listed upstream on 2026-12-10; it is not a publisher-signed authenticity statement.

## BasicSR

`neural/architectures.py` adapts the RRDB architecture in
[`basicsr/archs/rrdbnet_arch.py`](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/archs/rrdbnet_arch.py),
from BasicSR, with the upstream Apache License 2.0 retained in
`BasicSR-LICENSE.txt`. Changes remove the training initialization and registry,
fix the model to the verified x2 checkpoint, and use PyTorch's pixel-unshuffle.
No BasicSR training code or dataset is bundled.

## Real-ESRGAN

The optional `RealESRGAN_x2plus.pth` model comes from the
[official v0.2.1 release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1).
The upstream repository's BSD 3-Clause license, copyright 2021 Xintao Wang,
is retained in `RealESRGAN-LICENSE.txt`. Upstream model metadata and research
papers remain authoritative for training provenance. The source integration
does not grant rights to any input footage.

## FSRCNN TensorFlow

The optional frozen graph comes from
[`Saafke/FSRCNN_Tensorflow`](https://github.com/Saafke/FSRCNN_Tensorflow/tree/6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d),
whose Apache License 2.0 is retained in `FSRCNN-LICENSE.txt`.
The graph is evaluated with the existing OpenCV compatibility adapter; no
TensorFlow runtime is required.

## OpenMMLab BasicVSR / MMagic

`neural/basicvsr_architecture.py` adapts the BasicVSR and SPyNet definitions,
flow warp, pixel-shuffle pack and residual block from
[MMagic commit 0a560bba9b79ebe78574e1d4cbbdd0e798e63568](https://github.com/open-mmlab/mmagic/tree/0a560bba9b79ebe78574e1d4cbbdd0e798e63568).
Copyright (c) OpenMMLab. All rights reserved. The upstream Apache 2.0 license
and its included notices are retained in `MMagic-LICENSE.txt`.

Changes remove framework registration, logging, training initialization and
implicit weight loading, substitute the no-normalization Conv/ReLU and
BaseModule wrappers used by this architecture, and support one-frame windows
without an empty SPyNet batch. The separate backend bounds the input window,
tiles spatial inputs, and explicitly reduces native 4× predictions to 2×.
The registered checkpoint comes from the official OpenMMLab BasicVSR download
listed in its model zoo; no checkpoint is bundled in this repository.

These are notices for the indicated third-party components, not a new license
grant for the rest of the CinemaRestore repository.
