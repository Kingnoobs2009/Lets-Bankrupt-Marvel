"""Optional pretrained 2x inference with explicit memory and device contracts.

The default video method remains bicubic. These are single-frame models, not
temporally trained restoration, semantic memory or a claim of recovered detail.
"""
from dataclasses import asdict
import hashlib
import io
import re

import numpy as np

from neural.model_registry import get_model_spec, verify_weights


def _validate_rgb(rgb):
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 1:
        raise ValueError('expected nonempty HWC uint8 RGB input')
    return image


def _tiled_enhance(rgb, enhance_patch, *, tile, halo, alignment=1, scale=2):
    """Evaluate one spatial tile at a time; assemble only on CPU.

    Align extended tile origins to the model's sampling lattice. This matters
    for pixel-unshuffle: an odd tile offset otherwise changes phase and pixels.
    Crop the halo instead of blending duplicate reconstructions.
    """
    image = _validate_rgb(rgb)
    h, w = image.shape[:2]
    pad_h, pad_w = (-h) % alignment, (-w) % alignment
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    ph, pw = image.shape[:2]
    step = tile or max(ph, pw)
    output = np.empty((ph * scale, pw * scale, 3), np.uint8)
    for top in range(0, ph, step):
        bottom = min(top + step, ph)
        for left in range(0, pw, step):
            right = min(left + step, pw)
            y0 = max(0, top - halo) // alignment * alignment
            x0 = max(0, left - halo) // alignment * alignment
            y1 = min(ph, ((bottom + halo + alignment - 1) // alignment) * alignment)
            x1 = min(pw, ((right + halo + alignment - 1) // alignment) * alignment)
            patch = enhance_patch(np.ascontiguousarray(image[y0:y1, x0:x1]))
            expected = ((y1 - y0) * scale, (x1 - x0) * scale, 3)
            if not isinstance(patch, np.ndarray) or patch.dtype != np.uint8 or patch.shape != expected:
                raise ValueError(f'invalid neural output: expected uint8 RGB {expected}')
            output[top * scale:bottom * scale, left * scale:right * scale] = patch[
                (top - y0) * scale:(bottom - y0) * scale,
                (left - x0) * scale:(right - x0) * scale]
    return np.ascontiguousarray(output[:h * scale, :w * scale])


class _Backend:
    def __init__(self, model_id, *, device, tile, halo, precision):
        self.spec = get_model_spec(model_id)
        if type(tile) is not int or (tile != 0 and tile < 8):
            raise ValueError('model tile must be 0 (full frame) or an integer >= 8')
        if type(halo) is not int or halo < 0:
            raise ValueError('model halo must be a nonnegative integer')
        self.device, self.tile, self.halo, self.precision = device, tile, halo, precision

    def reset(self):
        """Single-frame inference carries no restored history across cuts."""

    def close(self):
        """No background workers or subprocesses are owned by this backend."""

    def metadata(self):
        return {**asdict(self.spec), 'device': self.device, 'precision': self.precision,
                'tile': self.tile, 'halo': self.halo,
                'temporal_model': False, 'experimental': True,
                'tiling': 'halo cropped, CPU output assembly; 0 means unbounded full-frame inference',
                'quality_status': 'opt-in; no promotion over bicubic or real-film restoration claim'}


class FSRCNNBackend(_Backend):
    def __init__(self, weights_path, *, device='cpu', tile=128, halo=8, precision='fp32'):
        super().__init__('fsrcnn-x2', device=device, tile=tile, halo=halo, precision=precision)
        if device != 'cpu' or precision != 'fp32':
            raise ValueError('FSRCNN backend supports CPU FP32 only; use realesrgan-x2plus for CUDA')
        if tile and halo < 6:
            raise ValueError('FSRCNN tiled inference requires halo >= 6 input pixels')
        verify_weights('fsrcnn-x2', weights_path)
        from neural.fsrcnn_compat import FSRCNN
        self.model = FSRCNN(weights_path, 2)

    def enhance(self, rgb):
        return _tiled_enhance(rgb, self.model.enhance, tile=self.tile, halo=self.halo)

    def metadata(self):
        return {**super().metadata(), 'backend': 'OpenCV DNN',
                'input_color': 'RGB; model operates on Y and bilinearly scales Cr/Cb',
                'tile_equivalence': 'finite receptive-field halo; test permits 1/255 rounding variation'}


class RealESRGANBackend(_Backend):
    def __init__(self, weights_path, *, device='cpu', tile=128, halo=32, precision='fp32'):
        super().__init__('realesrgan-x2plus', device=device, tile=tile, halo=halo, precision=precision)
        if not isinstance(device, str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) is None:
            raise ValueError('device must be cpu, cuda, or cuda:N')
        if precision not in ('fp32', 'fp16') or (device == 'cpu' and precision != 'fp32'):
            raise ValueError('CPU supports fp32; CUDA supports explicit fp32 or fp16')
        if tile and halo < 8:
            raise ValueError('Real-ESRGAN tiled inference requires halo >= 8; default is 32')
        verify_weights('realesrgan-x2plus', weights_path)
        try:
            import torch
        except ImportError as error:
            raise RuntimeError('Real-ESRGAN requires the optional PyTorch dependency; install a CPU or CUDA build') from error
        self.torch = torch
        self.torch_device = torch.device(device)
        if self.torch_device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable; select cpu or install a compatible CUDA PyTorch build')
            if self.torch_device.index is not None and self.torch_device.index >= torch.cuda.device_count():
                raise ValueError('CUDA device index is out of range')
        # Verify the exact byte buffer passed to the restricted deserializer.
        with open(weights_path, 'rb') as handle:
            checkpoint_bytes = handle.read()
        if hashlib.sha256(checkpoint_bytes).hexdigest() != self.spec.sha256:
            raise ValueError('checkpoint changed after verification')
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or 'params_ema' not in checkpoint:
            raise ValueError('expected RealESRGAN_x2plus params_ema checkpoint')
        from neural.architectures import RRDBNetX2
        self.model = RRDBNetX2()
        self.model.load_state_dict(checkpoint['params_ema'], strict=True)
        self.dtype = torch.float16 if precision == 'fp16' else torch.float32
        self.model = self.model.eval().to(device=self.torch_device, dtype=self.dtype)
        self.model.requires_grad_(False)
        # Record the actual chosen CUDA index, including CUDA_VISIBLE_DEVICES mapping.
        self.device = str(next(self.model.parameters()).device)

    def _enhance_patch(self, rgb):
        torch = self.torch
        data = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        with torch.inference_mode():
            tensor = torch.from_numpy(data).to(device=self.torch_device, dtype=self.dtype)
            try:
                output = self.model(tensor)
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError('CUDA out of memory; reduce --tile. No CPU/precision fallback was applied.') from error
            expected = (1, 3, rgb.shape[0] * 2, rgb.shape[1] * 2)
            if tuple(output.shape) != expected or not bool(torch.isfinite(output).all()):
                raise ValueError('Real-ESRGAN returned invalid dimensions or nonfinite pixels')
            result = output[0].float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
        return np.rint(result * 255).astype(np.uint8)

    def enhance(self, rgb):
        return _tiled_enhance(rgb, self._enhance_patch, tile=self.tile, halo=self.halo, alignment=2)

    def metadata(self):
        result = {**super().metadata(), 'backend': 'PyTorch', 'torch_version': self.torch.__version__,
                  'input_color': 'RGB normalized to [0,1]',
                  'tile_equivalence': 'approximate: finite halo can differ from full-frame RRDB inference'}
        if self.torch_device.type == 'cuda':
            result['cuda_device_name'] = self.torch.cuda.get_device_name(self.torch_device)
        return result


def create_backend(model_id, weights_path, *, device='cpu', tile=128, halo=None, precision='fp32',
                   allow_unvalidated=False):
    """Create a verified local model. No implicit downloads or device fallback."""
    from neural.video_pipeline import REFINER_METHODS
    if model_id in REFINER_METHODS:
        if allow_unvalidated is not True:
            raise ValueError('Experimental refiner needs explicit --allow-unvalidated')
        if weights_path is None:
            raise ValueError('Provide the trained refiner .pt file with --weights')
        try:
            from neural.refiner import RefinerBackend
        except ImportError as error:
            raise RuntimeError('refiner-x2 requires the optional PyTorch dependency') from error
        return RefinerBackend(weights_path, device=device, tile=tile, halo=halo, precision=precision,
                              detail_only=model_id == 'refiner-detail-x2')
    get_model_spec(model_id)
    if weights_path is None:
        raise ValueError('a verified --weights path is required for a neural method')
    if model_id == 'fsrcnn-x2':
        return FSRCNNBackend(weights_path, device=device, tile=tile,
                             halo=8 if halo is None else halo, precision=precision)
    if model_id == 'basicvsr-reds4-x2':
        from neural.basicvsr_backend import BasicVSRBackend
        return BasicVSRBackend(weights_path, device=device, tile=tile,
                               halo=32 if halo is None else halo, precision=precision)
    return RealESRGANBackend(weights_path, device=device, tile=tile,
                             halo=32 if halo is None else halo, precision=precision)
