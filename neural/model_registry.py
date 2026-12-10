"""Pinned, opt-in pretrained checkpoints. Importing this module never downloads."""
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    filename: str
    sha256: str
    size_bytes: int
    url: str
    upstream: str
    license: str
    architecture: str
    scale: int = 2


MODELS = MappingProxyType({
    'fsrcnn-x2': ModelSpec(
        model_id='fsrcnn-x2', filename='FSRCNN_x2.pb',
        sha256='366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c',
        size_bytes=38973,
        url='https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/'
            '6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d/models/FSRCNN_x2.pb',
        upstream='https://github.com/Saafke/FSRCNN_Tensorflow',
        license='Apache-2.0 (upstream repository); checkpoint fetched separately',
        architecture='FSRCNN d=56, s=12, m=4; luminance; TensorFlow frozen graph'),
    'realesrgan-x2plus': ModelSpec(
        model_id='realesrgan-x2plus', filename='RealESRGAN_x2plus.pth',
        sha256='49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb',
        size_bytes=67061725,
        url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
        upstream='https://github.com/xinntao/Real-ESRGAN',
        license='BSD-3-Clause (Real-ESRGAN); Apache-2.0 (BasicSR architecture)',
        architecture='RRDBNet x2; 23 blocks, 64 features, 32 growth channels; params_ema'),
    'basicvsr-reds4-x2': ModelSpec(
        model_id='basicvsr-reds4-x2', filename='basicvsr_reds4_20120409-0e599677.pth',
        sha256='0e59967787d309cee4f126c38e08ec644ca35933430996a7014954a45e373a31',
        size_bytes=25229171,
        url='https://download.openmmlab.com/mmediting/restorers/basicvsr/basicvsr_reds4_20120409-0e599677.pth',
        upstream='https://github.com/open-mmlab/mmagic/tree/0a560bba9b79ebe78574e1d4cbbdd0e798e63568/configs/basicvsr',
        license='Apache-2.0 (OpenMMLab MMagic); checkpoint fetched separately',
        architecture='BasicVSR REDS4; SPyNet + 30 residual blocks per direction; native 4x area-reduced to 2x'),
})


def get_model_spec(model_id):
    try:
        return MODELS[model_id]
    except (KeyError, TypeError) as error:
        raise ValueError(f'unknown model {model_id!r}; choose from {", ".join(MODELS)}') from error


def verify_weights(model_id, path):
    """Verify file size and SHA256 before a model parser is allowed to see it."""
    spec = get_model_spec(model_id)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'checkpoint does not exist: {path}; run cinemarestore fetch-model {model_id}')
    if path.stat().st_size != spec.size_bytes:
        raise ValueError(f'{model_id} checkpoint size mismatch')
    with path.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != spec.sha256:
        raise ValueError(f'{model_id} checkpoint SHA256 mismatch')
    return spec


def fetch_model(model_id, directory='models', *, timeout=60):
    """Explicitly download one registered checkpoint, then publish without overwrite.

    Only registered HTTPS sources are used. The pinned digest is a reproducibility
    check against the upstream download recorded on 2026-12-10, not a publisher
    signature. Existing mismatched files are never silently replaced.
    """
    spec = get_model_spec(model_id)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / spec.filename
    if target.exists():
        verify_weights(model_id, target)
        return {**asdict(spec), 'path': str(target), 'already_present': True}
    pending = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.checkpoint-', dir=directory, delete=False) as handle:
            pending = Path(handle.name)
            request = Request(spec.url, headers={'User-Agent': 'CinemaRestore-model-fetch/1'})
            with urlopen(request, timeout=timeout) as response:
                if not response.geturl().startswith('https://'):
                    raise ValueError('checkpoint redirected to a non-HTTPS URL')
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > spec.size_bytes:
                        raise ValueError('checkpoint download exceeds its registered size')
                    handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        verify_weights(model_id, pending)
        # A concurrent writer cannot be overwritten by this publication.
        os.link(pending, target)
        return {**asdict(spec), 'path': str(target), 'already_present': False}
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
