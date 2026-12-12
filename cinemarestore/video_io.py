"""Bounded streaming helpers for model adapters."""

import subprocess
import tempfile
from contextlib import contextmanager, suppress

import cv2


@contextmanager
def reader(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot decode {path.name}")
        yield capture
    finally:
        capture.release()


@contextmanager
def writer(path, width, height, fps):
    """Write BGR frames. Drain diagnostics to disk even if the encoder fails."""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        str(path),
    ]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            yield proc.stdin
            proc.stdin.close()
            if proc.wait(timeout=240):
                errors.seek(0)
                raise RuntimeError(
                    f"Encoding failed: {errors.read().decode(errors='replace')[-1000:]}"
                )
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            with suppress(BrokenPipeError):
                proc.stdin.close()
