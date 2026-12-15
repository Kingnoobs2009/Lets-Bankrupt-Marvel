"""Bounded streaming helpers for model adapters."""

import os
import subprocess
import tempfile
from contextlib import contextmanager, suppress

import cv2


def error_tail(errors):
    """Keep long FFmpeg runs bounded even when a broken input floods stderr."""
    size = errors.seek(0, os.SEEK_END)
    errors.seek(max(0, size - 8000))
    return errors.read().decode(errors="replace").strip()


def check_media_exit(code, errors, operation):
    """Commands use -v error. A broken stream can still return status zero."""
    message = error_tail(errors)
    if code or message:
        raise RuntimeError(f"{operation} failed (status {code}): {message}")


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
            check_media_exit(proc.wait(timeout=240), errors, "Encoding")
        except BrokenPipeError as exc:
            raise RuntimeError(f"Encoder closed its input: {error_tail(errors)}") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            with suppress(BrokenPipeError):
                proc.stdin.close()
