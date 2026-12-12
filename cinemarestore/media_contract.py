"""Frame timing and source-audio contract shared by external video adapters."""

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from benchmark.evaluate_video import timestamps
from restore_video import _mux_audio, _validate_video, media_info


@dataclass(frozen=True)
class Video:
    width: int
    height: int
    frames: int
    fps: Fraction
    start: Fraction
    audio: tuple[dict, ...]

    def validate_output(self, other: "Video", *, width_scale=2, with_audio=False):
        if (other.width, other.height) != (self.width * width_scale, self.height * 2):
            raise ValueError("Unexpected output dimensions")
        if (other.fps, other.frames) != (self.fps, self.frames):
            raise ValueError("Output frame count or frame rate changed")
        if with_audio and len(other.audio) != len(self.audio):
            raise ValueError("Output audio track count changed")


def inspect_video(path: Path) -> Video:
    """Check all decoded presentation times, allowing time-base quantization."""
    streams = media_info(path)["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    if len(videos) != 1 or videos[0].get("disposition", {}).get("attached_pic"):
        raise ValueError("Expected one video stream without cover art")
    video = videos[0]
    fps = _validate_video(video)
    tick = Fraction(video["time_base"])
    tolerance = tick + Fraction(2, 1_000_000)
    if tick <= 0 or tolerance > Fraction(1, 10) / fps:
        raise ValueError("Video clock cannot verify frame timing")
    with closing(timestamps(path)) as clock:
        start = next(clock, None)
        if start is None:
            raise ValueError("Video has no decoded frames")
        frames = 1
        for stamp in clock:
            if abs(stamp - start - frames / fps) > tolerance:
                raise ValueError(f"Variable presentation timing at frame {frames}")
            frames += 1
    audio = tuple(s for s in streams if s["codec_type"] == "audio")
    return Video(video["width"], video["height"], frames, fps, start, audio)


def restore_audio(source, original: Video, rendered, final, *, width_scale=2):
    """Use only the candidate video and align every source track to the first picture."""
    candidate = inspect_video(rendered)
    original.validate_output(candidate, width_scale=width_scale)
    if candidate.start != 0:
        raise ValueError("Rendered video must start at zero before audio alignment")
    _mux_audio(
        rendered,
        source,
        final,
        original.audio,
        float(original.start),
        float(original.frames / original.fps),
        lossless=False,
    )
    result = inspect_video(final)
    original.validate_output(result, width_scale=width_scale, with_audio=True)
    if result.start != 0:
        raise ValueError("Unexpected output video time origin")
