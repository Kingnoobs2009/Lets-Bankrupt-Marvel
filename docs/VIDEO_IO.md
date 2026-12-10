# Video input, output and evidence contracts

The current command processes **SDR video as 8-bit nonlinear RGB at 2× spatial
size**. MP4 is a viewing output; MKV is a lossless representation of the processed
RGB frames. Neither output format proves that authentic extra detail was recovered.

## Inputs and frame timeline

The first video stream that is not attached cover art is selected. FFprobe must
provide a usable average rate in (0, 240] and dimensions at least 16×16. Inputs
with rotation metadata, non-square pixels, interlacing, PQ/HLG transfer or BT.2020
primaries require explicit preprocessing. This avoids silently changing geometry
or pretending that an 8-bit SDR path is an HDR mastering workflow.

The decoder moves the first presented video frame to time zero, then explicitly
uses FFmpeg's `fps` filter. By default the target rate is the source average;
`--fps 24000/1001`, for example, supplies an exact rational target. A variable-rate
source can therefore lose or repeat frames. All context frame indices and shot
IDs refer to this normalized CFR stream, **not original packet numbers**. The
trace records the normalized timestamp and its offset on the source video clock.

Scene context is optional JSON:

```json
{
  "cuts": [24],
  "segments": [
    {"start_frame": 0, "end_frame": 24, "scene_id": "room-a", "description": "interior"},
    {"start_frame": 24, "end_frame": 48, "scene_id": "room-b", "description": "exterior"}
  ]
}
```

Ends are exclusive. Ranges must be sorted, nonoverlapping and within the decoded
clip; cuts must be sorted unique positive frame indices. Segment boundaries and
explicit cuts split evidence windows. Matching scene names never allow evidence
across a cut. Descriptions are provenance labels, not model conditioning. The
automatic cut detector is heuristic, so supply explicit boundaries for known
fades or missed cuts.

## Audio

`--audio first` preserves the first audio track, `--audio all` preserves all audio
tracks, and `--audio none` explicitly omits them. The default is `first` for
compatibility with the earlier command. Language and title metadata are retained
where provided. Subtitles, attachments and chapters are not copied.

Audio is decoded with its original timestamps, shifted by the first source video
presentation, trimmed before zero and padded with silence when it starts late.
It is padded or trimmed to the normalized output video duration. AAC is used for
MP4 and FLAC for MKV. This is a transcode, not bitstream copying. Integration
tests inspect decoded audio samples for a 500 ms delay both with a zero origin
and a source whose clock starts at seven seconds. Source edit lists and corrupt
timestamps can still require manual inspection; timestamp math cannot repair an
already out-of-sync source.

## Color and encoding

Source RGB channels are processed without a learned color transformation. Known
SDR primaries and transfer metadata are carried through; missing tags are recorded
as assumptions, with BT.709 defaults. MP4 explicitly converts full-range RGB to
the selected limited-range YUV matrix and encodes H.264 4:2:0 at `--crf` (0–35).
This output can lose detail and chroma through compression/subsampling.

MKV uses FFV1 level 3 with RGB storage (`bgr0`), retaining the processed 8-bit RGB
values exactly. Pixel equality is tested after decoding the actual written file.
FLAC preserves the decoded audio samples subject to the explicitly normalized
clock. This is not a high-bit-depth, color-managed cinema master. Container and
codec support can affect which ancillary color tags FFprobe exposes.

## Bounded processing and failure behavior

Bicubic and neural methods restore one original frame at a time. Scene fusion
uses at most `2 * radius + 1` source frames, with radius 0–9. No restored-frame
history is recursively fed back. Neural working tiles are processed one at a
time; see [MODELS.md](MODELS.md) for halo and sampling-grid constraints. Full input
frames and outputs still occupy host RAM.

Processing takes place in a temporary directory next to the destination. The
encoded file is decoded for frame-count verification before publication, and
its dimensions, frame rate and selected audio-track count are checked. Output
video and sidecars are published with exclusive same-filesystem links. Existing
paths are never overwritten, and a failed publication removes only files created
by that attempt. On cancellation or inference/FFmpeg failure, the partial video
is removed. The completed video is published last.

The JSON report records input/output/trace SHA256 hashes, actual model identity,
configuration, runtime versions, selected method, dimensions, timeline, audio
policy and processing time. Each trace record contains the normalized source
frame hash, shot/scene labels and evidence support. Support counts, model
agreement and photometric weights are **not calibrated probabilities**.

`--progress` writes progress to stderr while stdout remains a JSON report. Use
`cinemarestore profile` for timing that includes model loading and hardware/RAM
measurements. The ordinary run timer starts after model initialization.

## Primary implementation references

- [FFmpeg CLI timestamp and mapping semantics](https://ffmpeg.org/ffmpeg.html)
- [FFmpeg filters: fps, setpts/asetpts, aresample, apad and scale](https://ffmpeg.org/ffmpeg-filters.html)
- [FFprobe stream/frame inspection](https://ffmpeg.org/ffprobe.html)
