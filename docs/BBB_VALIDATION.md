# Independent animated control

**Big Buck Bunny** © Blender Foundation 2008. Sunflower version changes © Janus B. Kristensen 2013. Both are [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) as stated by [the project](https://bbb3d.renderfarming.net/). No endorsement is implied. Keep this attribution and describe any additional changes if sharing derivative media.

We used the [NLUUG mirror](https://ftp.nluug.nl/pub/graphics/blender/demo/movies/BBB/bbb_sunflower_1080p_30fps_normal.mp4.zip) of Blender’s 1080p 30 fps normal Sunflower release. We took silent center crops at x=320, y=180 in the decoded 1920×1080 picture, saved them as 1280×720 FFV1, then used FFmpeg area downsampling to produce 640×360 inputs. The source stream begins at PTS 2000 with a 1/30000 time base. All frame numbers are zero-based relative to its first video frame.

| ID | Start in seconds | Source frames inclusive | Content |
| --- | ---: | --- | --- |
| bbb-100 | 100 | 3000–3015 | Character motion against a bright sky and foliage |
| bbb-235 | 235 | 7050–7065 | Three characters by a tree in detailed grass |
| bbb-400 | 400 | 12000–12015 | Close-up with fur, eye motion and sky |

These intervals were fixed before scoring. The three shots represent one animated film. They provide no independent evidence on live action, actual screen recordings, or sustained temporal stability. Reference pixels are derived from a compressed release.

## Reproduce from a fresh directory

These commands require Python 3.11+, FFmpeg and ffprobe. Download and unpack the single MP4 separately. The script checks its full SHA-256 before decoding. The second command compares the decoded RGB pixels against the saved reference. If that check fails, review FFmpeg versions and source identity before making comparisons.

```bash
python -m benchmark.prepare_bbb data/independent --source /path/to/bbb_sunflower_1080p_30fps_normal.mp4
python -m benchmark.prepare_bbb data/independent --verify reports/bbb-provenance.json
```
