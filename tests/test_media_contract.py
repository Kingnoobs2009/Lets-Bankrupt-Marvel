from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch

from cinemarestore.media_contract import inspect_video


class TimingTests(TestCase):
    def check_clock(self, stamps):
        info = {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 640,
                    "height": 360,
                    "avg_frame_rate": "24/1",
                    "time_base": "1/1000",
                }
            ]
        }
        with (
            patch("cinemarestore.media_contract.media_info", return_value=info),
            patch(
                "cinemarestore.media_contract.timestamps",
                return_value=(Fraction(n, 1000) for n in stamps),
            ),
        ):
            return inspect_video("example.mp4")

    def test_timestamp_quantization_and_offset(self):
        data = self.check_clock([2000, 2042, 2083, 2125])
        self.assertEqual((data.frames, data.start), (4, 2))

    def test_intermediate_drift_with_same_total_duration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timing at frame 2"):
            self.check_clock([2000, 2042, 2100, 2125])

    def test_empty_stream_rejected(self):
        with self.assertRaisesRegex(ValueError, "no decoded frames"):
            self.check_clock([])
