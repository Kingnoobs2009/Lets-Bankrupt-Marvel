import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from cinemarestore.dataset_forge import (
    approvals_map,
    audit_existing,
    discover,
    forge,
    parse_candidate,
    read_jsonl,
    stable_split,
)
from cinemarestore.dataset_quality import hamming, quality_scan, validate_pair
from cinemarestore.dataset_sources import (
    Candidate,
    FetchRejected,
    PoliteClient,
    approved_host,
    archive_candidates,
    commons_candidates,
    license_id,
    validate_url,
)
from cinemarestore.dataset_synthetic import build_pair

CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"


class FakeCatalogClient:
    def __init__(self):
        self.calls = []

    def get_json(self, url, provider, **opts):
        self.calls.append((url, provider))
        if provider == "commons":
            return {
                "query": {
                    "pages": [
                        {
                            "pageid": 91,
                            "title": "File:Train.webm",
                            "imageinfo": [
                                {
                                    "url": "https://upload.wikimedia.org/mock.webm",
                                    "mime": "video/webm",
                                    "size": 300,
                                    "extmetadata": {
                                        "LicenseUrl": {"value": CC0},
                                        "Artist": {
                                            "value": "<b>Creator</b> &amp; Friend"
                                        },
                                    },
                                }
                            ],
                        },
                        {
                            "pageid": 92,
                            "title": "File:Still.jpg",
                            "imageinfo": [{"mime": "image/jpeg"}],
                        },
                    ]
                }
            }
        if url.startswith("https://archive.org/advancedsearch.php"):
            return {"response": {"docs": [{"identifier": "clip-123"}]}}
        return {
            "metadata": {
                "mediatype": "movies",
                "licenseurl": CC0,
                "title": "Demo clip",
                "creator": "Media Team",
            },
            "files": [
                {"name": "bad/../evil.mp4", "source": "original", "size": 10},
                {"name": "recording.mp4", "source": "original", "size": 2048},
            ],
        }


class DownloadClient:
    def __init__(self, source):
        self.source = pathlib.Path(source)
        self.calls = 0

    def get_bytes(self, url, provider, max_bytes, sink):
        self.calls += 1
        data = self.source.read_bytes()
        if len(data) > max_bytes:
            raise FetchRejected("Too large")
        sink.write(data)
        return len(data)


class SourcePolicyTests(unittest.TestCase):
    def test_ssrf_blocked(self):
        bad = [
            "http://commons.wikimedia.org/test",
            "https://127.0.0.1/test",
            "https://commons.wikimedia.org.evil.test/x",
            "https://user:pass@commons.wikimedia.org/x",
            "file:///etc/passwd",
            "https://commons.wikimedia.org:8443/x",
        ]
        for url in bad:
            with self.subTest(url=url), self.assertRaises((ValueError, FetchRejected)):
                validate_url(url, "commons", resolve_dns=False)
        self.assertEqual(
            validate_url(
                "https://upload.wikimedia.org/test.webm", "commons", resolve_dns=False
            ),
            "https://upload.wikimedia.org/test.webm",
        )

    def test_archive_origin_subdomains(self):
        self.assertTrue(approved_host("ia903401.us.archive.org", "archive"))
        self.assertFalse(approved_host("us.archive.org.evil.test", "archive"))

    def test_licenses_only_explicit_verified_urls(self):
        self.assertEqual(license_id(CC0), "CC0-1.0")
        self.assertEqual(
            license_id("https://creativecommons.org/licenses/by/4.0/"), "CC-BY-4.0"
        )
        self.assertEqual(
            license_id("http://creativecommons.org/publicdomain/zero/1.0/"), "UNKNOWN"
        )
        self.assertEqual(license_id("https://example.com/CC0"), "UNKNOWN")

    def test_commons_metadata_provenance(self):
        xs = commons_candidates(FakeCatalogClient(), "train", limit=10)
        self.assertEqual(len(xs), 1)
        self.assertEqual(xs[0].license_id, "CC0-1.0")
        self.assertEqual(xs[0].author, "Creator & Friend")
        self.assertEqual(xs[0].source_id, "commons:91")

    def test_archive_filename_traversal_rejected(self):
        xs = archive_candidates(FakeCatalogClient(), "sample", limit=3)
        self.assertEqual(len(xs), 1)
        self.assertEqual(xs[0].source_id, "archive:clip-123:recording.mp4")
        self.assertEqual(xs[0].group_id, "archive:clip-123")

    def test_candidate_cannot_claim_false_license(self):
        raw = Candidate(
            "commons:42",
            "commons",
            "https://upload.wikimedia.org/file.webm",
            "https://commons.wikimedia.org/wiki/File:x",
            "x",
            "CC0-1.0",
            "https://example.com/not-cc0",
            "someone",
        ).to_dict()
        with self.assertRaises(ValueError):
            parse_candidate(raw)

    def test_robots_deny_and_allow(self):
        client = PoliteClient(check_dns=False, delay=0)
        from urllib.robotparser import RobotFileParser

        parser = RobotFileParser()
        parser.parse(["User-agent: *", "Disallow: /secret", "Allow: /"])
        client._robots[("commons", "commons.wikimedia.org")] = parser
        with self.assertRaises(FetchRejected):
            client._check_robots("https://commons.wikimedia.org/secret/file", "commons")
        client._check_robots("https://commons.wikimedia.org/open", "commons")

    def test_request_budget_fail_closed(self):
        client = PoliteClient(check_dns=False, delay=0, max_requests=1)
        client._paced("commons.wikimedia.org")
        with self.assertRaises(FetchRejected):
            client._paced("commons.wikimedia.org")

    def test_approval_is_separate_and_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            f = pathlib.Path(td) / "approvals.json"
            f.write_text(
                json.dumps(
                    {
                        "approvals": [
                            {
                                "source_id": "commons:91",
                                "license_id": "CC0-1.0",
                                "rights_checked": True,
                                "people_voice_checked": True,
                                "training_use_ok": True,
                                "reviewer": "reviewer_1",
                            }
                        ]
                    }
                )
            )
            self.assertIn("commons:91", approvals_map(f))
            d = json.loads(f.read_text())
            d["approvals"][0]["people_voice_checked"] = False
            f.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                approvals_map(f)

    def test_discover_is_metadata_only(self):
        with tempfile.TemporaryDirectory() as td:
            target = pathlib.Path(td) / "candidates.jsonl"
            report = discover(
                query="train",
                providers=("commons",),
                output=target,
                limit=5,
                client=FakeCatalogClient(),
            )
            self.assertFalse(report["downloaded_media"])
            self.assertEqual(len(list(read_jsonl(target))), 1)


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required"
)
class DatasetIntegrationTests(unittest.TestCase):
    def make_source(self, folder):
        source = pathlib.Path(folder) / "src.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=256x144:rate=6:duration=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(source),
            ],
            check=True,
        )
        return source

    def test_procedural_is_reproducible_and_paired(self):
        with tempfile.TemporaryDirectory() as td:
            a = build_pair(
                td, "mouth_motion", seed=7, width=256, height=144, fps=6, frames=8
            )
            b = build_pair(
                td, "mouth_motion", seed=8, width=256, height=144, fps=6, frames=8
            )
            self.assertTrue(
                validate_pair(
                    pathlib.Path(a["path"]) / "reference.mkv",
                    pathlib.Path(a["path"]) / "degraded.mp4",
                )
            )
            self.assertFalse(a["record"]["annotations"]["contains_real_speech"])
            with self.assertRaises(FileExistsError):
                build_pair(
                    td, "mouth_motion", seed=7, width=256, height=144, fps=6, frames=8
                )
            self.assertNotEqual(
                a["record"]["reference_sha256"], b["record"]["reference_sha256"]
            )

    def test_synthetic_fallback_and_holdout(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "dataset"
            report = forge(
                output=out, synthetic_fill=3, width=256, height=144, fps=6, frames=8
            )
            self.assertEqual(report["synthetic_pairs"], 3)
            self.assertTrue(audit_existing(out, check_media=True)["passed"])
            manifest = list(read_jsonl(out / "train_pairs.jsonl"))
            self.assertTrue(all(x["split"] == "train" for x in manifest))
            self.assertTrue(all(x["license_id"] == "PROJECT-OWNED" for x in manifest))
            self.assertEqual(report["accepted_real"], 0)
            self.assertEqual(report["validation_pairs"], 0)

    def test_rights_review_prevents_download(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            c = Candidate(
                "commons:91",
                "commons",
                "https://upload.wikimedia.org/sample.mp4",
                "https://commons.wikimedia.org/wiki/File:Demo",
                "demo",
                "CC0-1.0",
                CC0,
                "artist",
            )
            (root / "candidates.jsonl").write_text(json.dumps(c.to_dict()) + "\n")
            src = self.make_source(td)
            client = DownloadClient(src)
            report = forge(
                output=root / "output",
                candidates=root / "candidates.jsonl",
                download=True,
                client=client,
                synthetic_fill=0,
            )
            self.assertEqual(client.calls, 0)
            self.assertEqual(report["review_needed"], 1)
            self.assertEqual(report["accepted_real"], 0)

    def test_approved_real_uses_requested_pair_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = self.make_source(td)
            meta = quality_scan(src, min_short_edge=144)
            self.assertTrue(meta["clean_reference_candidate"])
            c = Candidate(
                "commons:92",
                "commons",
                "https://upload.wikimedia.org/sample.mp4",
                "https://commons.wikimedia.org/wiki/File:Demo",
                "demo",
                "CC0-1.0",
                CC0,
                "artist",
            )
            (root / "candidates.jsonl").write_text(json.dumps(c.to_dict()) + "\n")
            (root / "approvals.json").write_text(
                json.dumps(
                    {
                        "approvals": [
                            {
                                "source_id": c.source_id,
                                "license_id": "CC0-1.0",
                                "reviewer": "rights_officer",
                                "rights_checked": True,
                                "people_voice_checked": True,
                                "training_use_ok": True,
                            }
                        ]
                    }
                )
            )
            report = forge(
                output=root / "dataset",
                candidates=root / "candidates.jsonl",
                approvals=root / "approvals.json",
                download=True,
                client=DownloadClient(src),
                min_short_edge=144,
                min_quality=0.3,
                synthetic_fill=0,
                width=256,
                height=144,
                fps=6,
                frames=8,
            )
            self.assertEqual(report["accepted_real"], 1)
            self.assertTrue(
                audit_existing(root / "dataset", check_media=True)["passed"]
            )
            pair = next(iter(read_jsonl(root / "dataset" / "train_pairs.jsonl")))
            self.assertEqual(pair["license_id"], "CC0-1.0")
            self.assertEqual(pair["author"], "artist")
            meta = validate_pair(
                root / "dataset" / pair["reference"], root / "dataset" / pair["input"]
            )
            self.assertEqual(
                (meta["reference"]["width"], meta["reference"]["height"]), (256, 144)
            )

    def test_audit_catches_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "dataset"
            forge(output=out, synthetic_fill=1, width=256, height=144, fps=6, frames=8)
            pair = next(iter(read_jsonl(out / "train_pairs.jsonl")))
            file = out / pair["input"]
            with file.open("ab") as f:
                f.write(b"tamper")
            self.assertFalse(audit_existing(out, check_media=True)["passed"])

    def test_owned_inputs_require_attestation(self):
        with tempfile.TemporaryDirectory() as td:
            self.make_source(td)
            with self.assertRaises(ValueError):
                forge(
                    output=pathlib.Path(td) / "out", own_media_dir=td, synthetic_fill=0
                )

    def test_split_group_deterministic(self):
        self.assertEqual(stable_split("same-item"), stable_split("same-item"))
        self.assertIn(stable_split("same-item"), ("train", "val", "test"))

    def test_near_duplicate_hash(self):
        self.assertEqual(hamming("0000000000000000", "0000000000000003"), 2)


if __name__ == "__main__":
    unittest.main()
