"""Bounded, provenance-first public-media discovery.

This is not a general-purpose website spider. Discovery is limited to known
public catalog APIs; any later download must pass robots/host/size policy and
its license must be reviewed before training use.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
import time
from dataclasses import asdict, dataclass
from http.client import IncompleteRead
from pathlib import PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

USER_AGENT = "CinemaRestoreDatasetBot/0.1 (+https://github.com/Kingnoobs2009/Lets-Bankrupt-Marvel)"
VIDEO_SUFFIXES = (".mp4", ".webm", ".ogv", ".ogg", ".mkv", ".mov")
ALLOWED_LICENSES = {"CC0-1.0", "PDM-1.0", "CC-BY-4.0", "CC-BY-3.0"}


@dataclass(frozen=True)
class Candidate:
    source_id: str
    provider: str
    media_url: str
    page_url: str
    title: str
    license_id: str
    license_url: str
    author: str
    expected_bytes: int = 0
    group_id: str = ""
    note: str = ""

    def to_dict(self):
        return asdict(self)


class FetchRejected(ValueError):
    pass


def approved_host(host: str, provider: str) -> bool:
    host = host.lower().strip(".")
    if provider == "commons":
        return host in ("commons.wikimedia.org", "upload.wikimedia.org")
    if provider == "archive":
        return (
            host == "archive.org"
            or host == "www.archive.org"
            or (host.endswith(".us.archive.org") and len(host) > len(".us.archive.org"))
        )
    return False


def validate_url(url: str, provider: str, *, resolve_dns: bool = True) -> str:
    """Reject non-HTTPS/credential/unknown/private origins and strange ports."""
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or not u.hostname
        or u.username
        or u.password
        or u.port not in (None, 443)
        or not approved_host(u.hostname, provider)
    ):
        raise FetchRejected("URL violates origin allowlist")
    if "\\" in url or any(ord(x) < 32 for x in url):
        raise FetchRejected("Malformed URL")
    if resolve_dns:
        try:
            records = socket.getaddrinfo(u.hostname, 443, type=socket.SOCK_STREAM)
            if not records:
                raise FetchRejected("No DNS answers")
            for record in records:
                ip = ipaddress.ip_address(record[4][0])
                if not ip.is_global:
                    raise FetchRejected("Non-public destination")
        except OSError as exc:
            raise FetchRejected("DNS validation failed") from exc
    return url


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class PoliteClient:
    """Fail-closed robots handling, per-host pacing, total transfer caps.

    A narrow host allowlist is used in addition to public-address validation.
    No user cookies, tokens, browser session, scraping proxies or authentication.
    """

    def __init__(
        self,
        *,
        timeout=15,
        delay=2.0,
        budget_bytes=512 * 1024 * 1024,
        max_requests=100,
        check_dns=True,
    ):
        if timeout <= 0 or delay < 0 or budget_bytes <= 0 or max_requests <= 0:
            raise ValueError("Invalid crawler budget")
        self.timeout, self.delay = timeout, delay
        self.budget_bytes, self.max_requests = budget_bytes, max_requests
        self.check_dns = check_dns
        self.bytes_read, self.requests = 0, 0
        self._opener = build_opener(NoRedirect())
        self._robots = {}
        self._last_request = {}

    def _paced(self, hostname):
        if self.requests >= self.max_requests:
            raise FetchRejected("Request budget exhausted")
        if self.bytes_read >= self.budget_bytes:
            raise FetchRejected("Download budget exhausted")
        remaining = self.delay - (
            time.monotonic() - self._last_request.get(hostname, -1e20)
        )
        if remaining > 0:
            time.sleep(remaining)
        self._last_request[hostname] = time.monotonic()
        self.requests += 1

    def _raw_read(
        self, url, provider, limit, *, sink=None, redirects=4, enforce_robots=False
    ):
        for _ in range(redirects + 1):
            validate_url(url, provider, resolve_dns=self.check_dns)
            if enforce_robots:
                self._check_robots(url, provider)
            hostname = urlsplit(url).hostname
            self._paced(hostname)
            req = Request(
                url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
            )
            try:
                response = self._opener.open(req, timeout=self.timeout)
            except HTTPError as exc:
                if exc.code in (301, 302, 303, 307, 308):
                    location = exc.headers.get("Location")
                    if not location:
                        raise FetchRejected("Redirect without Location") from exc
                    url = urljoin(url, location)
                    continue
                if exc.code == 429:
                    raise FetchRejected("Rate limited; stop and try later") from exc
                raise
            with response:
                header = response.headers.get("Content-Length")
                try:
                    size = int(header) if header is not None else None
                except (TypeError, ValueError) as exc:
                    raise FetchRejected("Invalid Content-Length") from exc
                if size is not None and (
                    size < 0 or size > limit or size + self.bytes_read > self.budget_bytes
                ):
                    raise FetchRejected("File exceeds download budget")
                chunks = []
                total = 0
                while True:
                    remaining = min(limit - total, self.budget_bytes - self.bytes_read)
                    try:
                        chunk = response.read(min(65536, remaining + 1))
                    except IncompleteRead as exc:
                        self.bytes_read += len(exc.partial)
                        raise FetchRejected("Truncated HTTP response") from exc
                    if not chunk:
                        break
                    total += len(chunk)
                    # Bytes from a rejected or truncated response still cost bandwidth.
                    self.bytes_read += len(chunk)
                    if total > limit or self.bytes_read > self.budget_bytes:
                        raise FetchRejected("Stream exceeds download budget")
                    if sink is None:
                        chunks.append(chunk)
                    else:
                        sink.write(chunk)
                if size is not None and total != size:
                    raise FetchRejected("Downloaded size differs from Content-Length")
                return b"".join(chunks) if sink is None else total
        raise FetchRejected("Too many redirects")

    def _check_robots(self, url, provider):
        u = urlsplit(url)
        key = (provider, u.hostname)
        if key not in self._robots:
            robots_url = "https://" + u.hostname + "/robots.txt"
            parser = RobotFileParser()
            try:
                text = self._raw_read(robots_url, provider, 300_000).decode(
                    "utf-8", "replace"
                )
            except HTTPError as exc:
                if exc.code != 404:
                    raise FetchRejected("Robots access denied or unavailable") from exc
                text = "User-agent: *\nAllow: /"  # 404: no robots rules.
            except (OSError, URLError, UnicodeError) as exc:
                raise FetchRejected("Robots unreachable; deny by default") from exc
            parser.parse(text.splitlines())
            self._robots[key] = parser
        if not self._robots[key].can_fetch(USER_AGENT, url):
            raise FetchRejected("Disallowed by robots.txt")

    def get_bytes(self, url, provider, *, max_bytes=2_000_000, sink=None):
        validate_url(url, provider, resolve_dns=self.check_dns)
        return self._raw_read(url, provider, max_bytes, sink=sink, enforce_robots=True)

    def get_json(self, url, provider, *, max_bytes=2_000_000):
        raw = self.get_bytes(url, provider, max_bytes=max_bytes)
        return json.loads(raw.decode("utf-8"))


def strip_markup(value):
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()[:600]


def license_id(url: str, label=""):
    """Only exact recognized public license URLs get automatic classification."""
    try:
        p = urlsplit(str(url or "").strip())
    except ValueError:
        return "UNKNOWN"
    if p.scheme != "https" or p.netloc.lower() not in (
        "creativecommons.org",
        "www.creativecommons.org",
    ):
        return "UNKNOWN"
    parts = p.path.lower().rstrip("/") + "/"
    if parts == "/publicdomain/zero/1.0/":
        return "CC0-1.0"
    if parts == "/publicdomain/mark/1.0/":
        return "PDM-1.0"
    if parts == "/licenses/by/4.0/":
        return "CC-BY-4.0"
    if parts == "/licenses/by/3.0/":
        return "CC-BY-3.0"
    return "UNKNOWN"


def commons_candidates(client, query, limit=20):
    """Discover Commons files with video mime and structured license metadata."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid discovery limit")
    args = {
        "action": "query",
        "generator": "search",
        "gsrsearch": "filetype:video " + query[:120],
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "format": "json",
        "formatversion": "2",
    }
    data = client.get_json(
        "https://commons.wikimedia.org/w/api.php?" + urlencode(args), "commons"
    )
    result = []
    for page in data.get("query", {}).get("pages", []):
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        if not (
            info.get("mime", "").startswith("video/")
            or page.get("title", "").lower().endswith(VIDEO_SUFFIXES)
        ):
            continue
        ext = {
            k: x.get("value", "")
            for k, x in info.get("extmetadata", {}).items()
            if isinstance(x, dict)
        }
        lic_url = strip_markup(ext.get("LicenseUrl"))
        title = page.get("title", "")
        result.append(
            Candidate(
                source_id="commons:" + str(page.get("pageid", title)),
                provider="commons",
                media_url=info.get("url", ""),
                page_url="https://commons.wikimedia.org/wiki/"
                + quote(title.replace(" ", "_"), safe=":"),
                title=title,
                license_id=license_id(lic_url, ext.get("LicenseShortName", "")),
                license_url=lic_url,
                author=strip_markup(ext.get("Artist") or ext.get("Credit")),
                expected_bytes=int(info.get("size") or 0),
                group_id="commons:" + str(page.get("pageid", title)),
                note="Commons license claims are not independently verified; human review required",
            )
        )
    return result


def _archive_file_ok(file):
    name = str(file.get("name", ""))
    if (
        not name
        or name.startswith("/")
        or "\\" in name
        or any(p in (".", "..") for p in PurePosixPath(name).parts)
    ):
        return False
    return name.lower().endswith(VIDEO_SUFFIXES) and file.get("source") == "original"


def archive_candidates(client, query, limit=20):
    """Internet Archive metadata discovery, no site HTML traversal."""
    if not 1 <= limit <= 50:
        raise ValueError("Invalid discovery limit")
    safe_query = re.sub("[^a-zA-Z0-9 _-]", " ", query)[:80].strip()
    if not safe_query:
        raise ValueError("Search term required")
    args = [
        ("q", "mediatype:movies AND (" + " AND ".join(safe_query.split()) + ")"),
        ("fl[]", "identifier"),
        ("rows", str(limit)),
        ("page", "1"),
        ("output", "json"),
    ]
    search = client.get_json(
        "https://archive.org/advancedsearch.php?" + urlencode(args), "archive"
    )
    results = []
    for hit in search.get("response", {}).get("docs", [])[:limit]:
        identifier = str(hit.get("identifier", ""))
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,140}", identifier) or identifier in (
            ".",
            "..",
        ):
            continue
        metadata = client.get_json(
            "https://archive.org/metadata/" + quote(identifier), "archive"
        )
        item = metadata.get("metadata", {})
        if item.get("mediatype") != "movies" or item.get("is_dark"):
            continue
        lic_url = item.get("licenseurl", "")
        if isinstance(lic_url, list):
            lic_url = lic_url[0] if len(lic_url) == 1 else ""
        if not isinstance(lic_url, str):
            lic_url = ""
        for file in metadata.get("files", []):
            if not _archive_file_ok(file):
                continue
            filename = file["name"]
            # Never inherit rights from a neighboring file without recording item-level provenance.
            results.append(
                Candidate(
                    source_id="archive:" + identifier + ":" + filename,
                    provider="archive",
                    media_url="https://archive.org/download/"
                    + quote(identifier)
                    + "/"
                    + quote(filename, safe="/"),
                    page_url="https://archive.org/details/" + quote(identifier),
                    title=strip_markup(item.get("title") or identifier),
                    license_id=license_id(lic_url),
                    license_url=lic_url,
                    author=strip_markup(item.get("creator") or ""),
                    expected_bytes=int(file.get("size") or 0),
                    group_id="archive:" + identifier,
                    note="Archive item-level license needs human file-by-file rights verification",
                )
            )
            break  # Only one original file per item; avoid multiple-format leakage.
    return results[:limit]
