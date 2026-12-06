"""Respectful public-source retrieval and text extraction."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from datetime import datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .config import AppConfig
from .normalize import clean_text, parse_date, sha256_text


class FetchError(RuntimeError):
    pass


@dataclass
class FetchResult:
    text: str
    title: str | None
    author: str | None
    published_at: str | None
    published_precision: str
    language: str | None
    source_type: str
    transcript_source: str | None
    text_hash: str
    final_url: str
    extractor: str


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.metadata: dict[str, str] = {}
        self.language: str | None = None
        self._in_title = False
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): (value or "") for key, value in attrs}
        if tag.lower() == "html":
            self.language = values.get("lang") or None
        if tag.lower() == "meta":
            key = (values.get("property") or values.get("name") or values.get("itemprop") or "").lower()
            content = values.get("content", "")
            if key and content:
                self.metadata[key] = content
        if tag.lower() == "title":
            self._in_title = True
        if tag.lower() in {"script", "style", "noscript", "svg", "iframe", "nav", "footer"}:
            self._skip += 1
        if tag.lower() in {"p", "div", "article", "section", "li", "h1", "h2", "h3", "br", "tr"}:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False
        if tag.lower() in {"script", "style", "noscript", "svg", "iframe", "nav", "footer"} and self._skip:
            self._skip -= 1
        if tag.lower() in {"p", "div", "article", "section", "li", "h1", "h2", "h3", "tr"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if not self._skip:
            self.text_parts.append(data)


def _robots_allowed(url: str, user_agent: str, timeout: float) -> bool:
    parts = urllib.parse.urlsplit(url)
    robots_url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/robots.txt", "", ""))
    parser = urllib.robotparser.RobotFileParser(robots_url)
    try:
        request = urllib.request.Request(robots_url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content = response.read(500_000).decode("utf-8", errors="replace")
        parser.parse(content.splitlines())
        return parser.can_fetch(user_agent, url)
    except urllib.error.HTTPError as exc:
        # A missing robots.txt is equivalent to no published disallow rule.
        return exc.code == 404
    except (urllib.error.URLError, TimeoutError):
        # Network failures for robots must not be used to bypass an explicit rule.
        return False


def _date_from_metadata(meta: dict[str, str]) -> tuple[str | None, str]:
    for key in (
        "article:published_time",
        "datepublished",
        "date",
        "pubdate",
        "dc.date",
        "parsely-pub-date",
        "og:published_time",
    ):
        if meta.get(key):
            value, precision = parse_date(meta[key])
            if value:
                return value, precision
    return None, "unknown"


def _pdf_text(content: bytes) -> tuple[str, str]:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        try:
            result = subprocess.run(
                [pdftotext, "-layout", "-", "-"], input=content, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, timeout=60, check=True,
            )
            return result.stdout.decode("utf-8", errors="replace"), "pdftotext"
        except (subprocess.SubprocessError, OSError) as exc:
            raise FetchError(f"PDF text extraction failed: {exc}") from exc
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return "\f".join(page.extract_text() or "" for page in reader.pages), "pypdf"
    except ImportError as exc:
        raise FetchError("PDF found but no PDF extractor is available; install pypdf or pdftotext") from exc
    except Exception as exc:
        raise FetchError(f"PDF text extraction failed: {exc}") from exc


def _clean_transcript(text: str, suffix: str) -> str:
    lines = []
    previous = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.upper().startswith("NOTE"):
            continue
        if line.startswith("WEBVTT"):
            continue
        if "-->" in line:
            timestamp = line.split("-->", 1)[0].strip().split()[0]
            lines.append(f"[{timestamp}]")
            previous = None
            continue
        if line.isdigit():
            continue
        line = unescape(re.sub(r"<[^>]+>", "", line)).strip()
        if line and line != previous:
            lines.append(line)
            previous = line
    return clean_text("\n".join(lines))


def is_youtube_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return (
        host == "youtu.be"
        or host == "youtube.com"
        or host.endswith(".youtube.com")
        or host == "youtube-nocookie.com"
        or host.endswith(".youtube-nocookie.com")
    )


def _youtube_caption_language(info: dict[str, Any]) -> tuple[str, str] | None:
    manual = info.get("subtitles") if isinstance(info.get("subtitles"), dict) else {}
    automatic = info.get("automatic_captions") if isinstance(info.get("automatic_captions"), dict) else {}
    manual_languages = [str(language) for language in manual]
    automatic_languages = [str(language) for language in automatic]
    all_languages = manual_languages + automatic_languages
    if not all_languages:
        return None

    preferred: list[str] = []
    spoken_language = str(info.get("language") or "").strip()
    for language in (spoken_language, "ru", "en"):
        base = language.replace("_", "-").split("-", 1)[0].lower()
        if base and base not in preferred:
            preferred.append(base)

    for base in preferred:
        for languages, kind in ((manual_languages, "manual"), (automatic_languages, "automatic")):
            match = next((code for code in languages if code.replace("_", "-").split("-", 1)[0].lower() == base), None)
            if match:
                return match, kind
    if manual_languages:
        return sorted(manual_languages, key=str.lower)[0], "manual"
    return sorted(automatic_languages, key=str.lower)[0], "automatic"


def _fetch_youtube_transcript(url: str, config: AppConfig) -> FetchResult:
    settings = config.section("pipeline")
    timeout = max(5.0, float(settings.get("requestTimeoutSeconds", 30)))
    max_bytes = int(settings.get("maxDownloadBytes", 20_000_000))
    command_timeout = max(45.0, timeout * 3)

    def run_yt_dlp(arguments: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "yt_dlp", *arguments, "--socket-timeout", str(timeout), url],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=command_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise FetchError(f"YouTube caption extraction timed out after {command_timeout:g} seconds") from exc
        except OSError as exc:
            raise FetchError(f"Could not start yt-dlp: {exc}") from exc
        if result.returncode:
            detail = (result.stderr or result.stdout).strip().splitlines()
            message = detail[-1][:500] if detail else f"yt-dlp exited with status {result.returncode}"
            raise FetchError(f"YouTube caption extraction failed: {message}")
        return result

    info_result = run_yt_dlp(["--skip-download", "--dump-single-json", "--no-warnings", "--no-progress", "--quiet", "--no-playlist"])
    try:
        info = json.loads(info_result.stdout)
    except json.JSONDecodeError as exc:
        raise FetchError("yt-dlp returned invalid video metadata") from exc
    if not isinstance(info, dict):
        raise FetchError("yt-dlp returned an unsupported video metadata format")
    selected = _youtube_caption_language(info)
    if not selected:
        raise FetchError("YouTube video has no publicly available captions or transcript")
    language, caption_kind = selected

    with tempfile.TemporaryDirectory(prefix="prediction-youtube-") as temporary:
        output_template = str(Path(temporary) / "%(id)s.%(language)s.%(ext)s")
        subtitle_flags = ["--write-subs"] if caption_kind == "manual" else ["--write-auto-subs"]
        run_yt_dlp(
            [
                "--skip-download",
                *subtitle_flags,
                "--sub-langs",
                language,
                "--sub-format",
                "vtt",
                "--output",
                output_template,
                "--no-warnings",
                "--no-progress",
                "--quiet",
                "--no-playlist",
            ]
        )
        subtitle_files = sorted(Path(temporary).glob("*.vtt"))
        if not subtitle_files:
            raise FetchError(f"yt-dlp could not download the publicly available {language} captions")
        subtitle_path = subtitle_files[0]
        if subtitle_path.stat().st_size > max_bytes:
            raise FetchError(f"YouTube captions exceed configured size limit ({max_bytes} bytes)")
        raw_text = subtitle_path.read_text(encoding="utf-8", errors="replace")

    text = _clean_transcript(raw_text, ".vtt")
    if not text:
        raise FetchError("YouTube captions were empty after extraction")
    upload_date = str(info.get("release_date") or info.get("upload_date") or "")
    published_at = None
    published_precision = "unknown"
    if re.fullmatch(r"\d{8}", upload_date):
        try:
            published_at = datetime.strptime(upload_date, "%Y%m%d").date().isoformat()
            published_precision = "day"
        except ValueError:
            pass
    return FetchResult(
        text=text,
        title=str(info.get("title") or "YouTube video"),
        author=str(info.get("channel") or info.get("uploader") or "") or None,
        published_at=published_at,
        published_precision=published_precision,
        language=language,
        source_type="video",
        transcript_source=None,
        text_hash=sha256_text(text),
        final_url=url,
        extractor=f"youtube-yt-dlp-{caption_kind}",
    )


def fetch_url(url: str, config: AppConfig) -> FetchResult:
    settings = config.section("pipeline")
    user_agent = str(settings.get("userAgent") or "PredictionEvaluator/0.1")
    timeout = float(settings.get("requestTimeoutSeconds", 30))
    max_bytes = int(settings.get("maxDownloadBytes", 20_000_000))
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if is_youtube_url(url):
        return _fetch_youtube_transcript(url, config)
    if host in {"vimeo.com", "www.vimeo.com"}:
        raise FetchError("Video page has no transcript URL. Import an openly published transcript/caption URL.")
    if not _robots_allowed(url, user_agent, timeout):
        raise FetchError("Fetch skipped because robots.txt disallows the URL or its policy could not be checked")
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "text/html,application/pdf,text/plain,*/*;q=0.5"})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403, 402}:
            raise FetchError(f"Access restricted (HTTP {exc.code}); source was not bypassed") from exc
        raise FetchError(f"HTTP {exc.code}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise FetchError(f"Network error: {exc}") from exc
    with response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            raise FetchError(f"Response exceeds configured size limit ({max_bytes} bytes)")
        content = response.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise FetchError(f"Response exceeds configured size limit ({max_bytes} bytes)")
        content_type = response.headers.get_content_type().lower()
        charset = response.headers.get_content_charset() or "utf-8"
        final_url = response.geturl()

    suffix = Path(urllib.parse.urlsplit(final_url).path).suffix.lower()
    title: str | None = None
    author: str | None = None
    published_at: str | None = None
    published_precision = "unknown"
    language: str | None = None
    transcript_source: str | None = None
    if content_type == "application/pdf" or suffix == ".pdf" or content.startswith(b"%PDF"):
        raw_text, extractor = _pdf_text(content)
        source_type = "pdf"
        for line in raw_text.splitlines():
            if line.strip():
                title = line.strip()[:300]
                break
    elif suffix in {".vtt", ".srt"} or content_type in {"text/vtt", "application/x-subrip"}:
        raw_text = _clean_transcript(content.decode(charset, errors="replace"), suffix or ".vtt")
        extractor = "transcript-text"
        source_type = "transcript"
        transcript_source = final_url
    elif content_type in {"text/plain", "text/markdown", "application/json"} or suffix in {".txt", ".md", ".json"}:
        raw_text = content.decode(charset, errors="replace")
        extractor = "plain-text"
        source_type = "web"
        try:
            structured = json.loads(raw_text) if content_type == "application/json" or suffix == ".json" else None
            if isinstance(structured, dict):
                title = str(structured.get("title") or "") or None
                raw_text = str(structured.get("text") or structured.get("content") or raw_text)
        except json.JSONDecodeError:
            pass
    else:
        raw_html = content.decode(charset, errors="replace")
        parser = _PageParser()
        try:
            parser.feed(raw_html)
        except Exception as exc:
            raise FetchError(f"HTML parsing failed: {exc}") from exc
        raw_text = "\n".join(parser.text_parts)
        title = " ".join(" ".join(parser.title_parts).split()) or parser.metadata.get("og:title") or None
        author = parser.metadata.get("author") or parser.metadata.get("article:author") or parser.metadata.get("dc.creator") or None
        published_at, published_precision = _date_from_metadata(parser.metadata)
        language = parser.language
        extractor = "html-parser"
        source_type = "web"
    text = clean_text(raw_text)
    if not text:
        raise FetchError("No readable text was extracted from the public document")
    return FetchResult(
        text=text,
        title=title,
        author=author,
        published_at=published_at,
        published_precision=published_precision,
        language=language,
        source_type=source_type,
        transcript_source=transcript_source,
        text_hash=sha256_text(text),
        final_url=final_url,
        extractor=extractor,
    )
