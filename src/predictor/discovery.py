"""Search adapter contracts and import support for JSONL/CSV search results."""

from __future__ import annotations

import csv
import http.cookiejar
import json
import os
import re
import threading
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

from .config import AppConfig
from .normalize import parse_date


@dataclass
class SearchResult:
    url: str
    title: str = ""
    snippet: str = ""
    author: str = ""
    published_at: str | None = None
    published_precision: str = "unknown"
    spoken_at: str | None = None
    spoken_precision: str = "unknown"
    spoken_date_confidence: float | None = None
    spoken_date_evidence: str = ""
    query: str = ""
    transcript_url: str = ""
    provider: str = ""
    source_genre: str = "unknown"
    source_role: str = "unknown"
    authorship_status: str = "unknown"
    attribution: str = "unclear"
    attribution_confidence: float | None = None
    discovery_purpose: str = "discovery"
    discovery_stratum: str | None = None
    discovery_genre: str | None = None


@dataclass(frozen=True)
class DiscoveryQuery:
    query: str
    period_stratum: str | None
    genre: str
    purpose: str = "discovery"


DISCOVERY_GENRES: tuple[tuple[str, str], ...] = (
    ("interview", "interview OR интервью"),
    ("speech_transcript", "speech OR выступление OR стенограмма"),
    ("archive", "archive OR архив OR запись"),
    ("contemporaneous_press", "newspaper OR газета OR интервью"),
)
MAX_YOUTUBE_VIDEOS_PER_RUN = 100
MAX_DISCOVERY_QUERY_CHARS = 180
MAX_URLENCODED_DISCOVERY_QUERY_CHARS = 1400


SOURCE_GENRES = {
    "interview", "speech", "transcript", "archive", "press", "official_record", "video", "other", "unknown",
}
SOURCE_ROLES = {"primary", "contemporaneous_secondary", "retrospective_secondary", "unknown"}
AUTHORSHIP_STATUSES = {"confirmed", "attributed", "disputed", "unknown"}


def _normalized_choice(value: object, allowed: set[str], default: str = "unknown") -> str:
    normalized = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return normalized if normalized in allowed else default


def period_strata(start_date: str, end_date: str, years_per_stratum: int = 5) -> list[tuple[int, int]]:
    """Split an inclusive research window into evenly sized year strata."""
    start_year = date.fromisoformat(start_date).year
    end_year = date.fromisoformat(end_date).year
    if end_year < start_year:
        raise ValueError("Research window end date must not precede its start date")
    if years_per_stratum < 1:
        raise ValueError("years_per_stratum must be positive")
    return [
        (year, min(year + years_per_stratum - 1, end_year))
        for year in range(start_year, end_year + 1, years_per_stratum)
    ]


def urlencoded_query_length(query: str, parameter: str = "query") -> int:
    """Length of the query parameter as sent by the built-in form/GET adapters."""
    return len(urllib.parse.urlencode({parameter: query}))


def _name_alias_variants(name: str, aliases: list[str]) -> list[str]:
    primary = " ".join(name.split()).strip().replace('"', "")
    values = [*aliases, transliterate(primary)]
    return list(dict.fromkeys(
        normalized
        for value in values
        if (normalized := " ".join(str(value).split()).strip().replace('"', ""))
        and normalized.casefold() != primary.casefold()
        and len(normalized) <= 80
    ))


def person_video_search_queries(name: str) -> list[str]:
    """Queries shared by general web discovery and the direct YouTube search."""
    primary = " ".join(str(name).split()).strip().replace('"', "")
    if not primary:
        return []
    return [f"{primary} прогнозы", f"{primary} интервью"]


def _rotating_entity(name: str, variants: list[str], index: int, total: int) -> str:
    primary = " ".join(name.split()).strip().replace('"', "")
    if not primary:
        raise ValueError("Discovery requires a non-empty person name")
    if not variants:
        return f'"{primary}"'
    if total < len(variants):
        alias_index = round(index * (len(variants) - 1) / max(1, total - 1))
    else:
        alias_index = index % len(variants)
    return f'("{primary}" OR "{variants[alias_index]}")'


def _bounded_discovery_query(entity: str, years: str, genre_terms: str, primary_name: str) -> str:
    """Keep request sizes small enough for the built-in GET and POST providers."""
    query = f"{entity} {years} ({genre_terms})"
    if len(query) <= MAX_DISCOVERY_QUERY_CHARS and urlencoded_query_length(query) <= MAX_URLENCODED_DISCOVERY_QUERY_CHARS:
        return query
    # If unusual names push a query over the cap, retain the full primary name
    # and stratum while omitting its optional alias before reducing genre terms.
    primary_only = f'"{" ".join(primary_name.split()).strip().replace(chr(34), "")}"'
    for terms in (genre_terms.split(" OR ")[0], "archive"):
        candidate = f"{primary_only} {years} ({terms})"
        if len(candidate) <= MAX_DISCOVERY_QUERY_CHARS and urlencoded_query_length(candidate) <= MAX_URLENCODED_DISCOVERY_QUERY_CHARS:
            return candidate
    raise ValueError("Person name and period exceed the safe discovery query size")


def _evenly_spaced_indices(count: int, requested: int) -> list[int]:
    if count <= 0 or requested <= 0:
        return []
    if requested >= count:
        return list(range(count))
    if requested == 1:
        return [round((count - 1) / 2)]
    return sorted({round(index * (count - 1) / (requested - 1)) for index in range(requested)})


def make_discovery_query_plans(
    name: str,
    aliases: list[str],
    period_start: str,
    period_end: str,
    max_queries: int = 32,
    years_per_stratum: int = 5,
) -> list[DiscoveryQuery]:
    """Create outcome-neutral, name-variant queries spread over source genres and time."""
    if max_queries < 1:
        return []
    strata = period_strata(period_start, period_end, years_per_stratum)
    aliases_for_rotation = _name_alias_variants(name, aliases)
    combinations: list[tuple[int, int, int, str, str]] = []
    for stratum_index, (first, last) in enumerate(strata):
        for genre_offset in range(len(DISCOVERY_GENRES)):
            genre_index = (genre_offset + stratum_index) % len(DISCOVERY_GENRES)
            genre, terms = DISCOVERY_GENRES[genre_index]
            combinations.append((stratum_index, first, last, genre, terms))

    if max_queries < len(strata):
        selected_strata = _evenly_spaced_indices(len(strata), max_queries)
        selected = [
            (index, *strata[index], DISCOVERY_GENRES[rank % len(DISCOVERY_GENRES)][0],
             DISCOVERY_GENRES[rank % len(DISCOVERY_GENRES)][1])
            for rank, index in enumerate(selected_strata)
        ]
    else:
        ordered = [
            combinations[stratum_index * len(DISCOVERY_GENRES) + round_index]
            for round_index in range(len(DISCOVERY_GENRES))
            for stratum_index in range(len(strata))
        ]
        selected = ordered[:max_queries]

    plans: list[DiscoveryQuery] = []
    for query_index, (stratum_index, first, last, genre, terms) in enumerate(selected):
        entity = _rotating_entity(name, aliases_for_rotation, query_index, len(selected))
        years = "(" + " OR ".join(str(year) for year in range(first, last + 1)) + ")"
        query = _bounded_discovery_query(entity, years, terms, name)
        plans.append(DiscoveryQuery(query, f"{first}-{last}", genre))
    plans.extend(
        DiscoveryQuery(query, None, "direct_forecast" if index == 0 else "direct_interview")
        for index, query in enumerate(person_video_search_queries(name))
    )
    return plans


def make_completeness_audit_queries(
    name: str,
    aliases: list[str],
    period_start: str,
    period_end: str,
    max_queries: int = 8,
    years_per_stratum: int = 5,
) -> list[DiscoveryQuery]:
    """Optional discovery-only searches for coverage audits; never scoring evidence."""
    if max_queries < 1:
        return []
    strata = period_strata(period_start, period_end, years_per_stratum)
    aliases_for_rotation = _name_alias_variants(name, aliases)
    audit_terms = (
        '"ошибочный прогноз"', '"не сбылось"', '"не оправдался прогноз"',
        '"failed prediction"', '"did not come true"',
    )
    indices = _evenly_spaced_indices(len(strata), max_queries)
    plans: list[DiscoveryQuery] = []
    for query_index, index in enumerate(indices):
        first, last = strata[index]
        years = "(" + " OR ".join(str(year) for year in range(first, last + 1)) + ")"
        entity = _rotating_entity(name, aliases_for_rotation, query_index, len(indices))
        terms = audit_terms[query_index % len(audit_terms)]
        plans.append(DiscoveryQuery(
            query=_bounded_discovery_query(entity, years, terms, name),
            period_stratum=f"{first}-{last}",
            genre="completeness_audit",
            purpose="completeness_audit",
        ))
    return plans


def _serialize_spoken_date_evidence(value: object) -> str:
    """Serialize structured imported date provenance without losing its schema."""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value or "")


class SearchAdapter(Protocol):
    provider: str

    def search(self, query: str) -> list[SearchResult]: ...


def youtube_video_id(url: str) -> str | None:
    """Extract the stable 11-character ID from a public YouTube video URL."""
    parsed = urllib.parse.urlsplit(str(url or "").strip())
    host = (parsed.hostname or "").lower()
    candidate = ""
    if host == "youtu.be" or host.endswith(".youtu.be"):
        candidate = parsed.path.strip("/").split("/", 1)[0]
    elif host == "youtube.com" or host.endswith(".youtube.com") or host == "youtube-nocookie.com" or host.endswith(".youtube-nocookie.com"):
        if parsed.path.rstrip("/") == "/watch":
            candidate = urllib.parse.parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            if len(parts) > 1 and parts[0] in {"shorts", "live", "embed", "v"}:
                candidate = parts[1]
    return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None


def search_youtube_videos(
    name: str,
    *,
    limit: int = MAX_YOUTUBE_VIDEOS_PER_RUN,
    excluded_video_ids: set[str] | None = None,
) -> tuple[list[SearchResult], dict[str, int], dict[str, str]]:
    """Search YouTube with yt-dlp, returning at most `limit` unique videos.

    The two targeted queries are searched separately and interleaved so both
    forecast and interview results can contribute to the bounded result set.
    This only reads YouTube metadata; it does not download video or audio.
    """
    bounded_limit = max(0, min(int(limit), MAX_YOUTUBE_VIDEOS_PER_RUN))
    queries = person_video_search_queries(name)
    if bounded_limit == 0 or not queries:
        return [], {}, {}

    try:
        import yt_dlp
    except ImportError as exc:
        return [], {}, {query: f"yt-dlp is unavailable: {exc}" for query in queries}

    options = {
        "extract_flat": True,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "socket_timeout": 20,
        "retries": 1,
        "extractor_retries": 1,
        "cachedir": False,
        "extractor_args": {"youtube": {"player_client": ["web", "tv"]}},
    }
    excluded = set(excluded_video_ids or ())
    seen = set(excluded)
    candidates: dict[str, list[SearchResult]] = {query: [] for query in queries}
    errors: dict[str, str] = {}
    try:
        with yt_dlp.YoutubeDL(options) as youtube:
            for query in queries:
                try:
                    payload = youtube.extract_info(f"ytsearch{MAX_YOUTUBE_VIDEOS_PER_RUN}:{query}", download=False) or {}
                except Exception as exc:
                    errors[query] = str(exc)
                    continue
                entries = payload.get("entries") or []
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    video_id = str(entry.get("id") or "")
                    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
                        video_id = youtube_video_id(str(entry.get("url") or "")) or ""
                    if not video_id or video_id in seen:
                        continue
                    seen.add(video_id)
                    upload_date = str(entry.get("release_date") or entry.get("upload_date") or "")
                    published_at = None
                    precision = "unknown"
                    if re.fullmatch(r"\d{8}", upload_date):
                        published_at = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"
                        precision = "day"
                    candidates[query].append(SearchResult(
                        url=f"https://www.youtube.com/watch?v={video_id}",
                        title=str(entry.get("title") or "YouTube video"),
                        snippet=str(entry.get("description") or ""),
                        author=str(entry.get("channel") or entry.get("uploader") or ""),
                        published_at=published_at,
                        published_precision=precision,
                        query=query,
                        provider="youtube-yt-dlp",
                        source_genre="video",
                        attribution="unclear",
                    ))
    except Exception as exc:
        return [], {}, {query: str(exc) for query in queries}

    counts = {query: len(rows) for query, rows in candidates.items()}
    selected: list[SearchResult] = []
    offsets = {query: 0 for query in queries}
    while len(selected) < bounded_limit:
        advanced = False
        for query in queries:
            index = offsets[query]
            if index >= len(candidates[query]):
                continue
            selected.append(candidates[query][index])
            offsets[query] += 1
            advanced = True
            if len(selected) >= bounded_limit:
                break
        if not advanced:
            break
    return selected, counts, errors


def search_with_provider(
    adapter: SearchAdapter,
    query: str,
    fallback_lock: threading.Lock | None = None,
) -> tuple[list[SearchResult], str]:
    """Return provider provenance without relying on shared mutable state."""
    method = getattr(adapter, "search_with_provider", None)
    if callable(method):
        results, provider = method(query)
    elif fallback_lock:
        with fallback_lock:
            results = adapter.search(query)
            provider = next((item.provider for item in results if item.provider), "") or getattr(
                adapter, "last_provider", adapter.provider
            )
    else:
        results = adapter.search(query)
        provider = next((item.provider for item in results if item.provider), "") or getattr(
            adapter, "last_provider", adapter.provider
        )
    for result in results:
        result.query = result.query or query
        result.provider = result.provider or provider
    return results, str(provider)


class HttpJsonSearchAdapter:
    """Generic GET adapter for JSON search endpoints returning a results array."""

    def __init__(self, config: AppConfig):
        self.settings = config.section("search")
        self.provider = str(self.settings.get("provider") or "http-json")
        self.endpoint = str(self.settings.get("endpoint") or "").strip()
        self.api_key = config.secret("search")

    @property
    def configured(self) -> bool:
        return bool(self.endpoint)

    def search(self, query: str) -> list[SearchResult]:
        return self.search_with_provider(query)[0]

    def search_with_provider(self, query: str) -> tuple[list[SearchResult], str]:
        if not self.configured:
            raise RuntimeError("No custom JSON search endpoint is configured.")
        params = {str(self.settings.get("queryParam") or "q"): query}
        url = self.endpoint + ("&" if "?" in self.endpoint else "?") + urllib.parse.urlencode(params)
        headers = {"Accept": "application/json", "User-Agent": "PredictionEvaluator/0.1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, headers=headers)
        timeout = float(self.settings.get("timeoutSeconds", 30))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Search request failed: {exc}") from exc
        for part in str(self.settings.get("resultsPath") or "results").split("."):
            if isinstance(payload, dict):
                payload = payload.get(part)
            else:
                payload = None
        if not isinstance(payload, list):
            raise RuntimeError("Search response did not contain an array at configured resultsPath")
        results: list[SearchResult] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            candidate_url = item.get("url") or item.get("link")
            if not candidate_url:
                continue
            pub, precision = parse_date(item.get("published_at") or item.get("published_date") or item.get("date"))
            spoken, spoken_precision = parse_date(item.get("spoken_at") or item.get("utterance_date"))
            try:
                spoken_confidence = float(item.get("spoken_date_confidence")) if item.get("spoken_date_confidence") is not None else None
            except (TypeError, ValueError):
                spoken_confidence = None
            try:
                attribution_confidence = float(item.get("attribution_confidence")) if item.get("attribution_confidence") is not None else None
            except (TypeError, ValueError):
                attribution_confidence = None
            results.append(
                SearchResult(
                    url=str(candidate_url),
                    title=str(item.get("title") or ""),
                    snippet=str(item.get("snippet") or item.get("content") or item.get("description") or ""),
                    author=str(item.get("author") or ""),
                    published_at=pub,
                    published_precision=precision,
                    spoken_at=spoken,
                    spoken_precision=spoken_precision,
                    spoken_date_confidence=spoken_confidence,
                    spoken_date_evidence=_serialize_spoken_date_evidence(item.get("spoken_date_evidence")),
                    query=query,
                    transcript_url=str(item.get("transcript_url") or item.get("transcript") or ""),
                    provider=self.provider,
                    source_genre=_normalized_choice(item.get("source_genre") or item.get("genre"), SOURCE_GENRES),
                    source_role=_normalized_choice(item.get("source_role"), SOURCE_ROLES),
                    authorship_status=_normalized_choice(item.get("authorship_status"), AUTHORSHIP_STATUSES),
                    attribution=str(item.get("attribution") or "unclear"),
                    attribution_confidence=attribution_confidence,
                )
            )
        return results, self.provider


class BraveSearchApiAdapter:
    """Brave Web Search API client authenticated with X-Subscription-Token."""

    provider = "brave"

    def __init__(self, config: AppConfig):
        self.settings = config.section("search")
        self.api_key_env = str(self.settings.get("braveApiKeyEnv") or "BRAVE_SEARCH_API_KEY")
        self.api_key = os.environ.get(self.api_key_env, "").strip()
        self.endpoint = str(
            self.settings.get("braveEndpoint") or "https://api.search.brave.com/res/v1/web/search"
        ).strip()
        self.timeout = max(1.0, float(self.settings.get("timeoutSeconds", 12)))
        self.count = max(1, min(20, int(self.settings.get("braveCount", 10))))
        self.country = str(self.settings.get("braveCountry") or "ALL").strip()
        self.search_lang = str(self.settings.get("braveSearchLang") or "").strip()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str) -> list[SearchResult]:
        return self.search_with_provider(query)[0]

    def search_with_provider(self, query: str) -> tuple[list[SearchResult], str]:
        if not self.configured:
            raise RuntimeError(f"Brave Search API token is missing from {self.api_key_env}.")
        query = str(query or "").strip()
        if not query:
            raise ValueError("Brave Search API query cannot be empty")
        params: dict[str, Any] = {
            "q": query,
            "count": self.count,
            "text_decorations": False,
        }
        if self.country:
            params["country"] = self.country
        if self.search_lang:
            params["search_lang"] = self.search_lang
        url = self.endpoint + ("&" if "?" in self.endpoint else "?") + urllib.parse.urlencode(params)
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": self.api_key,
                "User-Agent": "PredictionEvaluator/0.1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", errors="replace").strip()
            suffix = f": {detail[:300]}" if detail else ""
            raise RuntimeError(f"Brave Search API HTTP {exc.code}{suffix}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Brave Search API request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Brave Search API response must be a JSON object")
        web_payload = payload.get("web")
        if not isinstance(web_payload, dict) or not isinstance(web_payload.get("results"), list):
            raise RuntimeError("Brave Search API response did not contain web.results")

        results: list[SearchResult] = []
        for item in web_payload["results"]:
            if not isinstance(item, dict):
                continue
            url_value = str(item.get("url") or "").strip()
            if not url_value:
                continue
            profile = item.get("profile") if isinstance(item.get("profile"), dict) else {}
            published, precision = parse_date(
                item.get("page_age") or item.get("page_published_date") or item.get("published_at")
            )
            results.append(SearchResult(
                url=url_value,
                title=str(item.get("title") or ""),
                snippet=str(item.get("description") or item.get("snippet") or ""),
                author=str(profile.get("name") or item.get("author") or ""),
                published_at=published,
                published_precision=precision,
                query=query,
                provider=self.provider,
            ))
        return results, self.provider


class _SearchLinksParser(HTMLParser):
    """Extract organic links from the server-rendered Startpage/DDG pages."""

    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.results: list[dict[str, Any]] = []
        self.capture: tuple[str, str, dict[str, Any]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): (value or "") for key, value in attrs}
        classes = set(values.get("class", "").split())
        if tag.lower() == "a" and classes.intersection({"result__a", "result-link"}):
            target = _unwrap_search_url(values.get("href", ""), self.base_url)
            if not target:
                return
            item: dict[str, Any] = {"url": target, "title_parts": [], "snippet_parts": []}
            self.results.append(item)
            self.capture = ("title_parts", tag.lower(), item)
        elif self.results and classes.intersection({"result__snippet", "description"}):
            self.capture = ("snippet_parts", tag.lower(), self.results[-1])

    def handle_endtag(self, tag: str) -> None:
        if self.capture and tag.lower() == self.capture[1]:
            self.capture = None

    def handle_data(self, data: str) -> None:
        if self.capture:
            self.capture[2][self.capture[0]].append(data)


class _StartpageFormParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._search_form = False
        self.hidden: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): (value or "") for key, value in attrs}
        if tag.lower() == "form":
            self._search_form = urllib.parse.urlsplit(values.get("action", "")).path.endswith("/sp/search")
        elif self._search_form and tag.lower() == "input" and values.get("type", "").lower() == "hidden":
            name = values.get("name")
            if name:
                self.hidden[name] = values.get("value", "")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "form":
            self._search_form = False


def _unwrap_search_url(href: str, base_url: str) -> str | None:
    if not href:
        return None
    absolute = urllib.parse.urljoin(base_url, unescape(href.strip()))
    parts = urllib.parse.urlsplit(absolute)
    if (parts.hostname or "").lower().endswith("duckduckgo.com"):
        wrapped = urllib.parse.parse_qs(parts.query).get("uddg", [None])[0]
        if wrapped:
            absolute = wrapped
            parts = urllib.parse.urlsplit(absolute)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    host = (parts.hostname or "").lower()
    if host == "startpage.com" or host.endswith(".startpage.com"):
        return None
    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        return None
    return urllib.parse.urlunsplit(parts)


def _read_html_response(request: urllib.request.Request, timeout: float, opener=None) -> tuple[str, str]:
    open_request = opener.open if opener else urllib.request.urlopen
    with open_request(request, timeout=timeout) as response:
        content = response.read(5_000_000)
        charset = response.headers.get_content_charset() or "utf-8"
        return content.decode(charset, errors="replace"), response.geturl()


def _html_search_results(html: str, page_url: str, query: str, provider: str) -> list[SearchResult]:
    parser = _SearchLinksParser(page_url)
    parser.feed(html)
    results: list[SearchResult] = []
    seen: set[str] = set()
    for item in parser.results:
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        title = " ".join(" ".join(item["title_parts"]).split())
        snippet = " ".join(" ".join(item["snippet_parts"]).split())
        results.append(SearchResult(url=url, title=title or url, snippet=snippet, query=query, provider=provider))
    return results


def _search_duckduckgo(query: str, timeout: float) -> list[SearchResult]:
    endpoint = "https://html.duckduckgo.com/html/"
    request = urllib.request.Request(
        endpoint,
        data=urllib.parse.urlencode({"q": query}).encode("utf-8"),
        headers={
            "Accept": "text/html,application/xhtml+xml",
            "Content-Type": "application/x-www-form-urlencoded",
            "Referer": "https://duckduckgo.com/",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        },
    )
    html, page_url = _read_html_response(request, timeout)
    if "anomaly-modal" in html or "Unfortunately, bots use DuckDuckGo too" in html:
        raise RuntimeError("DuckDuckGo returned an automated-traffic challenge")
    return _html_search_results(html, page_url or endpoint, query, "duckduckgo")


def _search_startpage(query: str, timeout: float) -> list[SearchResult]:
    home_url = "https://www.startpage.com/"
    search_url = "https://www.startpage.com/sp/search"
    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    headers = {
        "Accept": "text/html,application/xhtml+xml",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    }
    form_inputs: dict[str, str] = {}
    try:
        page, _ = _read_html_response(urllib.request.Request(home_url, headers=headers), timeout, opener)
        form_parser = _StartpageFormParser()
        form_parser.feed(page)
        if form_parser.hidden.get("sc"):
            form_inputs = form_parser.hidden
    except (urllib.error.URLError, TimeoutError, ValueError):
        pass

    if form_inputs:
        form_inputs["query"] = query
        body = urllib.parse.urlencode(form_inputs).encode("utf-8")
        request = urllib.request.Request(
            search_url,
            data=body,
            headers={**headers, "Content-Type": "application/x-www-form-urlencoded", "Referer": home_url},
        )
    else:
        endpoint = search_url + "?" + urllib.parse.urlencode({"query": query})
        request = urllib.request.Request(endpoint, headers={**headers, "Referer": home_url})
    html, page_url = _read_html_response(request, timeout, opener)
    if "/errors/" in page_url or "component---src-pages-captcha" in html or "/sp/captcha" in html:
        raise RuntimeError("Startpage returned a CAPTCHA challenge")
    return _html_search_results(html, page_url or search_url, query, "startpage")


def _mcp_response(
    endpoint: str,
    tool: str,
    arguments: dict[str, Any],
    timeout: float,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    request_id = uuid.uuid4().hex
    body = json.dumps(
        {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": tool, "arguments": arguments}},
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "User-Agent": "PredictionEvaluator/0.2",
            **(extra_headers or {}),
        },
    )
    message: dict[str, Any] | None = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/event-stream" in content_type:
            event_data: list[str] = []
            bytes_read = 0
            while bytes_read < 5_000_000:
                line = response.readline(min(65_536, 5_000_000 - bytes_read))
                bytes_read += len(line)
                decoded_line = line.decode("utf-8", errors="replace").rstrip("\r\n") if line else ""
                if decoded_line.startswith("data:"):
                    event_data.append(decoded_line[5:].lstrip())
                elif not decoded_line.strip() and event_data:
                    try:
                        payload = json.loads("\n".join(event_data))
                    except json.JSONDecodeError:
                        event_data = []
                        continue
                    messages = payload if isinstance(payload, list) else [payload]
                    message = next(
                        (item for item in messages if isinstance(item, dict) and str(item.get("id")) == request_id),
                        None,
                    )
                    if message:
                        break
                    event_data = []
                if message or not line:
                    break
        else:
            raw = response.read(5_000_000).decode("utf-8", errors="replace")
            decoded = json.loads(raw)
            messages = decoded if isinstance(decoded, list) else [decoded]
            message = next(
                (item for item in messages if isinstance(item, dict) and str(item.get("id")) == request_id),
                next((item for item in messages if isinstance(item, dict) and ("result" in item or "error" in item)), None),
            )
    if not isinstance(message, dict):
        raise RuntimeError("MCP search returned no JSON-RPC result")
    if isinstance(message.get("error"), dict):
        raise RuntimeError(str(message["error"].get("message") or "MCP search failed"))
    result = message.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("MCP search returned an unexpected result")
    if result.get("isError"):
        detail = next(
            (item.get("text") for item in result.get("content", []) if isinstance(item, dict) and item.get("type") == "text"),
            "MCP tool call failed",
        )
        raise RuntimeError(str(detail))
    return result


def _exa_text_results(text: str, query: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sections = re.split(r"\n{2,}(?=Title:\s*)", text.replace("\r\n", "\n"))
    for section in sections:
        if not section.lstrip().startswith("Title:"):
            continue
        row: dict[str, Any] = {}
        text_match = re.search(r"(?:^|\n)Text:\s*([\s\S]*)$", section)
        for label, field in (("Title", "title"), ("URL", "url"), ("Author", "author"), ("Published Date", "published_at")):
            match = re.search(rf"(?:^|\n){re.escape(label)}:\s*([^\n]*)", section)
            if match:
                row[field] = match.group(1).strip()
        if text_match:
            row["snippet"] = text_match.group(1).strip()
        if row.get("url"):
            rows.append(row)
    return rows


def _mcp_result_records(value: Any, query: str, provider: str) -> list[SearchResult]:
    rows: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for key in ("results", "sources", "items"):
            items = value.get(key)
            if isinstance(items, list):
                rows = [item for item in items if isinstance(item, dict)]
                break
    elif isinstance(value, list):
        rows = [item for item in value if isinstance(item, dict)]
    elif isinstance(value, str):
        try:
            return _mcp_result_records(json.loads(value), query, provider)
        except json.JSONDecodeError:
            rows = _exa_text_results(value, query)
    results: list[SearchResult] = []
    for row in rows:
        url = str(row.get("url") or row.get("link") or "").strip()
        if not url:
            continue
        excerpts = row.get("excerpts")
        snippet = row.get("snippet") or row.get("summary") or row.get("text") or row.get("content") or row.get("description")
        if not snippet and isinstance(excerpts, list):
            snippet = "\n\n".join(str(part) for part in excerpts if part)
        published, precision = parse_date(row.get("published_at") or row.get("published_date") or row.get("publish_date") or row.get("publishedDate"))
        spoken, spoken_precision = parse_date(row.get("spoken_at") or row.get("utterance_date"))
        try:
            spoken_confidence = float(row.get("spoken_date_confidence")) if row.get("spoken_date_confidence") is not None else None
        except (TypeError, ValueError):
            spoken_confidence = None
        results.append(
            SearchResult(
                url=url,
                title=str(row.get("title") or url),
                snippet=str(snippet or ""),
                author=str(row.get("author") or ""),
                published_at=published,
                published_precision=precision,
                spoken_at=spoken,
                spoken_precision=spoken_precision,
                spoken_date_confidence=spoken_confidence,
                spoken_date_evidence=_serialize_spoken_date_evidence(row.get("spoken_date_evidence")),
                query=query,
                transcript_url=str(row.get("transcript_url") or ""),
                provider=provider,
            )
        )
    return results


def _mcp_search_results(result: dict[str, Any], query: str, provider: str) -> list[SearchResult]:
    structured = result.get("structuredContent")
    if structured is not None:
        records = _mcp_result_records(structured, query, provider)
        if records:
            return records
    for block in result.get("content", []):
        if not isinstance(block, dict) or not isinstance(block.get("text"), str):
            continue
        records = _mcp_result_records(block["text"], query, provider)
        if records:
            return records
    return []


def _search_parallel(query: str, timeout: float) -> list[SearchResult]:
    errors: list[str] = []
    # The first endpoint is OMP's current public MCP endpoint; retain the older
    # hostname as a fallback for installations that still use it.
    for endpoint in ("https://search.parallel.ai/mcp", "https://mcp.parallel.ai/mcp"):
        try:
            payload = _mcp_response(endpoint, "web_search", {"objective": query, "search_queries": [query]}, timeout)
            return _mcp_search_results(payload, query, "parallel")
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError("Parallel MCP failed: " + "; ".join(errors[-2:]))


def _search_exa(query: str, timeout: float) -> list[SearchResult]:
    endpoint = "https://mcp.exa.ai/mcp?tools=web_search_exa"
    payload = _mcp_response(
        endpoint,
        "web_search_exa",
        {"query": query, "numResults": 10},
        timeout,
        {"X-Exa-Source": "prediction-evaluator"},
    )
    return _mcp_search_results(payload, query, "exa")


class AutomaticWebSearchAdapter:
    """Use configured Brave search first, then other configured/public providers."""

    provider = "auto-keyless"

    def __init__(self, config: AppConfig):
        self.brave = BraveSearchApiAdapter(config)
        self.configured = HttpJsonSearchAdapter(config)
        settings = config.section("search")
        self.timeout = max(1.0, float(settings.get("timeoutSeconds", 12)))
        per_provider = max(1, int(settings.get("maxConcurrentRequests", 2)))
        self._thread_state = threading.local()
        self._provider_failures: dict[str, int] = {}
        self._provider_retry_after: dict[str, float] = {}
        self._provider_failure_cooldown = max(
            0.0, float(settings.get("providerFailureCooldownSeconds", 5))
        )
        self._unavailable_lock = threading.Lock()
        providers: list[tuple[str, Any]] = []
        if self.brave.configured:
            providers.append(("brave", lambda query, _timeout: self.brave.search(query)))
        if self.configured.configured:
            providers.append((self.configured.provider, lambda query, _timeout: self.configured.search(query)))
        providers.extend((
            ("parallel", _search_parallel),
            ("exa", _search_exa),
            ("duckduckgo", _search_duckduckgo),
            ("startpage", _search_startpage),
        ))
        self._providers = tuple(providers)
        self._provider_semaphores = {
            provider: threading.BoundedSemaphore(per_provider)
            for provider, _ in self._providers
        }

    @property
    def last_provider(self) -> str:
        return getattr(self._thread_state, "last_provider", self.provider)

    @last_provider.setter
    def last_provider(self, value: str) -> None:
        self._thread_state.last_provider = value

    def search(self, query: str) -> list[SearchResult]:
        return self.search_with_provider(query)[0]

    def search_with_provider(self, query: str) -> tuple[list[SearchResult], str]:
        failures: list[str] = []
        last_attempted = self.provider
        successful_provider: str | None = None
        search_succeeded = False
        for provider, search in self._providers:
            self.last_provider = provider
            last_attempted = provider
            with self._unavailable_lock:
                retry_after = self._provider_retry_after.get(provider, 0.0)
            if retry_after > time.monotonic():
                remaining = retry_after - time.monotonic()
                failures.append(f"{provider}: temporarily unavailable; retry in {remaining:.1f}s")
                continue
            try:
                with self._provider_semaphores[provider]:
                    results = search(query, self.timeout)
                successful_provider = provider
                search_succeeded = True
                with self._unavailable_lock:
                    self._provider_failures.pop(provider, None)
                    self._provider_retry_after.pop(provider, None)
                if results:
                    for result in results:
                        result.query = result.query or query
                        result.provider = result.provider or provider
                    self.last_provider = provider
                    return results, provider
            except Exception as exc:
                message = str(exc)
                with self._unavailable_lock:
                    count = self._provider_failures.get(provider, 0) + 1
                    self._provider_failures[provider] = count
                    cooldown = min(self._provider_failure_cooldown * (2 ** (count - 1)), 300.0)
                    self._provider_retry_after[provider] = time.monotonic() + cooldown
                failures.append(f"{provider}: {message}")
        if search_succeeded:
            self.last_provider = successful_provider or last_attempted
            return [], self.last_provider
        if failures:
            details = "; ".join(failures[-4:])
            raise RuntimeError("All available search providers failed or are cooling down. " + details)
        self.last_provider = last_attempted
        return [], last_attempted


def build_adapter(config: AppConfig) -> SearchAdapter | None:
    return AutomaticWebSearchAdapter(config)


def import_search_results(path: str | Path) -> list[SearchResult]:
    """Read one JSON object per line or a CSV with url/title/snippet fields."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Search import file not found: {file_path}")
    records: list[dict[str, Any]] = []
    if file_path.suffix.lower() == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            records.extend(csv.DictReader(handle))
    else:
        for number, line in enumerate(file_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {number} of {file_path}: {exc}") from exc
            if isinstance(value, list):
                records.extend(row for row in value if isinstance(row, dict))
            elif isinstance(value, dict):
                records.append(value)
    results: list[SearchResult] = []
    for record in records:
        url = str(record.get("url") or record.get("link") or "").strip()
        if not url:
            continue
        published_at, precision = parse_date(
            record.get("published_at") or record.get("published_date") or record.get("date")
        )
        spoken_at, spoken_precision = parse_date(record.get("spoken_at") or record.get("utterance_date"))
        try:
            spoken_confidence = float(record.get("spoken_date_confidence")) if record.get("spoken_date_confidence") is not None else None
        except (TypeError, ValueError):
            spoken_confidence = None
        try:
            attribution_confidence = float(record.get("attribution_confidence")) if record.get("attribution_confidence") is not None else None
        except (TypeError, ValueError):
            attribution_confidence = None
        results.append(
            SearchResult(
                url=url,
                title=str(record.get("title") or ""),
                snippet=str(record.get("snippet") or record.get("content") or record.get("description") or ""),
                author=str(record.get("author") or ""),
                published_at=published_at,
                published_precision=precision,
                spoken_at=spoken_at,
                spoken_precision=spoken_precision,
                spoken_date_confidence=spoken_confidence,
                spoken_date_evidence=_serialize_spoken_date_evidence(record.get("spoken_date_evidence")),
                query=str(record.get("query") or "imported result"),
                transcript_url=str(record.get("transcript_url") or record.get("transcript") or ""),
                provider="file-import",
                source_genre=_normalized_choice(record.get("source_genre") or record.get("genre"), SOURCE_GENRES),
                source_role=_normalized_choice(record.get("source_role"), SOURCE_ROLES),
                authorship_status=_normalized_choice(record.get("authorship_status"), AUTHORSHIP_STATUSES),
                attribution=str(record.get("attribution") or "unclear"),
                attribution_confidence=attribution_confidence,
            )
        )
    return results


def transliterate(value: str) -> str:
    mapping = {
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
        "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
        "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
        "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
        "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    }
    return "".join(mapping.get(char.lower(), char) for char in value)


def make_discovery_queries(
    name: str,
    aliases: list[str],
    limit: int = 32,
    period_start: str | None = None,
    period_end: str | None = None,
) -> list[str]:
    """Backward-compatible query string API; new callers should retain plan metadata."""
    if period_start and period_end:
        return [plan.query for plan in make_discovery_query_plans(name, aliases, period_start, period_end, limit)]
    if limit <= 0:
        return []
    alias_variants = _name_alias_variants(name, aliases)
    queries: list[str] = []
    for index in range(min(limit, len(DISCOVERY_GENRES) * max(1, len(alias_variants)))):
        entity = _rotating_entity(name, alias_variants, index, min(limit, len(DISCOVERY_GENRES) * max(1, len(alias_variants))))
        _, terms = DISCOVERY_GENRES[index % len(DISCOVERY_GENRES)]
        queries.append(_bounded_discovery_query(entity, "", terms, name).strip())
    return queries
