"""Search adapter contracts and import support for JSONL/CSV search results."""

from __future__ import annotations

import csv
import http.cookiejar
import json
import re
import threading
import uuid
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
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
    query: str = ""
    transcript_url: str = ""
    provider: str = ""


class SearchAdapter(Protocol):
    provider: str

    def search(self, query: str) -> list[SearchResult]: ...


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
                    query=query,
                    transcript_url=str(item.get("transcript_url") or item.get("transcript") or ""),
                    provider=self.provider,
                )
            )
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
    """Search with public, keyless providers and fall back when one is blocked."""

    provider = "auto-keyless"

    def __init__(self, config: AppConfig):
        self.configured = HttpJsonSearchAdapter(config)
        settings = config.section("search")
        self.timeout = max(1.0, float(settings.get("timeoutSeconds", 12)))
        per_provider = max(1, int(settings.get("maxConcurrentRequests", 2)))
        self._thread_state = threading.local()
        self._unavailable: dict[str, str] = {}
        self._unavailable_lock = threading.Lock()
        self._providers = (
            ("parallel", _search_parallel),
            ("exa", _search_exa),
            ("duckduckgo", _search_duckduckgo),
            ("startpage", _search_startpage),
        )
        self._provider_semaphores = {
            provider: threading.BoundedSemaphore(per_provider)
            for provider, _ in self._providers
        }
        self._configured_semaphore = threading.BoundedSemaphore(per_provider)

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
        if self.configured.configured:
            self.last_provider = self.configured.provider
            try:
                with self._configured_semaphore:
                    results, provider = self.configured.search_with_provider(query)
                last_attempted = provider
                if results:
                    self.last_provider = provider
                    return results, provider
            except Exception as exc:
                failures.append(f"{self.configured.provider}: {exc}")

        for provider, search in self._providers:
            self.last_provider = provider
            last_attempted = provider
            with self._unavailable_lock:
                unavailable = provider in self._unavailable
            if unavailable:
                failures.append(f"{provider}: skipped after earlier error")
                continue
            try:
                with self._provider_semaphores[provider]:
                    results = search(query, self.timeout)
                if results:
                    self.last_provider = provider
                    return results, provider
            except Exception as exc:
                message = str(exc)
                with self._unavailable_lock:
                    self._unavailable.setdefault(provider, message)
                failures.append(f"{provider}: {message}")
        with self._unavailable_lock:
            all_unavailable = all(provider in self._unavailable for provider, _ in self._providers)
        if all_unavailable:
            details = "; ".join(failures[-4:])
            raise RuntimeError("All built-in search providers failed. " + details)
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
                query=str(record.get("query") or "imported result"),
                transcript_url=str(record.get("transcript_url") or record.get("transcript") or ""),
                provider="file-import",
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


def make_discovery_queries(name: str, aliases: list[str], limit: int = 8) -> list[str]:
    terms = ["прогноз", "предсказывает", "ожидает", "будет", "если", "к году"]
    variants = list(dict.fromkeys([name, *aliases, transliterate(name)]))
    queries: list[str] = []
    for index, variant in enumerate(variants):
        if index == 0:
            queries.append(f'"{variant}" прогноз')
            queries.append(f'"{variant}" предсказывает OR ожидает OR "будет"')
            queries.append(f'"{variant}" интервью OR выступление OR прогноз')
        else:
            queries.append(f'"{variant}" прогноз OR предсказывает OR ожидает')
        if len(queries) >= limit:
            return queries[:limit]
    # Keep generic temporal/predictive language in the query set when room allows.
    for term in terms:
        query = f'"{name}" "{term}"'
        if query not in queries:
            queries.append(query)
        if len(queries) >= limit:
            break
    return queries[:limit]
