"""Resumable discovery, ingestion, and forecast extraction stages."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import date
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from .config import AppConfig
from .concurrency import HostRequestLimiter
from .db import attach_source, json_value, log_search, mark_stage, reset_stages, save_source, utc_now
from .discovery import SearchAdapter, SearchResult, import_search_results, make_discovery_queries, search_with_provider
from .fetch import FetchError, fetch_url, is_youtube_url
from .llm import LLMError, OpenAICompatibleClient
from .normalize import (
    date_overlaps_window,
    exact_quote_in_text,
    find_quote_span,
    parse_date,
    safe_path_part,
    sha256_text,
)


class StageIncomplete(RuntimeError):
    pass


def _save_search_results(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    results: list[SearchResult],
    provider: str,
) -> int:
    added = 0
    start, end = date.fromisoformat(run["period_start"]), date.fromisoformat(run["period_end"])
    for result in results:
        if not date_overlaps_window(result.published_at, start, end):
            continue
        try:
            source = save_source(
                connection,
                run["person_id"],
                result.url,
                {
                    "title": result.title,
                    "author": result.author,
                    "published_at": result.published_at,
                    "published_precision": result.published_precision,
                    "spoken_at": result.spoken_at,
                    "spoken_precision": result.spoken_precision,
                    "source_type": _guess_source_type(result.url),
                    "transcript_source": result.transcript_url or None,
                },
            )
            before = connection.execute(
                "SELECT 1 FROM run_sources WHERE run_id=? AND source_id=?", (run["id"], source["id"])
            ).fetchone()
            attach_source(connection, run["id"], source["id"], result.query, result.snippet)
            if not before:
                added += 1
        except ValueError as exc:
            # Invalid URLs remain visible in the search log; they are not fetched.
            log_search(connection, run["id"], result.query or provider, result.provider or provider, "discovery", 0, "invalid_result", str(exc))
    return added


def _guess_source_type(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path.lower()
    host = (parts.hostname or "").lower()
    if path.endswith(".pdf"):
        return "pdf"
    if path.endswith((".vtt", ".srt")):
        return "transcript"
    if path.endswith((".mp4", ".webm", ".mov", ".m4v")) or is_youtube_url(url) or host in {
        "vimeo.com", "www.vimeo.com"
    }:
        return "video"
    return "web"


def discover_stage(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    config: AppConfig,
    adapter: SearchAdapter | None,
    import_file: str | None = None,
) -> int:
    if run["discover_status"] == "complete" and not import_file:
        return connection.execute("SELECT COUNT(*) FROM run_sources WHERE run_id=?", (run["id"],)).fetchone()[0]
    results: list[SearchResult] = []
    imported_count = 0
    errors: list[str] = []
    if import_file:
        imported = import_search_results(import_file)
        import_dir = config.path("imports") / run["id"]
        import_dir.mkdir(parents=True, exist_ok=True)
        import_path = Path(import_file)
        if import_path.resolve() != (import_dir / import_path.name).resolve():
            shutil.copy2(import_path, import_dir / import_path.name)
        results.extend(imported)
        imported_count = len(imported)
        log_search(connection, run["id"], f"import:{import_path.name}", "file-import", "discovery", imported_count, "complete")
    if adapter:
        person = connection.execute("SELECT * FROM people WHERE id=?", (run["person_id"],)).fetchone()
        aliases = json_value(person["aliases_json"], [])
        queries = make_discovery_queries(
            person["full_name"],
            [str(item) for item in aliases],
            int(config.section("pipeline").get("maxSearchQueries", 8)),
        )
        workers = max(1, int(config.section("pipeline").get("discoveryWorkers", 4)))
        fallback_lock = threading.Lock()

        def search_one(query: str):
            try:
                found, provider = search_with_provider(adapter, query, fallback_lock)
                return found, provider, None
            except Exception as exc:
                return [], getattr(adapter, "last_provider", adapter.provider), str(exc)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="discovery-search") as pool:
            futures = {pool.submit(search_one, query): query for query in queries}
            found_by_query: dict[str, tuple[list[SearchResult], str, str | None]] = {}
            for future in futures:
                found_by_query[futures[future]] = future.result()
        for query in queries:
            found, provider, error = found_by_query[query]
            if error:
                errors.append(f"{query}: {error}")
                log_search(connection, run["id"], query, provider, "discovery", 0, "failed", error)
            else:
                results.extend(found)
                log_search(connection, run["id"], query, provider, "discovery", len(found), "complete")
    if not adapter and not import_file:
        message = "No search adapter was supplied. Enable the built-in provider chain or provide --import-file with JSONL/CSV results."
        mark_stage(connection, run["id"], "discover", "incomplete", message)
        raise StageIncomplete(message)
    newly_attached = _save_search_results(connection, run, results, adapter.provider if adapter else "file-import")
    count = connection.execute("SELECT COUNT(*) FROM run_sources WHERE run_id=?", (run["id"],)).fetchone()[0]
    if errors:
        mark_stage(connection, run["id"], "discover", "partial", "; ".join(errors[:5]))
        if count == 0 and imported_count == 0:
            raise StageIncomplete("All configured discovery queries failed: " + "; ".join(errors[:3]))
    else:
        mark_stage(connection, run["id"], "discover", "complete")
    if newly_attached:
        reset_stages(connection, run["id"], ["ingest", "extract", "deduplicate", "score", "report"], "new source URLs added")
    return count


def ingest_stage(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    config: AppConfig,
    on_fetched: Callable[[str], None] | None = None,
    on_progress: Callable[[], None] | None = None,
) -> tuple[int, int]:
    if run["ingest_status"] == "complete":
        fetched = connection.execute(
            """SELECT COUNT(*) FROM run_sources rs WHERE rs.run_id=?
               AND rs.status IN ('fetched','extracted','extract_failed','outside_period')""",
            (run["id"],),
        ).fetchone()[0]
        failed = connection.execute(
            """SELECT COUNT(*) FROM run_sources rs WHERE rs.run_id=? AND rs.status='fetch_failed'""",
            (run["id"],),
        ).fetchone()[0]
        return int(fetched), int(failed)
    sources = connection.execute(
        """SELECT s.*, rs.status AS run_source_status, rs.error AS run_error FROM run_sources rs
           JOIN sources s ON s.id=rs.source_id WHERE rs.run_id=? ORDER BY s.id""",
        (run["id"],),
    ).fetchall()
    if not sources:
        mark_stage(connection, run["id"], "ingest", "incomplete", "No source URLs are attached to this run.")
        raise StageIncomplete("No source URLs are available to ingest.")
    settings = config.section("pipeline")
    workers = max(1, int(settings.get("ingestWorkers", 6)))
    max_queued = max(1, int(settings.get("maxQueuedIoTasks", 12)))
    limiter = HostRequestLimiter(int(settings.get("maxConcurrentRequestsPerDomain", 2)))

    def fetch_source(source: sqlite3.Row) -> tuple[Any | None, str | None]:
        try:
            target_url = source["transcript_source"] if source["source_type"] == "video" and source["transcript_source"] else source["url"]
            if source["source_type"] == "video" and not source["transcript_source"] and not is_youtube_url(target_url):
                raise FetchError("This video platform needs a public transcript/caption URL; automatic subtitle extraction is available for YouTube.")
            with limiter.request(target_url):
                return fetch_url(target_url, config), None
        except Exception as exc:
            return None, str(exc)

    sources_to_fetch: list[sqlite3.Row] = []
    existing_text_sources: list[sqlite3.Row] = []
    for source in sources:
        if connection.execute("SELECT 1 FROM source_texts WHERE source_id=?", (source["id"],)).fetchone():
            existing_text_sources.append(source)
        else:
            sources_to_fetch.append(source)
    fetched = failed = 0

    def consume_existing(source: sqlite3.Row) -> None:
        nonlocal fetched
        status = "extracted" if source["run_source_status"] == "extracted" else "fetched"
        connection.execute(
            "UPDATE run_sources SET status=?, error=NULL WHERE run_id=? AND source_id=?",
            (status, run["id"], source["id"]),
        )
        connection.commit()
        fetched += 1
        if on_fetched and status != "extracted":
            on_fetched(source["id"])

    def store_fetched(source: sqlite3.Row, result: Any) -> None:
        now = utc_now()
        source_dir = config.path("sources") / run["person_id"]
        source_dir.mkdir(parents=True, exist_ok=True)
        text_path = source_dir / f"{safe_path_part(source['id'])}.txt"
        text_path.write_text(result.text, encoding="utf-8")
        connection.execute(
            """UPDATE sources SET title=COALESCE(title, ?), author=COALESCE(author, ?),
               source_type=?, published_at=COALESCE(published_at, ?),
               published_precision=CASE WHEN published_at IS NULL THEN ? ELSE published_precision END,
               fetched_at=?, language=?, text_hash=?, text_path=?, transcript_source=COALESCE(transcript_source, ?),
               fetch_status='fetched', extraction_error=NULL, updated_at=? WHERE id=?""",
            (
                result.title,
                result.author,
                "video" if source["source_type"] == "video" else result.source_type,
                result.published_at,
                result.published_precision,
                now,
                result.language,
                result.text_hash,
                str(text_path),
                result.transcript_source,
                now,
                source["id"],
            ),
        )
        connection.execute(
            "INSERT OR REPLACE INTO source_texts(source_id, text_content, extracted_at, extractor) VALUES (?, ?, ?, ?)",
            (source["id"], result.text, now, result.extractor),
        )
        connection.execute(
            "UPDATE run_sources SET status='fetched', error=NULL WHERE run_id=? AND source_id=?",
            (run["id"], source["id"]),
        )
        connection.commit()

    def store_failed(source: sqlite3.Row, error: str) -> None:
        connection.execute(
            "UPDATE sources SET fetch_status='failed', extraction_error=?, updated_at=? WHERE id=?",
            (error, utc_now(), source["id"]),
        )
        connection.execute(
            "UPDATE run_sources SET status='fetch_failed', error=? WHERE run_id=? AND source_id=?",
            (error, run["id"], source["id"]),
        )
        connection.commit()

    source_iter = iter(sources_to_fetch)
    active: dict[Any, sqlite3.Row] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="source-fetch") as pool:
        def fill_queue() -> None:
            while len(active) < max_queued:
                try:
                    source = next(source_iter)
                except StopIteration:
                    break
                active[pool.submit(fetch_source, source)] = source

        fill_queue()
        # Process saved texts while the first bounded batch of network fetches runs.
        for source in existing_text_sources:
            consume_existing(source)
        if on_progress:
            on_progress()
        while active:
            if on_progress:
                on_progress()
            done, _ = wait(active, timeout=0.2, return_when=FIRST_COMPLETED)
            if not done:
                continue
            for future in done:
                source = active.pop(future)
                result, error = future.result()
                if error:
                    store_failed(source, error)
                    failed += 1
                else:
                    try:
                        store_fetched(source, result)
                        fetched += 1
                        if on_fetched:
                            on_fetched(source["id"])
                    except (OSError, ValueError, RuntimeError) as exc:
                        store_failed(source, str(exc))
                        failed += 1
                fill_queue()
        if on_progress:
            on_progress()
    mark_stage(connection, run["id"], "ingest", "complete" if failed == 0 else "partial", None if failed == 0 else f"{failed} source(s) could not be fetched")
    return fetched, failed


def _chunks(text: str, size: int, overlap: int):
    if size <= 0:
        raise ValueError("pipeline.chunkChars must be positive")
    overlap = min(max(0, overlap), size // 2)
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        yield start, end, text[start:end]
        if end >= len(text):
            break
        start = end - overlap


def _validate_extraction(value: dict[str, Any]) -> None:
    if not isinstance(value.get("forecasts"), list):
        raise ValueError("JSON response must have a forecasts array")


def _prompt(name: str) -> str:
    return (Path(__file__).parent / "prompts" / name).read_text(encoding="utf-8")


def _source_fallback_date(source: sqlite3.Row) -> tuple[str | None, str]:
    if source["spoken_at"]:
        return source["spoken_at"], source["spoken_precision"] or "unknown"
    return None, "unknown"


def extract_stage(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    config: AppConfig,
    client: OpenAICompatibleClient,
    source_ids: list[str] | None = None,
    finalize: bool = True,
) -> tuple[int, int]:
    if run["extract_status"] == "complete" and source_ids is None:
        count = connection.execute("SELECT COUNT(*) FROM forecast_mentions WHERE run_id=?", (run["id"],)).fetchone()[0]
        return int(count), 0
    if not client.configured:
        message = "LLM extraction is not configured. Set llm.baseUrl and llm.model in config.yaml."
        mark_stage(connection, run["id"], "extract", "incomplete", message)
        raise StageIncomplete(message)
    source_filter = ""
    parameters: list[Any] = [run["id"]]
    if source_ids is not None:
        if not source_ids:
            return 0, 0
        source_filter = f" AND s.id IN ({','.join('?' for _ in source_ids)})"
        parameters.extend(source_ids)
    rows = connection.execute(
        """SELECT s.*, st.text_content, st.extractor, rs.status AS run_source_status
           FROM run_sources rs JOIN sources s ON s.id=rs.source_id
           JOIN source_texts st ON st.source_id=s.id WHERE rs.run_id=? AND rs.status != 'extracted'"""
        + source_filter
        + " ORDER BY s.published_at, s.id",
        parameters,
    ).fetchall()
    prompt = _prompt("extract_forecasts.md")
    prompt_version = sha256_text(prompt)[:16]
    settings = config.section("pipeline")
    chunk_size = int(settings.get("chunkChars", 18_000))
    overlap = int(settings.get("chunkOverlap", 1_000))
    person_name = connection.execute("SELECT full_name FROM people WHERE id=?", (run["person_id"],)).fetchone()[0]
    accepted = failures = 0
    workers = max(1, int(settings.get("extractWorkers", 1)))
    row_iterator = iter(rows)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="extract-llm") as pool:
        futures: dict[Future[Any], sqlite3.Row] = {}

        def submit_next() -> bool:
            try:
                source = next(row_iterator)
            except StopIteration:
                return False
            future = pool.submit(
                _extract_source_worker,
                dict(source), person_name, run["period_start"], run["period_end"],
                prompt, chunk_size, overlap, client,
            )
            futures[future] = source
            return True

        for _ in range(workers):
            if not submit_next():
                break
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                source = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"outside_period": False, "chunks": [], "error": str(exc)}
                try:
                    accepted_count, failure_count = _persist_extraction_result(
                        connection, run, source, prompt_version, client, result,
                    )
                except (LLMError, ValueError, OSError) as exc:
                    _record_extraction_failure(connection, run, source, prompt_version, client, str(exc))
                    accepted_count, failure_count = 0, 1
                accepted += accepted_count
                failures += failure_count
                submit_next()
    if finalize:
        remaining = connection.execute(
            "SELECT COUNT(*) FROM run_sources WHERE run_id=? AND status NOT IN ('extracted','outside_period','fetch_failed')",
            (run["id"],),
        ).fetchone()[0]
        if failures or remaining:
            mark_stage(connection, run["id"], "extract", "partial", f"{failures} source(s) failed; {remaining} remain")
        else:
            mark_stage(connection, run["id"], "extract", "complete")
    return accepted, failures


def _extract_source_worker(
    source: dict[str, Any],
    person_name: str,
    period_start: str,
    period_end: str,
    prompt: str,
    chunk_size: int,
    overlap: int,
    client: OpenAICompatibleClient,
) -> dict[str, Any]:
    start_date, end_date = date.fromisoformat(period_start), date.fromisoformat(period_end)
    if not date_overlaps_window(source["published_at"], start_date, end_date):
        return {"outside_period": True, "chunks": [], "error": None}
    chunks: list[dict[str, Any]] = []
    try:
        for chunk_start, chunk_end, fragment in _chunks(source["text_content"], chunk_size, overlap):
            user = json.dumps(
                {
                    "person": person_name,
                    "source_title": source["title"],
                    "source_author": source["author"],
                    "publication_date": source["published_at"],
                    "text_character_range": [chunk_start, chunk_end],
                    "source_fragment": fragment,
                },
                ensure_ascii=False,
            )
            response = client.ask_json(
                prompt,
                user,
                _validate_extraction,
                reasoning_effort=client.settings.get("extractReasoningEffort"),
                chat_template_kwargs=client.settings.get("extractChatTemplateKwargs"),
            )
            chunks.append(
                {
                    "chunk_start": chunk_start,
                    "chunk_end": chunk_end,
                    "fragment": fragment,
                    "user": user,
                    "value": response.value,
                    "raw": response.raw,
                    "model": response.model,
                }
            )
    except (LLMError, ValueError, OSError) as exc:
        return {"outside_period": False, "chunks": chunks, "error": str(exc)}
    return {"outside_period": False, "chunks": chunks, "error": None}


def _persist_extraction_result(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    source: sqlite3.Row | dict[str, Any],
    prompt_version: str,
    client: OpenAICompatibleClient,
    result: dict[str, Any],
) -> tuple[int, int]:
    if result["outside_period"]:
        connection.execute(
            "UPDATE run_sources SET status='outside_period', error=NULL WHERE run_id=? AND source_id=?",
            (run["id"], source["id"]),
        )
        connection.commit()
        return 0, 0
    accepted = 0
    for chunk in result["chunks"]:
        chunk_start = int(chunk["chunk_start"])
        chunk_end = int(chunk["chunk_end"])
        fragment = str(chunk["fragment"])
        connection.execute(
            """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
               request_json, response_raw, status, created_at) VALUES (?, 'extract', ?, ?, ?, ?, ?, 'complete', ?)""",
            (run["id"], source["id"], prompt_version, chunk["model"], chunk["user"], chunk["raw"], utc_now()),
        )
        for item in chunk["value"]["forecasts"]:
            if not isinstance(item, dict):
                continue
            summary = str(item.get("summary") or "").strip()
            quote = str(item.get("quote") or "").strip()
            attribution = str(item.get("attribution") or "unclear").strip().lower()
            if not summary or not quote or attribution not in {"self", "interview_answer"}:
                continue
            if not exact_quote_in_text(quote, fragment):
                continue
            topic = str(item.get("topic") or "other").strip().lower()
            if topic not in {"politics", "economy", "international_relations", "society", "technology", "environment", "other"}:
                topic = "other"
            forecast_type = str(item.get("forecast_type") or "forecast").strip().lower()
            if forecast_type not in {"forecast", "conditional_scenario", "warning", "wish", "trend", "opinion"}:
                forecast_type = "forecast"
            if forecast_type in {"wish", "opinion"}:
                continue
            forecast_date, precision = parse_date(item.get("forecast_date"))
            if not forecast_date:
                forecast_date, precision = _source_fallback_date(source)  # type: ignore[arg-type]
            deadline, _ = parse_date(item.get("deadline"))
            source_span = find_quote_span(quote, source["text_content"], chunk_start)
            if source_span:
                source_start, source_end = source_span
                if source["extractor"] in {"pdftotext", "pypdf"}:
                    page = source["text_content"][:source_start].count("\f") + 1
                    locator = f"page {page}; characters {source_start}-{source_end}"
                elif source["extractor"] == "transcript-text" or str(source["extractor"]).startswith("youtube-yt-dlp-"):
                    import re

                    stamps = re.findall(r"\[(\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\]", source["text_content"][:source_start])
                    locator = f"timestamp {stamps[-1]}" if stamps else f"characters {source_start}-{source_end}"
                else:
                    locator = f"characters {source_start}-{source_end}"
            else:
                locator = f"fragment characters {chunk_start}-{chunk_end}"
            exists = connection.execute(
                """SELECT 1 FROM forecast_mentions WHERE run_id=? AND source_id=?
                   AND quote=? AND summary=? AND locator=?""",
                (run["id"], source["id"], quote, summary, locator),
            ).fetchone()
            if exists:
                continue
            normalized_item = {
                **item,
                "summary": summary,
                "quote": quote,
                "forecast_date": forecast_date,
                "date_precision": precision,
                "deadline": deadline,
                "attribution": attribution,
            }
            connection.execute(
                """INSERT INTO forecast_mentions(id, person_id, run_id, source_id, raw_fragment,
                   summary, quote, locator, forecast_date, date_precision, subject, topic, expected_outcome,
                   condition, deadline, horizon, forecast_type, specificity, verifiability,
                   verifiability_reason, attribution, extraction_status, extraction_json,
                   extraction_raw, prompt_version, model, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'accepted', ?, ?, ?, ?, ?)""",
                (
                    uuid.uuid4().hex,
                    run["person_id"],
                    run["id"],
                    source["id"],
                    fragment,
                    summary,
                    quote,
                    locator,
                    forecast_date,
                    precision,
                    str(item.get("subject") or ""),
                    topic,
                    str(item.get("expected_outcome") or ""),
                    str(item.get("condition") or ""),
                    deadline,
                    str(item.get("horizon") or ""),
                    forecast_type,
                    str(item.get("specificity") or "unknown"),
                    str(item.get("verifiability") or "unknown"),
                    str(item.get("verifiability_reason") or ""),
                    attribution,
                    json.dumps(normalized_item, ensure_ascii=False),
                    chunk["raw"],
                    prompt_version,
                    chunk["model"],
                    utc_now(),
                ),
            )
            accepted += 1
        connection.commit()
    if result["error"]:
        error = str(result["error"])
        connection.execute(
            """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
               status, error, created_at) VALUES (?, 'extract', ?, ?, ?, 'failed', ?, ?)""",
            (run["id"], source["id"], prompt_version, client.model, error, utc_now()),
        )
        connection.execute(
            "UPDATE run_sources SET status='extract_failed', error=? WHERE run_id=? AND source_id=?",
            (error, run["id"], source["id"]),
        )
        connection.commit()
        return accepted, 1
    connection.execute(
        "UPDATE run_sources SET status='extracted', error=NULL WHERE run_id=? AND source_id=?",
        (run["id"], source["id"]),
    )
    connection.commit()
    return accepted, 0


def _record_extraction_failure(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    source: sqlite3.Row | dict[str, Any],
    prompt_version: str,
    client: OpenAICompatibleClient,
    error: str,
) -> None:
    connection.execute(
        """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
           status, error, created_at) VALUES (?, 'extract', ?, ?, ?, 'failed', ?, ?)""",
        (run["id"], source["id"], prompt_version, client.model, error, utc_now()),
    )
    connection.execute(
        "UPDATE run_sources SET status='extract_failed', error=? WHERE run_id=? AND source_id=?",
        (error, run["id"], source["id"]),
    )
    connection.commit()


class StreamingExtractor:
    """Run extraction calls off-thread while the ingest coordinator writes SQLite."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        run: sqlite3.Row,
        config: AppConfig,
        client: OpenAICompatibleClient,
    ):
        self.connection = connection
        self.run = run
        self.config = config
        self.client = client
        self.prompt = _prompt("extract_forecasts.md")
        self.prompt_version = sha256_text(self.prompt)[:16]
        settings = config.section("pipeline")
        self.chunk_size = int(settings.get("chunkChars", 18_000))
        self.overlap = int(settings.get("chunkOverlap", 1_000))
        self.person_name = connection.execute(
            "SELECT full_name FROM people WHERE id=?", (run["person_id"],)
        ).fetchone()[0]
        self.workers = max(1, int(settings.get("extractWorkers", 1)))
        self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="extract-llm")
        self.futures: dict[Future[Any], dict[str, Any]] = {}
        self.attempted: set[str] = set()
        self.accepted = 0
        self.failures = 0
        self.stage_started = False
        self.closed = False

    def _next_source(self) -> dict[str, Any] | None:
        attempted = tuple(sorted(self.attempted))
        excluded = f" AND s.id NOT IN ({','.join('?' for _ in attempted)})" if attempted else ""
        rows = self.connection.execute(
            """SELECT s.*, st.text_content, st.extractor, rs.status AS run_source_status
               FROM run_sources rs JOIN sources s ON s.id=rs.source_id
               JOIN source_texts st ON st.source_id=s.id
               WHERE rs.run_id=? AND rs.status IN ('fetched','extract_failed')"""
            + excluded
            + " ORDER BY s.published_at, s.id LIMIT 1",
            [self.run["id"], *attempted],
        ).fetchone()
        return dict(rows) if rows else None

    def kick(self, source_id: str | None = None) -> None:
        if self.closed:
            return
        self.poll()

    def poll(self) -> None:
        if self.closed:
            return
        done = [future for future in self.futures if future.done()]
        for future in done:
            source = self.futures.pop(future)
            try:
                result = future.result()
            except Exception as exc:
                result = {"outside_period": False, "chunks": [], "error": str(exc)}
            try:
                accepted, failures = _persist_extraction_result(
                    self.connection, self.run, source, self.prompt_version, self.client, result,
                )
            except (LLMError, ValueError, OSError) as exc:
                _record_extraction_failure(
                    self.connection, self.run, source, self.prompt_version, self.client, str(exc),
                )
                accepted, failures = 0, 1
            self.accepted += accepted
            self.failures += failures
        self.kick_next()

    def kick_next(self) -> None:
        if self.closed:
            return
        while len(self.futures) < self.workers:
            source = self._next_source()
            if not source:
                return
            self.attempted.add(str(source["id"]))
            if not self.stage_started:
                mark_stage(self.connection, self.run["id"], "extract", "running")
                self.stage_started = True
            self.futures[self.executor.submit(
                _extract_source_worker,
                source,
                self.person_name,
                self.run["period_start"],
                self.run["period_end"],
                self.prompt,
                self.chunk_size,
                self.overlap,
                self.client,
            )] = source

    def finish(self) -> tuple[int, int]:
        while True:
            self.poll()
            if self.futures:
                wait(list(self.futures), timeout=0.2, return_when=FIRST_COMPLETED)
                continue
            self.kick_next()
            if not self.futures:
                break
        remaining = self.connection.execute(
            "SELECT COUNT(*) FROM run_sources WHERE run_id=? AND status NOT IN ('extracted','outside_period','fetch_failed')",
            (self.run["id"],),
        ).fetchone()[0]
        if self.failures or remaining:
            mark_stage(
                self.connection, self.run["id"], "extract", "partial",
                f"{self.failures} source(s) failed; {remaining} remain",
            )
        else:
            mark_stage(self.connection, self.run["id"], "extract", "complete")
        self.executor.shutdown(wait=True)
        self.closed = True
        return self.accepted, self.failures

    def close(self) -> None:
        if not self.closed:
            self.finish()
