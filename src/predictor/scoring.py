"""Evidence collection, conservative status assignment, and metric calculations."""

from __future__ import annotations

import csv
import json
import sqlite3
import statistics
import threading
import time
import uuid
import zlib
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from calendar import monthrange
from datetime import date
from dataclasses import asdict
from collections import deque
from pathlib import Path
from typing import Any

from .config import AppConfig
from .concurrency import HostRequestLimiter
from .db import log_search, mark_stage, save_evidence, utc_now
from .discovery import SearchAdapter, SearchResult
from .fetch import FetchError, FetchResult, fetch_url
from .llm import OpenAICompatibleClient
from .normalize import canonicalize_url, exact_quote_in_text, parse_date, sha256_text, token_set
from .pipeline import _prompt


STATUSES = {"fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "not_verifiable"}


def effective_status(connection: sqlite3.Connection, evaluation: sqlite3.Row) -> str:
    row = connection.execute(
        "SELECT new_status FROM override_history WHERE evaluation_id=? ORDER BY changed_at DESC, id DESC LIMIT 1",
        (evaluation["id"],),
    ).fetchone()
    return row["new_status"] if row else evaluation["status"]


def override_status(connection: sqlite3.Connection, evaluation_id: str, status: str, reason: str) -> None:
    if status not in STATUSES:
        raise ValueError(f"Invalid status {status!r}; choose one of: {', '.join(sorted(STATUSES))}")
    if not reason.strip():
        raise ValueError("A manual override requires a reason")
    evaluation = connection.execute("SELECT * FROM evaluations WHERE id=?", (evaluation_id,)).fetchone()
    if not evaluation:
        raise ValueError(f"Unknown evaluation id: {evaluation_id}")
    previous = effective_status(connection, evaluation)
    connection.execute(
        """INSERT INTO override_history(evaluation_id, previous_status, new_status, reason, changed_at)
           VALUES (?, ?, ?, ?, ?)""",
        (evaluation_id, previous, status, reason.strip(), utc_now()),
    )
    connection.commit()


def import_evidence_file(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    path: str | Path,
    forecast_id: str | None = None,
) -> int:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Evidence import file not found: {file_path}")
    if file_path.suffix.lower() == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        records = []
        for number, line in enumerate(file_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            value = json.loads(line)
            if isinstance(value, list):
                records.extend(item for item in value if isinstance(item, dict))
            elif isinstance(value, dict):
                records.append(value)
    known = {
        row["id"]: row["canonical_id"]
        for row in connection.execute(
            """SELECT DISTINCT f.id, f.canonical_id FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
               JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
            (run["id"],),
        )
    }
    inserted = 0
    for record in records:
        target = str(record.get("forecast_id") or forecast_id or "").strip()
        url = str(record.get("url") or record.get("link") or "").strip()
        quote = str(record.get("quote") or record.get("snippet") or record.get("content") or "").strip()
        if target not in known:
            raise ValueError(f"Evidence row references forecast_id {target!r}, which is not in run {run['id']}")
        if not url or not quote:
            raise ValueError("Each evidence row requires url and quote/snippet")
        published, _ = parse_date(record.get("published_at") or record.get("published_date") or record.get("date"))
        save_evidence(
            connection,
            person_id=run["person_id"],
            run_id=run["id"],
            forecast_id=known[target],
            url=url,
            quote=quote,
            title=str(record.get("title") or "") or None,
            published_at=published,
            query=str(record.get("query") or "manual import") or None,
            source_kind="manual_import",
        )
        inserted += 1
    return inserted


def _deadline_end(deadline: str | None) -> date | None:
    if not deadline:
        return None
    try:
        if len(deadline) == 4:
            return date(int(deadline), 12, 31)
        if len(deadline) == 7:
            year, month = map(int, deadline.split("-"))
            return date(year, month, monthrange(year, month)[1])
        return date.fromisoformat(deadline)
    except ValueError:
        return None


def _evidence_available_by(published_at: str | None, as_of: str) -> bool:
    """Only use dated evidence whose precision period ended by the requested cutoff."""
    if not published_at:
        return date.fromisoformat(as_of) >= date.today()
    try:
        if len(published_at) == 4:
            return date(int(published_at), 12, 31) <= date.fromisoformat(as_of)
        if len(published_at) == 7:
            year, month = map(int, published_at.split("-"))
            return date(year, month, monthrange(year, month)[1]) <= date.fromisoformat(as_of)
        return date.fromisoformat(published_at) <= date.fromisoformat(as_of)
    except ValueError:
        return False


def _excerpt(text: str, terms: set[str], max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    paragraphs = [part.strip() for part in text.split("\n") if part.strip()]
    if not paragraphs:
        return text[:max_chars]
    ranked = sorted(paragraphs, key=lambda part: len(token_set(part) & terms), reverse=True)
    selected: list[str] = []
    total = 0
    for paragraph in ranked:
        if total + len(paragraph) > max_chars:
            continue
        selected.append(paragraph)
        total += len(paragraph)
        if total >= max_chars * 0.8:
            break
    return "\n\n".join(selected) if selected else text[:max_chars]


def _result_excerpt(result: SearchResult, forecast: sqlite3.Row, config: AppConfig) -> tuple[str, str]:
    fallback = result.snippet.strip()
    try:
        fetched = fetch_url(result.url, config)
        terms = token_set(" ".join(filter(None, [forecast["subject"], forecast["expected_outcome"], forecast["canonical_summary"]])))
        excerpt = _excerpt(fetched.text, terms)
        return (excerpt, "fetched_source") if excerpt else (fallback, "search_snippet")
    except (FetchError, OSError, RuntimeError):
        return fallback, "search_snippet"


def _search_result_from_dict(value: dict[str, Any]) -> SearchResult:
    fields = SearchResult.__dataclass_fields__
    return SearchResult(**{key: item for key, item in value.items() if key in fields})


def _fetch_result_cache(value: FetchResult) -> tuple[str, bytes]:
    metadata = asdict(value)
    text = str(metadata.pop("text", ""))
    return json.dumps(metadata, ensure_ascii=False), zlib.compress(text.encode("utf-8"), level=6)


def _fetch_result_from_cache(metadata_raw: str | None, blob: bytes | None) -> FetchResult | None:
    if not metadata_raw or blob is None:
        return None
    try:
        value = json.loads(metadata_raw)
        text = zlib.decompress(blob).decode("utf-8")
    except (json.JSONDecodeError, TypeError, zlib.error, UnicodeDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    fields = FetchResult.__dataclass_fields__
    if not all(key in value for key in fields if key != "text"):
        return None
    return FetchResult(text=text, **{key: value[key] for key in fields if key != "text"})


def _search_call(
    adapter: SearchAdapter,
    query: str,
    fallback_lock: threading.Lock,
) -> tuple[list[SearchResult], str, float]:
    started = time.monotonic()
    method = getattr(adapter, "search_with_provider", None)
    if callable(method):
        results, provider = method(query)
    else:
        # Third-party adapters may expose mutable last-provider state. Serialize
        # those legacy calls; the built-in adapter reports the provider per call.
        with fallback_lock:
            results = adapter.search(query)
            provider = next((item.provider for item in results if item.provider), "") or getattr(
                adapter, "last_provider", adapter.provider
            )
    for result in results:
        result.query = result.query or query
        result.provider = result.provider or provider
    return results, provider, time.monotonic() - started


def _fetch_call(url: str, config: AppConfig, limiter: HostRequestLimiter) -> tuple[FetchResult, float]:
    started = time.monotonic()
    with limiter.request(url):
        result = fetch_url(url, config)
    return result, time.monotonic() - started


def _update_score_task(connection: sqlite3.Connection, run_id: str, forecast_id: str, **values: Any) -> None:
    if not values:
        return
    allowed = {
        "search_status", "fetch_status", "llm_status", "selected_urls_json",
        "search_seconds", "fetch_seconds", "llm_seconds", "llm_queue_wait_seconds",
        "error", "ready_at",
    }
    if any(key not in allowed for key in values):
        raise ValueError("Invalid score task field")
    assignments = ", ".join(f"{key}=?" for key in values)
    connection.execute(
        f"UPDATE score_tasks SET {assignments}, updated_at=? WHERE run_id=? AND forecast_id=?",
        [*values.values(), utc_now(), run_id, forecast_id],
    )


def _validate_evaluation(value: dict[str, Any]) -> None:
    if value.get("status") not in STATUSES:
        raise ValueError("status must be one of the supported evaluation statuses")
    if not isinstance(value.get("rationale"), str):
        raise ValueError("rationale must be a string")
    if not isinstance(value.get("evidence_uses", []), list):
        raise ValueError("evidence_uses must be an array")
    confidence = value.get("confidence", 0)
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")


def _evaluation_query(person_name: str, forecast: sqlite3.Row, variant: int = 0) -> str:
    subject = str(forecast["subject"] or "").strip()
    outcome = str(forecast["expected_outcome"] or forecast["canonical_summary"] or "").strip()
    deadline = str(forecast["deadline"] or "").strip()
    parts = [person_name, subject, outcome]
    if variant == 1 and deadline:
        parts = [subject, outcome, deadline]
    elif variant == 2:
        parts = [subject, outcome]
    return " ".join(part for part in parts if part)[:400]


def score_stage(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    config: AppConfig,
    adapter: SearchAdapter | None,
    client: OpenAICompatibleClient,
    evidence_file: str | None = None,
) -> tuple[int, int]:
    if run["score_status"] == "complete" and not evidence_file:
        count = connection.execute("SELECT COUNT(*) FROM evaluations WHERE run_id=?", (run["id"],)).fetchone()[0]
        return int(count), 0
    if evidence_file:
        import_evidence_file(connection, run, evidence_file)
    forecasts = connection.execute(
        """SELECT f.* FROM forecasts f WHERE f.id=f.canonical_id AND EXISTS (
           SELECT 1 FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
           WHERE fm.forecast_id=f.id AND m.run_id=?) ORDER BY f.id""",
        (run["id"],),
    ).fetchall()
    if not forecasts:
        mark_stage(connection, run["id"], "score", "complete")
        return 0, 0
    if not client.configured:
        message = "LLM evaluation is not configured. Set llm.baseUrl and llm.model in config.yaml."
        mark_stage(connection, run["id"], "score", "incomplete", message)
        raise StageIncomplete(message)
    if not adapter and not evidence_file:
        # Imported evidence already in SQLite is also a supported source.
        existing = connection.execute("SELECT COUNT(*) FROM evidence WHERE run_id=?", (run["id"],)).fetchone()[0]
        if not existing:
            message = "No evidence search or imported evidence is available. Supply a search adapter or pass --evidence-file."
            mark_stage(connection, run["id"], "score", "incomplete", message)
            raise StageIncomplete(message)
    person_name = connection.execute("SELECT full_name FROM people WHERE id=?", (run["person_id"],)).fetchone()[0]
    prompt = _prompt("evaluate_forecast.md")
    prompt_version = __import__("hashlib").sha256(prompt.encode("utf-8")).hexdigest()[:16]
    settings = config.section("pipeline")
    search_workers = max(1, int(settings.get("scoreSearchWorkers", 6)))
    fetch_workers = max(1, int(settings.get("scoreFetchWorkers", 6)))
    llm_workers = max(1, int(settings.get("scoreLlmWorkers", 1)))
    page_limit = max(1, int(settings.get("maxEvidencePagesPerForecast", 12)))
    max_queued = max(1, int(settings.get("maxQueuedIoTasks", 12)))
    progress_interval = max(1.0, float(settings.get("scoreProgressSeconds", 10)))
    limiter = HostRequestLimiter(int(settings.get("maxConcurrentRequestsPerDomain", 2)))
    adapter_lock = threading.Lock()

    connection.executemany(
        """INSERT OR IGNORE INTO score_tasks(run_id, forecast_id, updated_at)
           VALUES (?, ?, ?)""",
        [(run["id"], forecast["id"], utc_now()) for forecast in forecasts],
    )
    metrics_row = connection.execute("SELECT * FROM score_run_metrics WHERE run_id=?", (run["id"],)).fetchone()
    metrics_started_at = metrics_row["started_at"] if metrics_row else utc_now()
    idle_total = float(metrics_row["llm_idle_seconds"] or 0) if metrics_row else 0.0
    search_queue_peak = int(metrics_row["search_queue_peak"] or 0) if metrics_row else 0
    fetch_queue_peak = int(metrics_row["fetch_queue_peak"] or 0) if metrics_row else 0
    llm_queue_peak = int(metrics_row["llm_queue_peak"] or 0) if metrics_row else 0
    connection.execute(
        """INSERT INTO score_run_metrics(run_id, started_at, llm_idle_seconds,
           search_queue_peak, fetch_queue_peak, llm_queue_peak) VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(run_id) DO NOTHING""",
        (run["id"], metrics_started_at, idle_total, search_queue_peak, fetch_queue_peak, llm_queue_peak),
    )
    connection.execute("UPDATE score_run_metrics SET completed_at=NULL WHERE run_id=?", (run["id"],))
    connection.commit()

    contexts: dict[str, dict[str, Any]] = {}
    completed = 0
    for forecast in forecasts:
        existing = connection.execute(
            "SELECT * FROM evaluations WHERE run_id=? AND forecast_id=? ORDER BY created_at DESC LIMIT 1",
            (run["id"], forecast["id"]),
        ).fetchone()
        pending_evidence = connection.execute(
            "SELECT COUNT(*) FROM evidence WHERE run_id=? AND forecast_id=? AND evaluation_id IS NULL",
            (run["id"], forecast["id"]),
        ).fetchone()[0]
        task = connection.execute(
            "SELECT * FROM score_tasks WHERE run_id=? AND forecast_id=?", (run["id"], forecast["id"])
        ).fetchone()
        failed_searches = connection.execute(
            """SELECT COUNT(*) FROM score_searches WHERE run_id=? AND forecast_id=? AND status='failed'""",
            (run["id"], forecast["id"]),
        ).fetchone()[0]
        saved_searches = connection.execute(
            "SELECT COUNT(*) FROM score_searches WHERE run_id=? AND forecast_id=?",
            (run["id"], forecast["id"]),
        ).fetchone()[0]
        retry_search = bool(adapter and failed_searches)
        if existing and not evidence_file and not pending_evidence and not retry_search:
            _update_score_task(connection, run["id"], forecast["id"], llm_status="complete", error=None)
            completed += 1
            continue
        all_evidence = connection.execute(
            """SELECT * FROM evidence WHERE run_id=? AND forecast_id=?
               ORDER BY published_at DESC, retrieved_at DESC""",
            (run["id"], forecast["id"]),
        ).fetchall()
        evidence_rows = [row for row in all_evidence if _evidence_available_by(row["published_at"], run["as_of"])]
        context: dict[str, Any] = {
            "forecast": forecast,
            "queries": [],
            "query_results": {},
            "search_pending": set(),
            "search_errors": [],
            "search_seconds": float(task["search_seconds"] or 0),
            "fetch_errors": [],
            "fetch_seconds": float(task["fetch_seconds"] or 0),
            "llm_seconds": float(task["llm_seconds"] or 0),
            "llm_queue_wait_seconds": float(task["llm_queue_wait_seconds"] or 0),
            "evidence_rows": evidence_rows,
            "fetch_pending": set(),
            "selected": {},
            "fetch_prepared": False,
            "ready": False,
            "ready_monotonic": None,
            "terminal": False,
            "error_parts": [],
        }
        forecast_id = str(forecast["id"])
        contexts[forecast_id] = context
        if evidence_rows and not retry_search and (
            task["fetch_status"] in {"complete", "partial"} or not saved_searches
        ):
            current_search_status = task["search_status"]
            current_fetch_status = task["fetch_status"]
            _update_score_task(
                connection, run["id"], forecast_id,
                search_status="complete" if current_search_status in {"pending", "running"} else current_search_status,
                fetch_status="complete" if current_fetch_status in {"pending", "running"} else current_fetch_status,
                llm_status="ready", ready_at=utc_now(), error=None,
            )
            context["ready"] = True
            context["ready_monotonic"] = time.monotonic()
        elif adapter:
            queries = list(dict.fromkeys(_evaluation_query(person_name, forecast, i) for i in range(3)))
            context["queries"] = queries
            for query in queries:
                saved = connection.execute(
                    """SELECT status, results_json FROM score_searches
                       WHERE run_id=? AND forecast_id=? AND query=?""",
                    (run["id"], forecast_id, query),
                ).fetchone()
                cached_results = None
                if saved and saved["status"] == "complete":
                    try:
                        raw_results = json.loads(saved["results_json"] or "[]")
                        if isinstance(raw_results, list):
                            cached_results = [_search_result_from_dict(item) for item in raw_results if isinstance(item, dict)]
                    except (TypeError, json.JSONDecodeError):
                        cached_results = None
                if cached_results is None:
                    context["search_pending"].add(query)
                else:
                    context["query_results"][query] = cached_results
            if context["search_pending"]:
                _update_score_task(connection, run["id"], forecast_id, search_status="running", fetch_status="pending", llm_status="pending")
            else:
                _update_score_task(connection, run["id"], forecast_id, search_status="complete")
        else:
            _update_score_task(
                connection, run["id"], forecast_id,
                search_status="complete", fetch_status="complete", llm_status="ready", ready_at=utc_now(), error=None,
            )
            context["ready"] = True
            context["ready_monotonic"] = time.monotonic()
    connection.commit()

    search_errors = 0
    fetch_errors = 0
    evaluation_errors = 0
    created = 0
    search_work_iter = iter(
        (forecast_id, query)
        for forecast_id, context in contexts.items()
        for query in context["queries"]
        if query in context["search_pending"]
    )
    pending_search_work: deque[tuple[str, str]] = deque()
    search_futures: dict[Future[Any], tuple[str, str]] = {}
    fetch_futures: dict[Future[Any], str] = {}
    pending_fetch_urls: deque[str] = deque()
    queued_fetch_keys: set[str] = set()
    fetch_urls: dict[str, str] = {}
    url_waiters: dict[str, list[tuple[str, SearchResult]]] = {}
    active_llm: dict[Future[Any], dict[str, Any]] = {}
    llm_idle_since: float | None = None
    last_progress = 0.0
    last_progress_counts: tuple[int, ...] | None = None

    def _fill_search_queue() -> None:
        while len(pending_search_work) < max_queued:
            try:
                pending_search_work.append(next(search_work_iter))
            except StopIteration:
                break

    def _fill_fetch_queue() -> None:
        for key in url_waiters:
            if key in queued_fetch_keys or key in fetch_futures.values():
                continue
            pending_fetch_urls.append(key)
            queued_fetch_keys.add(key)
            if len(pending_fetch_urls) >= max_queued:
                break

    def _load_evidence(forecast_id: str) -> list[sqlite3.Row]:
        rows = connection.execute(
            """SELECT * FROM evidence WHERE run_id=? AND forecast_id=?
               ORDER BY published_at DESC, retrieved_at DESC""",
            (run["id"], forecast_id),
        ).fetchall()
        return [row for row in rows if _evidence_available_by(row["published_at"], run["as_of"])][:page_limit]

    def _make_ready(forecast_id: str, context: dict[str, Any]) -> None:
        if context["ready"]:
            return
        context["ready"] = True
        context["ready_monotonic"] = time.monotonic()
        context["evidence_rows"] = _load_evidence(forecast_id)
        _update_score_task(
            connection, run["id"], forecast_id,
            llm_status="ready", ready_at=utc_now(),
            error="; ".join(context["error_parts"]) or None,
        )
        connection.commit()

    def _finish_fetch(forecast_id: str, context: dict[str, Any]) -> None:
        if context["fetch_pending"]:
            return
        fetch_status = "partial" if context["fetch_errors"] else "complete"
        _update_score_task(
            connection, run["id"], forecast_id,
            fetch_status=fetch_status, fetch_seconds=context["fetch_seconds"],
        )
        context["evidence_rows"] = _load_evidence(forecast_id)
        _make_ready(forecast_id, context)

    def _apply_fetch(
        forecast_id: str,
        context: dict[str, Any],
        result: SearchResult,
        fetched: FetchResult | None,
        error: str | None,
        elapsed: float,
        finalize: bool = True,
    ) -> None:
        forecast = context["forecast"]
        terms = token_set(" ".join(filter(None, [forecast["subject"], forecast["expected_outcome"], forecast["canonical_summary"]])))
        if fetched:
            quote = _excerpt(fetched.text, terms)
            source_kind = "fetched_source" if quote else "search_snippet"
            if not quote:
                quote = result.snippet.strip()
        else:
            quote = result.snippet.strip()
            source_kind = "search_snippet"
        if error:
            context["fetch_errors"].append(error)
            context["error_parts"].append(f"{result.url}: {error}")
        context["fetch_seconds"] += elapsed
        if quote:
            try:
                save_evidence(
                    connection,
                    person_id=run["person_id"],
                    run_id=run["id"],
                    forecast_id=forecast_id,
                    url=result.url,
                    quote=quote[:5000],
                    title=result.title or (fetched.title if fetched else None) or None,
                    published_at=result.published_at,
                    query=result.query or None,
                    source_kind=source_kind,
                )
            except ValueError:
                pass
        connection.commit()
        context["fetch_pending"].discard(sha256_text(canonicalize_url(result.url)))
        _update_score_task(connection, run["id"], forecast_id, fetch_seconds=context["fetch_seconds"])
        if finalize and not context["fetch_pending"]:
            _finish_fetch(forecast_id, context)

    def _prepare_fetches(forecast_id: str, context: dict[str, Any]) -> None:
        nonlocal fetch_errors
        if context["fetch_prepared"] or context["search_pending"]:
            return
        context["fetch_prepared"] = True
        forecast = context["forecast"]
        if context["search_errors"]:
            _update_score_task(connection, run["id"], forecast_id, search_status="partial")
        else:
            _update_score_task(connection, run["id"], forecast_id, search_status="complete")
        all_results: list[SearchResult] = []
        for query in context["queries"]:
            all_results.extend(context["query_results"].get(query, []))
        unique: dict[str, SearchResult] = {}
        for item in all_results:
            if not _evidence_available_by(item.published_at, run["as_of"]):
                continue
            try:
                key = sha256_text(canonicalize_url(item.url))
            except ValueError:
                continue
            previous = unique.get(key)
            if previous is None or (item.published_at or "") > (previous.published_at or ""):
                unique[key] = item
        selected = list(unique.items())
        selected.sort(key=lambda pair: pair[1].url.lower())
        selected.sort(key=lambda pair: pair[1].published_at or "", reverse=True)
        selected = selected[:page_limit]
        context["selected"] = {key: item for key, item in selected}
        connection.execute(
            "UPDATE score_tasks SET selected_urls_json=?, search_seconds=?, updated_at=? WHERE run_id=? AND forecast_id=?",
            (
                json.dumps([item.url for _, item in selected], ensure_ascii=False),
                context["search_seconds"],
                utc_now(),
                run["id"],
                forecast_id,
            ),
        )
        _update_score_task(
            connection, run["id"], forecast_id,
            fetch_status="running" if selected else "complete",
        )
        connection.commit()
        cached_fetches: list[tuple[str, SearchResult, FetchResult | None, str | None]] = []
        for key, item in selected:
            cached = connection.execute(
                "SELECT status, result_metadata_json, result_blob, error, elapsed_seconds FROM score_url_cache WHERE run_id=? AND url_key=?",
                (run["id"], key),
            ).fetchone()
            if cached and cached["status"] == "complete":
                fetched = _fetch_result_from_cache(cached["result_metadata_json"], cached["result_blob"])
                if fetched:
                    cached_fetches.append((key, item, fetched, None))
                    continue
            if cached and cached["status"] == "failed":
                cached_fetches.append((key, item, None, cached["error"] or "Previously failed URL fetch"))
                fetch_errors += 1
                continue
            context["fetch_pending"].add(key)
            fetch_urls.setdefault(key, item.url)
            url_waiters.setdefault(key, []).append((forecast_id, item))
        for _, item, fetched, error in cached_fetches:
            _apply_fetch(forecast_id, context, item, fetched, error, 0.0, finalize=False)
        if not context["fetch_pending"]:
            _finish_fetch(forecast_id, context)

    def _write_evaluation(
        forecast_id: str,
        context: dict[str, Any],
        result_json: dict[str, Any],
        raw: str,
        model_name: str,
        evidence_rows: list[sqlite3.Row],
    ) -> None:
        nonlocal created
        evaluation_id = uuid.uuid4().hex
        connection.execute(
            """INSERT INTO evaluations(id, person_id, run_id, forecast_id, as_of, status, rationale,
               confidence, model_result_json, model_result_raw, model, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                evaluation_id,
                run["person_id"],
                run["id"],
                forecast_id,
                run["as_of"],
                result_json["status"],
                str(result_json["rationale"]),
                float(result_json.get("confidence", 0)),
                json.dumps(result_json, ensure_ascii=False),
                raw,
                model_name,
                utc_now(),
            ),
        )
        if evidence_rows:
            placeholders = ",".join("?" for _ in evidence_rows)
            connection.execute(
                f"UPDATE evidence SET evaluation_id=? WHERE id IN ({placeholders}) AND evaluation_id IS NULL",
                [evaluation_id, *[row["id"] for row in evidence_rows]],
            )
            connection.executemany(
                "INSERT OR IGNORE INTO evaluation_evidence(evaluation_id, evidence_id) VALUES (?, ?)",
                [(evaluation_id, row["id"]) for row in evidence_rows],
            )
        connection.commit()
        created += 1
        context["terminal"] = True
        _update_score_task(
            connection, run["id"], forecast_id, llm_status="complete",
            error="; ".join(context["error_parts"]) or None,
            search_seconds=context["search_seconds"], fetch_seconds=context["fetch_seconds"],
            llm_seconds=context["llm_seconds"], llm_queue_wait_seconds=context["llm_queue_wait_seconds"],
        )
        connection.commit()

    def _evaluate_response(
        forecast_id: str,
        context: dict[str, Any],
        response: Any,
        request_text: str,
        evidence_rows: list[sqlite3.Row],
    ) -> None:
        result_json = response.value
        evidence_map = {row["id"]: row for row in evidence_rows}
        valid_uses = []
        for usage in result_json.get("evidence_uses", []):
            if not isinstance(usage, dict):
                continue
            evidence_id = str(usage.get("evidence_id") or "")
            quote = str(usage.get("quote") or "")
            if (
                evidence_id in evidence_map
                and evidence_map[evidence_id]["source_kind"] != "search_snippet"
                and quote
                and exact_quote_in_text(quote, evidence_map[evidence_id]["quote"])
            ):
                valid_uses.append({"evidence_id": evidence_id, "quote": quote})
        result_json["evidence_uses"] = valid_uses
        only_snippets = bool(evidence_rows) and all(row["source_kind"] == "search_snippet" for row in evidence_rows)
        if result_json["status"] == "not_fulfilled" and not valid_uses:
            result_json["status"] = "unclear"
            reason = " Search snippets alone are not accepted as verification." if only_snippets else " No exact supporting evidence quote passed local validation."
            result_json["rationale"] = str(result_json["rationale"]) + reason + " Status reduced to unclear."
        deadline = _deadline_end(context["forecast"]["deadline"])
        deadline_pending = bool(deadline and date.fromisoformat(run["as_of"]) < deadline)
        if deadline_pending and result_json["status"] != "fulfilled":
            result_json["status"] = "pending"
            result_json["rationale"] = str(result_json["rationale"]) + f" The stated deadline ({context['forecast']['deadline']}) has not passed, and the evidence does not confirm that the forecast is already fulfilled; status is pending as of {run['as_of']}."
        elif result_json["status"] in {"fulfilled", "partially_fulfilled", "not_fulfilled"} and not valid_uses:
            result_json["status"] = "unclear"
            reason = " Search snippets alone are not accepted as verification." if only_snippets else " No exact supporting evidence quote passed local validation."
            result_json["rationale"] = str(result_json["rationale"]) + reason + " Status reduced to unclear."
        connection.execute(
            """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
               request_json, response_raw, status, created_at) VALUES (?, 'evaluate', ?, ?, ?, ?, ?, 'complete', ?)""",
            (run["id"], forecast_id, prompt_version, response.model, request_text, response.raw, utc_now()),
        )
        connection.commit()
        _write_evaluation(forecast_id, context, result_json, response.raw, response.model, evidence_rows)

    def _record_progress(force: bool = False) -> None:
        nonlocal last_progress, last_progress_counts, idle_total, llm_idle_since
        nonlocal search_queue_peak, fetch_queue_peak, llm_queue_peak
        now = time.monotonic()
        search_queued = len(pending_search_work)
        search_active = len(search_futures)
        fetch_queued = len(pending_fetch_urls)
        fetch_active = len(fetch_futures)
        llm_ready = sum(1 for ctx in contexts.values() if ctx["ready"] and not ctx["terminal"])
        llm_active_count = len(active_llm)
        done_count = completed + sum(1 for ctx in contexts.values() if ctx["terminal"])
        network_work = bool(search_queued or search_active or fetch_queued or fetch_active)
        if llm_active_count < llm_workers and llm_ready == 0 and network_work:
            if llm_idle_since is None:
                llm_idle_since = now
        elif llm_idle_since is not None:
            idle_total += now - llm_idle_since
            llm_idle_since = None
        current_idle = idle_total + (now - llm_idle_since if llm_idle_since is not None else 0.0)
        counts = (search_queued, search_active, fetch_queued, fetch_active, llm_ready, llm_active_count, done_count)
        if not force and now - last_progress < progress_interval and counts == last_progress_counts:
            return
        if not force and now - last_progress < progress_interval:
            return
        search_queue_peak = max(search_queue_peak, search_queued)
        fetch_queue_peak = max(fetch_queue_peak, fetch_queued)
        llm_queue_peak = max(llm_queue_peak, llm_ready)
        connection.execute(
            """INSERT INTO score_progress(run_id, recorded_at, search_queued, search_active,
               fetch_queued, fetch_active, llm_ready, llm_active, completed, total, llm_idle_seconds)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run["id"], utc_now(), search_queued, search_active, fetch_queued, fetch_active,
             llm_ready, llm_active_count, done_count, len(forecasts), current_idle),
        )
        connection.execute(
            """UPDATE score_run_metrics SET llm_idle_seconds=?, search_queue_peak=?,
               fetch_queue_peak=?, llm_queue_peak=? WHERE run_id=?""",
            (current_idle, search_queue_peak, fetch_queue_peak, llm_queue_peak, run["id"]),
        )
        connection.commit()
        print(
            f"score: поиск {search_active} активно / {search_queued} в очереди · "
            f"загрузка {fetch_active} активно / {fetch_queued} в очереди · "
            f"готовы Qwen {llm_ready} · Qwen {llm_active_count} · "
            f"завершено {done_count}/{len(forecasts)} · простой Qwen {current_idle:.1f} с",
            flush=True,
        )
        last_progress = now
        last_progress_counts = counts

    def _search_worker(query: str) -> tuple[list[SearchResult], str, float, str | None]:
        started = time.monotonic()
        try:
            results, provider, _ = _search_call(adapter, query, adapter_lock)  # type: ignore[arg-type]
            return results, provider, time.monotonic() - started, None
        except Exception as exc:
            provider = getattr(adapter, "last_provider", getattr(adapter, "provider", "unknown"))
            return [], str(provider), time.monotonic() - started, str(exc)

    def _fetch_worker(url: str) -> tuple[FetchResult | None, float, str | None]:
        started = time.monotonic()
        try:
            fetched, _ = _fetch_call(url, config, limiter)
            return fetched, time.monotonic() - started, None
        except Exception as exc:
            return None, time.monotonic() - started, str(exc)

    with ThreadPoolExecutor(max_workers=search_workers, thread_name_prefix="score-search") as search_pool, \
         ThreadPoolExecutor(max_workers=fetch_workers, thread_name_prefix="score-fetch") as fetch_pool, \
         ThreadPoolExecutor(max_workers=llm_workers, thread_name_prefix="score-llm") as llm_pool:
        while True:
            # Persist completed search calls before planning a forecast's stable,
            # bounded URL set. Only this coordinator thread touches SQLite.
            done_search = [future for future in search_futures if future.done()]
            for future in done_search:
                forecast_id, query = search_futures.pop(future)
                context = contexts[forecast_id]
                results, provider, elapsed, error = future.result()
                context["search_seconds"] += elapsed
                if error:
                    search_errors += 1
                    context["search_errors"].append(error)
                    context["error_parts"].append(f"search '{query}': {error}")
                    status = "failed"
                    results = []
                    log_search(connection, run["id"], query, provider, "outcome", 0, status, error)
                else:
                    status = "complete"
                    log_search(connection, run["id"], query, provider, "outcome", len(results), status)
                connection.execute(
                    """INSERT INTO score_searches(run_id, forecast_id, query, provider, result_count,
                       results_json, status, error, elapsed_seconds, completed_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(run_id, forecast_id, query) DO UPDATE SET provider=excluded.provider,
                       result_count=excluded.result_count, results_json=excluded.results_json,
                       status=excluded.status, error=excluded.error, elapsed_seconds=excluded.elapsed_seconds,
                       completed_at=excluded.completed_at""",
                    (run["id"], forecast_id, query, provider, len(results),
                     json.dumps([asdict(item) for item in results], ensure_ascii=False),
                     status, error, elapsed, utc_now()),
                )
                context["query_results"][query] = results
                context["search_pending"].discard(query)
                _update_score_task(connection, run["id"], forecast_id, search_seconds=context["search_seconds"])
                connection.commit()
                if not context["search_pending"]:
                    _prepare_fetches(forecast_id, context)

            done_fetch = [future for future in fetch_futures if future.done()]
            for future in done_fetch:
                key = fetch_futures.pop(future)
                fetched, elapsed, error = future.result()
                url = fetch_urls[key]
                if fetched:
                    metadata_json, result_blob = _fetch_result_cache(fetched)
                    connection.execute(
                        """INSERT INTO score_url_cache(run_id, url_key, url, status, result_metadata_json,
                           result_blob, error, elapsed_seconds, fetched_at) VALUES (?, ?, ?, 'complete', ?, ?, NULL, ?, ?)
                           ON CONFLICT(run_id, url_key) DO UPDATE SET status='complete',
                           result_metadata_json=excluded.result_metadata_json, result_blob=excluded.result_blob,
                           error=NULL, elapsed_seconds=excluded.elapsed_seconds,
                           fetched_at=excluded.fetched_at""",
                        (run["id"], key, url, metadata_json, result_blob, elapsed, utc_now()),
                    )
                else:
                    connection.execute(
                        """INSERT INTO score_url_cache(run_id, url_key, url, status, result_metadata_json,
                           result_blob, error, elapsed_seconds, fetched_at) VALUES (?, ?, ?, 'failed', NULL, NULL, ?, ?, ?)
                           ON CONFLICT(run_id, url_key) DO UPDATE SET status='failed', result_metadata_json=NULL,
                           result_blob=NULL,
                           error=excluded.error, elapsed_seconds=excluded.elapsed_seconds, fetched_at=excluded.fetched_at""",
                        (run["id"], key, url, error or "Fetch failed", elapsed, utc_now()),
                    )
                connection.commit()
                for forecast_id, result in url_waiters.pop(key, []):
                    context = contexts[forecast_id]
                    _apply_fetch(forecast_id, context, result, fetched, error, elapsed)
                    if error:
                        fetch_errors += 1

            done_llm = [future for future in active_llm if future.done()]
            for future in done_llm:
                info = active_llm.pop(future)
                forecast_id = info["forecast_id"]
                context = contexts[forecast_id]
                elapsed = time.monotonic() - info["started"]
                context["llm_seconds"] += elapsed
                try:
                    response = future.result()
                except Exception as exc:
                    evaluation_errors += 1
                    error = str(exc)
                    context["error_parts"].append(f"LLM: {error}")
                    connection.execute(
                        """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                           request_json, status, error, created_at)
                           VALUES (?, 'evaluate', ?, ?, ?, ?, 'failed', ?, ?)""",
                        (run["id"], forecast_id, prompt_version, client.model, info["request_text"], error, utc_now()),
                    )
                    context["terminal"] = True
                    _update_score_task(
                        connection, run["id"], forecast_id, llm_status="failed",
                        error="; ".join(context["error_parts"]), llm_seconds=context["llm_seconds"],
                        llm_queue_wait_seconds=context["llm_queue_wait_seconds"],
                    )
                    connection.commit()
                else:
                    _evaluate_response(forecast_id, context, response, info["request_text"], info["evidence_rows"])

            # Local queues are bounded by max_queued and submitted work never
            # exceeds the worker count. Evidence is committed before LLM use.
            _fill_search_queue()
            while pending_search_work and len(search_futures) < search_workers:
                forecast_id, query = pending_search_work.popleft()
                future = search_pool.submit(_search_worker, query)
                search_futures[future] = (forecast_id, query)
                _fill_search_queue()
            _fill_fetch_queue()
            while pending_fetch_urls and len(fetch_futures) < fetch_workers:
                key = pending_fetch_urls.popleft()
                queued_fetch_keys.discard(key)
                if key not in url_waiters or key in fetch_futures.values():
                    continue
                future = fetch_pool.submit(_fetch_worker, fetch_urls[key])
                fetch_futures[future] = key
                _fill_fetch_queue()

            for forecast_id, context in contexts.items():
                if context["queries"] and not context["fetch_prepared"] and not context["search_pending"]:
                    _prepare_fetches(forecast_id, context)

            # A single executor is the safe default for a GPU-bound model. The
            # configured pool remains available for installations that have room.
            for forecast_id, context in contexts.items():
                if len(active_llm) >= llm_workers:
                    break
                if not context["ready"] or context["terminal"] or any(
                    item["forecast_id"] == forecast_id for item in active_llm.values()
                ):
                    continue
                evidence_rows = _load_evidence(forecast_id)
                forecast = context["forecast"]
                deadline = _deadline_end(forecast["deadline"])
                deadline_pending = bool(deadline and date.fromisoformat(run["as_of"]) < deadline)
                if deadline_pending and not evidence_rows:
                    result_json = {
                        "status": "pending",
                        "rationale": f"The stated deadline ({forecast['deadline']}) has not passed as of {run['as_of']}.",
                        "confidence": 1.0,
                        "evidence_uses": [],
                    }
                    raw = json.dumps(result_json, ensure_ascii=False)
                    _write_evaluation(forecast_id, context, result_json, raw, "rule-based", evidence_rows)
                    continue
                request_data = {
                    "as_of": run["as_of"],
                    "forecast": {
                        "summary": forecast["canonical_summary"],
                        "subject": forecast["subject"],
                        "topic": forecast["topic"],
                        "expected_outcome": forecast["expected_outcome"],
                        "condition": forecast["condition"],
                        "deadline": forecast["deadline"],
                    },
                    "evidence": [
                        {
                            "evidence_id": row["id"],
                            "url": row["url"],
                            "title": row["title"],
                            "published_at": row["published_at"],
                            "quote": row["quote"],
                            "source_kind": row["source_kind"],
                        }
                        for row in evidence_rows
                    ],
                }
                request_text = json.dumps(request_data, ensure_ascii=False)
                queue_wait = max(0.0, time.monotonic() - (context["ready_monotonic"] or time.monotonic()))
                context["llm_queue_wait_seconds"] += queue_wait
                context["ready"] = False
                _update_score_task(
                    connection, run["id"], forecast_id, llm_status="running",
                    llm_queue_wait_seconds=context["llm_queue_wait_seconds"],
                )
                connection.commit()
                future = llm_pool.submit(client.ask_json, prompt, request_text, _validate_evaluation)
                active_llm[future] = {
                    "forecast_id": forecast_id,
                    "request_text": request_text,
                    "evidence_rows": evidence_rows,
                    "started": time.monotonic(),
                }

            terminal_count = completed + sum(1 for ctx in contexts.values() if ctx["terminal"])
            if terminal_count >= len(forecasts):
                break
            _record_progress()
            all_futures = [*search_futures, *fetch_futures, *active_llm]
            if all_futures:
                wait(all_futures, timeout=0.2, return_when=FIRST_COMPLETED)
            else:
                # A ready task may have been produced by a zero-result search;
                # the next pass dispatches it without blocking on network work.
                time.sleep(0.05)

    if llm_idle_since is not None:
        idle_total += time.monotonic() - llm_idle_since
        llm_idle_since = None
    connection.execute(
        """UPDATE score_run_metrics SET completed_at=?, llm_idle_seconds=?, search_queue_peak=?,
           fetch_queue_peak=?, llm_queue_peak=? WHERE run_id=?""",
        (utc_now(), idle_total, search_queue_peak, fetch_queue_peak, llm_queue_peak, run["id"]),
    )
    connection.commit()
    _record_progress(force=True)
    total_errors = search_errors + fetch_errors + evaluation_errors
    persisted_error_counts = connection.execute(
        """SELECT
           SUM(CASE WHEN search_status='partial' THEN 1 ELSE 0 END) AS search_partial,
           SUM(CASE WHEN fetch_status='partial' THEN 1 ELSE 0 END) AS fetch_partial,
           SUM(CASE WHEN llm_status='failed' THEN 1 ELSE 0 END) AS model_failed
           FROM score_tasks WHERE run_id=?""",
        (run["id"],),
    ).fetchone()
    persisted_search_errors = int(persisted_error_counts["search_partial"] or 0)
    persisted_fetch_errors = int(persisted_error_counts["fetch_partial"] or 0)
    persisted_model_errors = int(persisted_error_counts["model_failed"] or 0)
    persisted_errors = persisted_search_errors + persisted_fetch_errors + persisted_model_errors
    total_errors = max(total_errors, persisted_errors)
    if total_errors:
        mark_stage(
            connection, run["id"], "score", "partial",
            f"{persisted_search_errors} forecast(s) with search errors, "
            f"{persisted_fetch_errors} forecast(s) with fetch errors, "
            f"{persisted_model_errors} forecast(s) with model errors",
        )
    else:
        mark_stage(connection, run["id"], "score", "complete")
    return created, total_errors


def metrics_for_run(connection: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    mentions = connection.execute("SELECT COUNT(*) FROM forecast_mentions WHERE run_id=?", (run_id,)).fetchone()[0]
    unique_forecasts = connection.execute(
        """SELECT COUNT(DISTINCT f.canonical_id) FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
           JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
        (run_id,),
    ).fetchone()[0]
    sources = connection.execute(
        """SELECT COUNT(*) AS total,
           SUM(CASE WHEN EXISTS (SELECT 1 FROM source_texts st WHERE st.source_id=rs.source_id)
                    THEN 1 ELSE 0 END) AS fetched
           FROM run_sources rs WHERE rs.run_id=?""",
        (run_id,),
    ).fetchone()
    date_counts = {"exact": 0, "approximate": 0, "unknown": 0}
    dated_roots: dict[str, tuple[str | None, str]] = {}
    first_dates = connection.execute(
        """SELECT f.canonical_id, fm.first_mention_date, fm.date_precision FROM forecast_members fm
           JOIN forecast_mentions m ON m.id=fm.mention_id JOIN forecasts f ON f.id=fm.forecast_id
           WHERE m.run_id=? ORDER BY CASE WHEN fm.first_mention_date IS NULL THEN 1 ELSE 0 END,
           fm.first_mention_date, fm.added_at""",
        (run_id,),
    ).fetchall()
    for row in first_dates:
        dated_roots.setdefault(row["canonical_id"], (row["first_mention_date"], row["date_precision"] or "unknown"))
    year_roots: dict[str, set[str]] = {}
    for forecast_id, (forecast_date, precision) in dated_roots.items():
        if precision == "day":
            date_counts["exact"] += 1
        elif precision in {"month", "year"}:
            date_counts["approximate"] += 1
        else:
            date_counts["unknown"] += 1
        year = (forecast_date or "")[:4]
        if year.isdigit():
            year_roots.setdefault(year, set()).add(forecast_id)
    run = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    eval_rows = connection.execute(
        """SELECT e.*, f.canonical_id AS canonical_forecast_id FROM evaluations e
           JOIN forecasts f ON f.id=e.forecast_id WHERE e.run_id=? AND e.id=(
           SELECT e2.id FROM evaluations e2 JOIN forecasts f2 ON f2.id=e2.forecast_id
           WHERE e2.run_id=e.run_id AND f2.canonical_id=f.canonical_id
           ORDER BY e2.created_at DESC, e2.id DESC LIMIT 1)""",
        (run_id,),
    ).fetchall()
    counts = {status: 0 for status in STATUSES}
    status_by_forecast: dict[str, str] = {}
    for evaluation in eval_rows:
        status = effective_status(connection, evaluation)
        counts[status] += 1
        status_by_forecast[evaluation["canonical_forecast_id"]] = status
    mature = counts["fulfilled"] + counts["partially_fulfilled"] + counts["not_fulfilled"]
    strict_denominator = counts["fulfilled"] + counts["not_fulfilled"]
    weighted_score = (counts["fulfilled"] + 0.5 * counts["partially_fulfilled"]) / mature if mature else None
    strict = counts["fulfilled"] / strict_denominator if strict_denominator else None
    partial_rate = counts["partially_fulfilled"] / mature if mature else None
    by_type_map: dict[str, set[str]] = {}
    by_topic_map: dict[str, set[str]] = {}
    type_rows = connection.execute(
        """SELECT f.canonical_id, m.forecast_type, f.topic FROM forecast_members fm
           JOIN forecast_mentions m ON m.id=fm.mention_id JOIN forecasts f ON f.id=fm.forecast_id
           WHERE m.run_id=? ORDER BY m.created_at""",
        (run_id,),
    ).fetchall()
    root_type: dict[str, str] = {}
    root_topic: dict[str, str] = {}
    for row in type_rows:
        root_type.setdefault(row["canonical_id"], row["forecast_type"] or "unknown")
        root_topic.setdefault(row["canonical_id"], row["topic"] or "unknown")
    for forecast_id, forecast_type in root_type.items():
        by_type_map.setdefault(forecast_type, set()).add(forecast_id)
    for forecast_id, topic in root_topic.items():
        by_topic_map.setdefault(topic, set()).add(forecast_id)

    def grouped_statuses(groups: dict[str, set[str]], label: str) -> list[dict[str, Any]]:
        output = []
        for key, forecast_ids in sorted(groups.items()):
            row: dict[str, Any] = {label: key, "n": len(forecast_ids)}
            for status in STATUSES:
                row[status] = sum(1 for forecast_id in forecast_ids if status_by_forecast.get(forecast_id) == status)
            row["unscored"] = sum(1 for forecast_id in forecast_ids if forecast_id not in status_by_forecast)
            output.append(row)
        return output

    by_type = grouped_statuses(by_type_map, "type")
    by_topic = grouped_statuses(by_topic_map, "topic")
    horizon_days: list[int] = []
    horizon_groups: dict[str, set[str]] = {}
    horizon_rows = connection.execute(
        """SELECT DISTINCT f.canonical_id, f.deadline, m.forecast_date, m.date_precision
           FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
           JOIN forecasts f ON f.id=fm.forecast_id WHERE m.run_id=?
           AND m.forecast_date IS NOT NULL AND m.date_precision='day' AND length(f.deadline)=10
           ORDER BY m.forecast_date""",
        (run_id,),
    ).fetchall()
    horizon_roots: set[str] = set()
    for row in horizon_rows:
        if row["canonical_id"] in horizon_roots:
            continue
        horizon_roots.add(row["canonical_id"])
        try:
            days = (date.fromisoformat(row["deadline"]) - date.fromisoformat(row["forecast_date"])).days
            if days >= 0:
                horizon_days.append(days)
                bucket = "≤1 года" if days <= 365 else "1–3 года" if days <= 1095 else "3–5 лет" if days <= 1826 else ">5 лет"
                horizon_groups.setdefault(bucket, set()).add(row["canonical_id"])
        except ValueError:
            continue
    by_year = [{"year": year, "n": len(ids)} for year, ids in sorted(year_roots.items())]
    horizon_order = {"≤1 года": 0, "1–3 года": 1, "3–5 лет": 2, ">5 лет": 3}
    by_horizon = grouped_statuses({key: value for key, value in horizon_groups.items()}, "horizon")
    by_horizon.sort(key=lambda row: horizon_order[row["horizon"]])
    source_types = [dict(row) for row in connection.execute(
        """SELECT s.source_type, COUNT(*) AS n,
           SUM(CASE WHEN EXISTS (SELECT 1 FROM source_texts st WHERE st.source_id=s.id)
                    THEN 1 ELSE 0 END) AS fetched
           FROM run_sources rs JOIN sources s ON s.id=rs.source_id WHERE rs.run_id=? GROUP BY s.source_type ORDER BY n DESC""",
        (run_id,),
    )]
    return {
        "source_total": int(sources["total"] or 0),
        "source_fetched": int(sources["fetched"] or 0),
        "mentions": int(mentions),
        "unique_forecasts": int(unique_forecasts),
        "date_exact": int(date_counts["exact"] or 0),
        "date_approximate": int(date_counts["approximate"] or 0),
        "date_unknown": int(date_counts["unknown"] or 0),
        "evaluated": len(eval_rows),
        "status_counts": counts,
        "mature_n": mature,
        "strict_success_numerator": counts["fulfilled"],
        "strict_success_denominator": strict_denominator,
        "strict_success_rate": strict,
        "partial_success_rate": partial_rate,
        "weighted_score": weighted_score,
        "weighted_rule": "(fulfilled + 0.5 × partially_fulfilled) / mature; 0.5 is a chosen convention",
        "by_year": by_year,
        "by_type": by_type,
        "by_topic": by_topic,
        "by_horizon": by_horizon,
        "median_horizon_days": statistics.median(horizon_days) if horizon_days else None,
        "horizon_n": len(horizon_days),
        "source_types": source_types,
        "run_status": run["status"],
    }
