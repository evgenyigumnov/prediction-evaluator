"""Resumable discovery, ingestion, and forecast extraction stages."""

from __future__ import annotations

import json
import re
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
from .discovery import (
    MAX_YOUTUBE_VIDEOS_PER_RUN, SearchAdapter, SearchResult, import_search_results,
    make_completeness_audit_queries, make_discovery_query_plans, person_video_search_queries,
    search_with_provider, search_youtube_videos, youtube_video_id,
)
from .fetch import FetchError, fetch_url, is_youtube_url
from .llm import LLMError, OpenAICompatibleClient
from .normalize import (
    canonicalize_url,
    date_interval,
    exact_quote_in_text,
    find_quote_span,
    is_not_after,
    normalize_deadline_date,
    parse_date,
    safe_path_part,
    sha256_text,
)


class StageIncomplete(RuntimeError):
    pass


MAX_CONTEMPORANEOUS_PUBLICATION_LAG_DAYS = 90


FORECAST_SPEECH_ACTS = {
    "prediction", "conditional_prediction", "trend_prediction", "warning_prediction",
}
EXCLUDED_SPEECH_ACTS = {
    "wish", "promise", "intention", "call_to_action", "threat", "rhetorical",
    "evaluation", "current_or_past", "hypothetical", "warning_without_prediction", "uncertain",
}
ALL_SPEECH_ACTS = FORECAST_SPEECH_ACTS | EXCLUDED_SPEECH_ACTS


def _save_search_results(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    results: list[SearchResult],
    provider: str,
) -> int:
    added = 0
    for result in results:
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
                    "spoken_date_confidence": result.spoken_date_confidence,
                    "spoken_date_evidence": result.spoken_date_evidence,
                    "source_genre": result.source_genre,
                    "source_role": result.source_role,
                    "authorship_status": result.authorship_status,
                    "attribution": result.attribution,
                    "attribution_confidence": result.attribution_confidence,
                    "source_type": _guess_source_type(result.url),
                    "transcript_source": result.transcript_url or None,
                },
            )
            before = connection.execute(
                "SELECT 1 FROM run_sources WHERE run_id=? AND source_id=?", (run["id"], source["id"])
            ).fetchone()
            attach_source(
                connection, run["id"], source["id"], result.query, result.snippet,
                discovery_purpose=result.discovery_purpose,
                period_stratum=result.discovery_stratum,
                discovery_genre=result.discovery_genre,
                provider=result.provider or provider,
            )
            if not before:
                added += 1
        except ValueError as exc:
            # Invalid URLs remain visible in the search log; they are not fetched.
            log_search(connection, run["id"], result.query or provider, result.provider or provider, "discovery", 0, "invalid_result", str(exc))
    return added


def _triage_search_results(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    person_name: str,
    results: list[SearchResult],
    config: AppConfig,
) -> tuple[list[SearchResult], list[str]]:
    """Ask the LLM which search results are worth downloading before saving them."""
    if not results:
        return [], []
    client = OpenAICompatibleClient(config)
    if not client.configured:
        return [], ["LLM source triage is not configured; no unreviewed candidates were saved"]

    settings = config.section("pipeline")
    batch_size = max(1, int(settings.get("sourceTriageBatchSize", 20)))
    groups: dict[str, dict[str, Any]] = {}
    result_keys: list[str] = []
    for position, result in enumerate(results):
        try:
            key = canonicalize_url(result.url)
        except (TypeError, ValueError):
            key = f"invalid-url-{position}"
        result_keys.append(key)
        group = groups.setdefault(key, {
            "candidate": {
                "url": result.url,
                "title": result.title or "",
                "author_or_channel": result.author or "",
                "published_at": result.published_at,
                "source_type": _guess_source_type(result.url),
                "source_genre": result.source_genre,
                "source_role": result.source_role,
                "authorship_status": result.authorship_status,
                "provider": result.provider,
                "queries": [],
                "snippets": [],
            },
        })
        candidate = group["candidate"]
        if result.query and result.query not in candidate["queries"]:
            candidate["queries"].append(result.query)
        snippet = " ".join(str(result.snippet or "").split())[:1200]
        if snippet and snippet not in candidate["snippets"] and len(candidate["snippets"]) < 3:
            candidate["snippets"].append(snippet)
        if not candidate["title"] and result.title:
            candidate["title"] = result.title
        if not candidate["author_or_channel"] and result.author:
            candidate["author_or_channel"] = result.author

    candidates = list(groups.items())
    prompt = _prompt("triage_sources.md")
    prompt_version = sha256_text(prompt)[:16]
    approved: set[str] = set()
    errors: list[str] = []
    for batch_number, start in enumerate(range(0, len(candidates), batch_size), start=1):
        batch = candidates[start:start + batch_size]
        request_candidates = [
            {**group["candidate"], "index": index}
            for index, (_, group) in enumerate(batch)
        ]
        request_json = json.dumps({
            "person": person_name,
            "period_start": run["period_start"],
            "period_end": run["period_end"],
            "candidates": request_candidates,
        }, ensure_ascii=False)

        def validate_triage(value: dict[str, Any]) -> None:
            decisions = value.get("decisions")
            if not isinstance(decisions, list) or len(decisions) != len(batch):
                raise ValueError("Expected one source-triage decision per candidate")
            seen: set[int] = set()
            for decision in decisions:
                if not isinstance(decision, dict):
                    raise ValueError("Each source-triage decision must be an object")
                index = decision.get("index")
                if type(index) is not int or index < 0 or index >= len(batch) or index in seen:
                    raise ValueError("Source-triage decisions must use each candidate index exactly once")
                if str(decision.get("decision") or "").strip().lower() not in {"download", "skip"}:
                    raise ValueError(f"Candidate {index} decision must be download or skip")
                if not str(decision.get("reason") or "").strip():
                    raise ValueError(f"Candidate {index} requires a reason")
                seen.add(index)
            if seen != set(range(len(batch))):
                raise ValueError("Source-triage response omitted one or more candidates")

        try:
            response = client.ask_json(prompt, request_json, validate_triage)
        except (LLMError, ValueError, OSError) as exc:
            error = str(exc)
            errors.append(f"source triage batch {batch_number} failed; dropped {len(batch)} unreviewed candidate(s): {error}")
            connection.execute(
                """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                   request_json, status, error, created_at)
                   VALUES (?, 'source_triage', ?, ?, ?, ?, 'failed', ?, ?)""",
                (run["id"], f"batch-{batch_number}", prompt_version, client.model,
                 request_json, error, utc_now()),
            )
            connection.commit()
            continue

        connection.execute(
            """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
               request_json, response_raw, status, created_at)
               VALUES (?, 'source_triage', ?, ?, ?, ?, ?, 'complete', ?)""",
            (run["id"], f"batch-{batch_number}", prompt_version, response.model,
             request_json, response.raw, utc_now()),
        )
        connection.commit()
        for decision in response.value["decisions"]:
            if str(decision["decision"]).strip().lower() == "download":
                approved.add(batch[decision["index"]][0])

    # Only explicitly approved results proceed to source persistence and ingestion.
    kept = [result for result, key in zip(results, result_keys) if key in approved]
    return kept, errors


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


def _attached_youtube_video_ids(connection: sqlite3.Connection, run_id: str) -> set[str]:
    rows = connection.execute(
        """SELECT s.url FROM run_sources rs JOIN sources s ON s.id=rs.source_id
           WHERE rs.run_id=?""",
        (run_id,),
    ).fetchall()
    return {video_id for row in rows if (video_id := youtube_video_id(row["url"]))}


def youtube_discovery_needed(connection: sqlite3.Connection, run: sqlite3.Row) -> bool:
    """Whether a completed discovery stage still needs its bounded YouTube pass."""
    if len(_attached_youtube_video_ids(connection, run["id"])) >= MAX_YOUTUBE_VIDEOS_PER_RUN:
        return False
    person = connection.execute("SELECT full_name FROM people WHERE id=?", (run["person_id"],)).fetchone()
    queries = person_video_search_queries(person["full_name"]) if person else []
    if not queries:
        return False
    placeholders = ",".join("?" for _ in queries)
    completed = int(connection.execute(
        f"""SELECT COUNT(DISTINCT query) FROM search_log WHERE run_id=?
            AND provider='youtube-yt-dlp' AND status='complete' AND query IN ({placeholders})""",
        (run["id"], *queries),
    ).fetchone()[0])
    return completed < len(queries)


def _cap_youtube_results(
    results: list[SearchResult],
    existing_video_ids: set[str],
) -> tuple[list[SearchResult], set[str]]:
    """Keep all non-YouTube results and only unique YouTube IDs up to the run cap."""
    seen = set(existing_video_ids)
    kept: list[SearchResult] = []
    for result in results:
        video_id = youtube_video_id(result.url)
        if video_id is None:
            kept.append(result)
            continue
        if video_id in seen or len(seen) >= MAX_YOUTUBE_VIDEOS_PER_RUN:
            continue
        seen.add(video_id)
        kept.append(result)
    return kept, seen


def discover_stage(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    config: AppConfig,
    adapter: SearchAdapter | None,
    import_file: str | None = None,
) -> int:
    person = connection.execute("SELECT * FROM people WHERE id=?", (run["person_id"],)).fetchone()
    youtube_queries = person_video_search_queries(person["full_name"]) if person else []
    attached_youtube_ids = _attached_youtube_video_ids(connection, run["id"])
    if run["discover_status"] == "complete" and not import_file and not youtube_discovery_needed(connection, run):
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
        aliases = json_value(person["aliases_json"], [])
        pipeline_settings = config.section("pipeline")
        plans = make_discovery_query_plans(
            person["full_name"],
            [str(item) for item in aliases],
            run["period_start"],
            run["period_end"],
            max(1, int(pipeline_settings.get("maxSearchQueries", 32))),
            max(1, int(pipeline_settings.get("discoveryStratumYears", 5))),
        )
        if bool(pipeline_settings.get("includeCompletenessAudit", False)):
            plans.extend(make_completeness_audit_queries(
                person["full_name"],
                [str(item) for item in aliases],
                run["period_start"],
                run["period_end"],
                max(0, int(pipeline_settings.get("maxCompletenessAuditQueries", 8))),
                max(1, int(pipeline_settings.get("discoveryStratumYears", 5))),
            ))
        workers = max(1, int(config.section("pipeline").get("discoveryWorkers", 4)))
        fallback_lock = threading.Lock()

        def search_one(query: str):
            try:
                found, provider = search_with_provider(adapter, query, fallback_lock)
                return found, provider, None
            except Exception as exc:
                return [], getattr(adapter, "last_provider", adapter.provider), str(exc)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="discovery-search") as pool:
            futures = {pool.submit(search_one, plan.query): plan for plan in plans}
            found_by_query: dict[str, tuple[list[SearchResult], str, str | None]] = {}
            for future in futures:
                found_by_query[futures[future].query] = future.result()
        for plan in plans:
            query = plan.query
            found, provider, error = found_by_query[query]
            if error:
                errors.append(f"{query}: {error}")
                log_search(
                    connection, run["id"], query, provider, plan.purpose, 0, "failed", error,
                    plan.period_stratum, plan.genre,
                )
            else:
                for result in found:
                    result.discovery_purpose = plan.purpose
                    result.discovery_stratum = plan.period_stratum
                    result.discovery_genre = plan.genre
                results.extend(found)
                log_search(
                    connection, run["id"], query, provider, plan.purpose, len(found), "complete",
                    period_stratum=plan.period_stratum, query_genre=plan.genre,
                )
    # Search results from imports and ordinary web providers count toward the
    # same per-run YouTube ceiling as the dedicated yt-dlp search.
    results, seen_youtube_ids = _cap_youtube_results(results, attached_youtube_ids)
    if adapter and len(seen_youtube_ids) < MAX_YOUTUBE_VIDEOS_PER_RUN:
        remaining = MAX_YOUTUBE_VIDEOS_PER_RUN - len(seen_youtube_ids)
        youtube_results, youtube_counts, youtube_errors = search_youtube_videos(
            person["full_name"],
            limit=remaining,
            excluded_video_ids=seen_youtube_ids,
        )
        results.extend(youtube_results)
        for query in youtube_queries:
            if query in youtube_errors:
                error = youtube_errors[query]
                errors.append(f"{query}: {error}")
                log_search(connection, run["id"], query, "youtube-yt-dlp", "discovery", 0, "failed", error)
            else:
                log_search(
                    connection, run["id"], query, "youtube-yt-dlp", "discovery",
                    youtube_counts.get(query, 0), "complete", query_genre="youtube",
                )
    if not adapter and not import_file:
        message = "No search adapter was supplied. Enable the built-in provider chain or provide --import-file with JSONL/CSV results."
        mark_stage(connection, run["id"], "discover", "incomplete", message)
        raise StageIncomplete(message)
    results, triage_errors = _triage_search_results(
        connection, run, person["full_name"], results, config,
    )
    errors.extend(triage_errors)
    newly_attached = _save_search_results(connection, run, results, adapter.provider if adapter else "file-import")
    count = connection.execute("SELECT COUNT(*) FROM run_sources WHERE run_id=?", (run["id"],)).fetchone()[0]
    if errors:
        mark_stage(connection, run["id"], "discover", "partial", "; ".join(errors[:5]))
        if count == 0 and imported_count == 0:
            if triage_errors:
                raise StageIncomplete(
                    "No candidates passed pre-download LLM triage: " + "; ".join(triage_errors[:3])
                )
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
    forecasts = value.get("forecasts")
    if not isinstance(forecasts, list):
        raise ValueError("JSON response must have a forecasts array")
    excluded = value.get("excluded_statements")
    if not isinstance(excluded, list):
        raise ValueError("JSON response must have an excluded_statements array")
    groups: dict[str, dict[str, Any]] = {}
    for position, item in enumerate(forecasts, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"forecast item {position} must be an object")
        for key in ("parent_statement_id", "parent_quote", "atomic_id", "component_index", "summary", "quote", "expected_outcome", "speech_act"):
            if not str(item.get(key) or "").strip():
                raise ValueError(f"forecast item {position} requires non-empty {key}")
        speech_act = str(item["speech_act"]).strip().lower()
        if speech_act not in FORECAST_SPEECH_ACTS:
            raise ValueError(f"forecast item {position} has non-predictive speech_act {speech_act!r}")
        forecast_type = str(item.get("forecast_type") or "forecast").strip().lower()
        if forecast_type not in {"forecast", "conditional_scenario", "warning", "trend"}:
            raise ValueError(f"forecast item {position} has unsupported forecast_type {forecast_type!r}")
        parent_id = str(item["parent_statement_id"]).strip()
        parent_quote = " ".join(str(item["parent_quote"]).split())
        context = " ".join(str(item.get("parent_context") or "").split())
        atomic_id = str(item["atomic_id"]).strip()
        try:
            component_index = int(item["component_index"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"forecast item {position} component_index must be a positive integer") from exc
        if component_index < 1:
            raise ValueError(f"forecast item {position} component_index must be a positive integer")
        dependencies = item.get("dependencies", [])
        if not isinstance(dependencies, list):
            raise ValueError(f"forecast item {position} dependencies must be an array")
        group = groups.setdefault(parent_id, {
            "quote": parent_quote, "context": context, "ids": set(), "indices": set(),
            "signatures": set(), "atomic_texts": set(), "dependencies": [],
        })
        if group["quote"] != parent_quote or group["context"] != context:
            raise ValueError(f"parent metadata differs across components for {parent_id!r}")
        if atomic_id in group["ids"]:
            raise ValueError(f"duplicate atomic_id {atomic_id!r} in parent {parent_id!r}")
        if component_index in group["indices"]:
            raise ValueError(f"duplicate component_index {component_index} in parent {parent_id!r}")
        signature = "|".join(
            " ".join(str(item.get(key) or "").casefold().split())
            for key in ("subject", "expected_outcome", "condition", "geography", "quantitative_parameters", "deadline")
        )
        if signature in group["signatures"]:
            raise ValueError(f"duplicate atomic assertion in parent {parent_id!r}")
        group["ids"].add(atomic_id)
        group["indices"].add(component_index)
        group["signatures"].add(signature)
        group["atomic_texts"].update(
            re.sub(r"[\W_]+", "", str(item.get(key) or "").casefold())
            for key in ("summary", "expected_outcome")
        )
        item_dependencies: set[tuple[str, str]] = set()
        for dependency in dependencies:
            if not isinstance(dependency, dict):
                raise ValueError(f"forecast item {position} dependency must be an object")
            target = str(dependency.get("component_id") or "").strip()
            relation = str(dependency.get("relation") or "").strip().lower()
            if not target or target == atomic_id:
                raise ValueError(f"forecast item {position} dependency must reference another atomic_id")
            if relation not in {"conditional_on", "caused_by", "causes", "consequence_of", "enables", "depends_on"}:
                raise ValueError(f"forecast item {position} has unsupported dependency relation {relation!r}")
            if (target, relation) in item_dependencies:
                raise ValueError(f"forecast item {position} repeats dependency {target!r}/{relation!r}")
            item_dependencies.add((target, relation))
            group["dependencies"].append((atomic_id, target))
    for parent_id, group in groups.items():
        compact_parent = re.sub(r"[\W_]+", "", group["quote"].casefold())
        if len(group["ids"]) > 1 and compact_parent in group["atomic_texts"]:
            raise ValueError(f"parent utterance was also returned as an atomic child in {parent_id!r}")
        for source_id, target_id in group["dependencies"]:
            if target_id not in group["ids"]:
                raise ValueError(f"dependency {source_id!r} references unknown atomic_id {target_id!r} in {parent_id!r}")

    for position, item in enumerate(excluded, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"excluded statement {position} must be an object")
        for key in ("quote", "speech_act", "exclusion_reason"):
            if not str(item.get(key) or "").strip():
                raise ValueError(f"excluded statement {position} requires non-empty {key}")
        speech_act = str(item["speech_act"]).strip().lower()
        if speech_act not in EXCLUDED_SPEECH_ACTS:
            raise ValueError(f"excluded statement {position} has unsupported speech_act {speech_act!r}")
        attribution = str(item.get("attribution") or "unclear").strip().lower()
        if attribution not in {"self", "interview_answer", "other", "unclear"}:
            raise ValueError(f"excluded statement {position} has unsupported attribution {attribution!r}")


def _repair_unmatched_extraction_quotes(
    value: dict[str, Any],
    fragment: str,
    person_name: str,
    client: OpenAICompatibleClient,
) -> dict[str, Any]:
    """Use the LLM as a semantic fallback when CPU exact-text lookup misses."""
    forecasts = value.get("forecasts", [])
    excluded = value.get("excluded_statements", [])
    needs_repair = False
    for item in [*forecasts, *excluded]:
        if not exact_quote_in_text(str(item.get("quote") or ""), fragment):
            needs_repair = True
            break
        parent_quote = str(item.get("parent_quote") or item.get("quote") or "")
        parent_context = str(item.get("parent_context") or "")
        if not exact_quote_in_text(parent_quote, fragment) or (
            parent_context and not exact_quote_in_text(parent_context, fragment)
        ):
            needs_repair = True
            break
    if not needs_repair:
        return {"value": value}

    prompt = _prompt("verify_extraction_support.md")
    prompt_version = sha256_text(prompt)[:16]
    request = {
        "person": person_name,
        "source_fragment": fragment,
        "forecasts": [
            {
                "index": index,
                "summary": item.get("summary", ""),
                "subject": item.get("subject", ""),
                "expected_outcome": item.get("expected_outcome", ""),
                "condition": item.get("condition", ""),
                "deadline": item.get("deadline", ""),
                "speech_act": item.get("speech_act", ""),
                "attribution": item.get("attribution", ""),
                "candidate_quote": item.get("quote", ""),
                "parent_statement_id": item.get("parent_statement_id", f"p{index + 1}"),
                "parent_quote": item.get("parent_quote", ""),
                "parent_context": item.get("parent_context", ""),
            }
            for index, item in enumerate(forecasts)
        ],
        "excluded_statements": [
            {
                "index": index,
                "candidate_quote": item.get("quote", ""),
                "speech_act": item.get("speech_act", ""),
                "exclusion_reason": item.get("exclusion_reason", ""),
                "attribution": item.get("attribution", ""),
                "parent_statement_id": item.get("parent_statement_id", f"x{index + 1}"),
                "parent_quote": item.get("parent_quote", ""),
                "parent_context": item.get("parent_context", ""),
            }
            for index, item in enumerate(excluded)
        ],
    }
    request_json = json.dumps(request, ensure_ascii=False)

    def validate(value: dict[str, Any]) -> None:
        def indexed(rows: Any, expected_count: int, label: str) -> dict[int, dict[str, Any]]:
            if not isinstance(rows, list) or len(rows) != expected_count:
                raise ValueError(f"Expected one {label} result per candidate")
            parsed: dict[int, dict[str, Any]] = {}
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"Each {label} result must be an object")
                index = row.get("index")
                if type(index) is not int or index < 0 or index >= expected_count or index in parsed:
                    raise ValueError(f"{label} results must use each candidate index exactly once")
                parsed[index] = row
            if set(parsed) != set(range(expected_count)):
                raise ValueError(f"{label} response omitted one or more candidates")
            return parsed

        forecast_results = indexed(value.get("forecasts"), len(forecasts), "forecast")
        for index, row in forecast_results.items():
            if str(row.get("support") or "").strip().lower() not in {"supported", "unsupported", "unclear"}:
                raise ValueError(f"Forecast {index} support must be supported, unsupported, or unclear")
            if not str(row.get("reason") or "").strip():
                raise ValueError(f"Forecast {index} requires a support rationale")
            if str(row.get("support") or "").strip().lower() == "supported":
                if str(row.get("evidence_kind") or "").strip().lower() not in {"verbatim", "paraphrase"}:
                    raise ValueError(f"Supported forecast {index} requires an evidence kind")
                if not str(row.get("evidence_text") or "").strip():
                    raise ValueError(f"Supported forecast {index} requires evidence text")

        excluded_results = indexed(value.get("excluded_statements"), len(excluded), "excluded-statement")
        for index, row in excluded_results.items():
            if not isinstance(row.get("present"), bool):
                raise ValueError(f"Excluded statement {index} requires a present boolean")
            if not str(row.get("reason") or "").strip():
                raise ValueError(f"Excluded statement {index} requires a rationale")
            if row["present"]:
                if str(row.get("evidence_kind") or "").strip().lower() not in {"verbatim", "paraphrase"}:
                    raise ValueError(f"Present excluded statement {index} requires an evidence kind")
                if not str(row.get("evidence_text") or "").strip():
                    raise ValueError(f"Present excluded statement {index} requires evidence text")

    try:
        response = client.ask_json(prompt, request_json, validate)
    except (LLMError, ValueError, OSError) as exc:
        return {
            "value": {"forecasts": [], "excluded_statements": []},
            "request_json": request_json,
            "prompt_version": prompt_version,
            "error": str(exc),
        }

    forecast_results = {row["index"]: row for row in response.value["forecasts"]}
    verified_forecasts: list[dict[str, Any]] = []
    for index, item in enumerate(forecasts):
        decision = forecast_results[index]
        if str(decision["support"]).strip().lower() != "supported":
            continue
        verified = dict(item)
        verified["quote"] = str(decision["evidence_text"]).strip()
        verified["parent_quote"] = str(decision.get("parent_text") or decision["evidence_text"]).strip()
        verified["parent_context"] = str(decision.get("parent_context") or "").strip()
        evidence_kind = str(decision["evidence_kind"]).strip().lower()
        verified["quote_type"] = "llm_verified_verbatim" if evidence_kind == "verbatim" else "llm_paraphrase"
        verified["source_support_verification"] = {
            "method": "llm_semantic_fallback",
            "status": "supported",
            "evidence_kind": evidence_kind,
            "rationale": str(decision["reason"]).strip(),
        }
        verified_forecasts.append(verified)

    excluded_results = {row["index"]: row for row in response.value["excluded_statements"]}
    verified_excluded: list[dict[str, Any]] = []
    for index, item in enumerate(excluded):
        decision = excluded_results[index]
        if not decision["present"]:
            continue
        verified = dict(item)
        verified["quote"] = str(decision["evidence_text"]).strip()
        verified["parent_quote"] = str(decision.get("parent_text") or decision["evidence_text"]).strip()
        verified["parent_context"] = str(decision.get("parent_context") or "").strip()
        evidence_kind = str(decision["evidence_kind"]).strip().lower()
        verified["quote_type"] = "llm_verified_verbatim" if evidence_kind == "verbatim" else "llm_paraphrase"
        verified["source_support_verification"] = {
            "method": "llm_semantic_fallback",
            "status": "present",
            "evidence_kind": evidence_kind,
            "rationale": str(decision["reason"]).strip(),
        }
        verified_excluded.append(verified)

    return {
        "value": {"forecasts": verified_forecasts, "excluded_statements": verified_excluded},
        "request_json": request_json,
        "response_raw": response.raw,
        "model": response.model,
        "prompt_version": prompt_version,
    }


def _prompt(name: str) -> str:
    return (Path(__file__).parent / "prompts" / name).read_text(encoding="utf-8")


def _source_fallback_date(source: sqlite3.Row | dict[str, Any], death_date: str | None = None) -> tuple[str | None, str, float, dict[str, Any]]:
    """Use imported speech-date metadata only when quoted in fetched source text.

    Search-provider metadata is an untrusted lead. Its evidence must state the
    candidate date and occur verbatim in the fetched source text before it can
    establish a statement date.
    """
    spoken_at = source["spoken_at"]
    confidence = source["spoken_date_confidence"]
    raw_evidence = str(source["spoken_date_evidence"] or "").strip()
    evidence_basis = "source_text_quote"
    evidence_quote = raw_evidence
    provenance = ""
    # Trusted imported provenance is opt-in JSON: {basis, quote, provenance}.
    # The quote is still checked against both the candidate date and fetched text.
    try:
        imported_evidence = json.loads(raw_evidence)
    except (TypeError, json.JSONDecodeError):
        imported_evidence = None
    if isinstance(imported_evidence, dict):
        evidence_basis = str(imported_evidence.get("basis") or "source_text_quote")
        evidence_quote = str(imported_evidence.get("quote") or "").strip()
        provenance = str(imported_evidence.get("provenance") or "").strip()
    precision = source["spoken_precision"] or "unknown"
    if isinstance(source, dict):
        text_content = str(source.get("text_content") or "")
    else:
        text_content = str(source["text_content"] or "") if "text_content" in source.keys() else ""
    evidence_context = _date_evidence_context(evidence_quote, text_content) if evidence_quote and text_content else evidence_quote
    quote_is_valid = bool(
        spoken_at and isinstance(confidence, (int, float)) and confidence >= 0.8
        and evidence_quote and text_content
        and evidence_basis in {"source_text_quote", "authenticated_primary_artifact"}
        and (evidence_basis != "authenticated_primary_artifact" or provenance)
        and _date_evidence_matches(str(spoken_at), precision, evidence_quote)
        and exact_quote_in_text(evidence_quote, text_content)
    )
    candidate_evidence = {
        "status": "unverified_statement_date_candidate",
        "candidate_date": spoken_at,
        "candidate_precision": precision,
        "candidate_evidence": evidence_quote or None,
        "source_url": source["url"],
        "source_title": source["title"],
        "source_publication_date": source["published_at"],
    }
    if not spoken_at:
        return None, "unknown", 0.0, {
            "status": "unknown",
            "reason": "No statement-date candidate or supporting evidence was supplied.",
        }
    if death_date and not is_not_after(spoken_at, death_date):
        return None, "unknown", 0.0, {
            **candidate_evidence, "status": "rejected_after_death", "death_date": death_date,
        }
    authenticated_primary = evidence_basis == "authenticated_primary_artifact" and bool(provenance)
    contemporaneous = _contemporaneous_statement_date(str(spoken_at), precision, source["published_at"])
    explicit_dated_recording = bool(
        _date_context_has_explicit_recording_marker(evidence_context)
        and _date_quote_is_in_source_header(evidence_quote, text_content)
        and (not source["published_at"] or contemporaneous)
    )
    quote_has_statement_context = _date_quote_has_statement_context(evidence_context)
    if quote_is_valid and (
        authenticated_primary or explicit_dated_recording or (contemporaneous and quote_has_statement_context)
    ):
        return spoken_at, precision, float(confidence), {
            "basis": evidence_basis if authenticated_primary else "explicit_dated_recording" if explicit_dated_recording else "contemporaneous_source_quote",
            "quote": evidence_quote,
            "context": evidence_context if explicit_dated_recording else None,
            "provenance": provenance or str(source["url"]), "imported_spoken_date": True,
            "source_url": source["url"], "source_title": source["title"],
            "source_publication_date": source["published_at"],
        }
    return None, "unknown", 0.4, {
        **candidate_evidence,
        "reason": (
            "Imported date metadata needs a matching quote and contemporaneous publication "
            "(within 90 days at day/month precision; same publication year at year precision), "
            "or authenticated primary-artifact provenance."
        ),
    }


def _contemporaneous_statement_date(statement_date: str, statement_precision: str, publication_date: str | None) -> bool:
    """Check that ordinary source publication corroborates the candidate date.

    Year-only dates are comparable only within the same calendar year. For day
    or month precision, publication must be at/after the whole statement-date
    interval and no more than 90 days after its earliest possible date.
    """
    parsed_statement, parsed_statement_precision = parse_date(statement_date)
    parsed_publication, publication_precision = parse_date(publication_date)
    if (
        not parsed_statement or not parsed_publication
        or parsed_statement_precision != statement_precision
        or not publication_precision
    ):
        return False
    if statement_precision == "year" or publication_precision == "year":
        return parsed_statement[:4] == parsed_publication[:4]
    statement_interval = date_interval(parsed_statement)
    publication_interval = date_interval(parsed_publication)
    if not statement_interval or not publication_interval:
        return False
    statement_start, statement_end = statement_interval
    publication_start, publication_end = publication_interval
    if (
        statement_precision == "day" and publication_precision == "day"
        and statement_start == publication_start
    ):
        return True
    # Overlapping coarse intervals cannot establish which date came first.
    if statement_end >= publication_start:
        return False
    latest_possible_lag = (publication_end - statement_start).days
    return 0 <= latest_possible_lag <= MAX_CONTEMPORANEOUS_PUBLICATION_LAG_DAYS


def _date_quote_has_statement_context(quote: str) -> bool:
    """Require wording that ties a date to an utterance, not a page date."""
    folded = quote.casefold()
    utterance_markers = (
        "said", "stated", "spoke", "interview", "recorded", "recording",
        "speech", "address", "statement", "transcript", "broadcast", "predicted",
        "forecast", "told", "remarks", "conference", "held on", "delivered on",
        "\u0441\u043a\u0430\u0437", "\u0437\u0430\u044f\u0432",
        "\u0432\u044b\u0441\u0442\u0443\u043f", "\u0438\u043d\u0442\u0435\u0440\u0432\u044c\u044e",
        "\u0437\u0430\u043f\u0438\u0441", "\u0441\u0442\u0435\u043d\u043e\u0433\u0440\u0430\u043c",
        "\u0440\u0435\u0447", "\u044d\u0444\u0438\u0440", "\u0442\u0440\u0430\u043d\u0441\u043b\u044f\u0446",
    )
    return any(marker in folded for marker in utterance_markers)


def _date_evidence_context(evidence: str, source_text: str, radius: int = 220) -> str:
    """Return the local source passage around an exact date quote."""
    span = find_quote_span(evidence, source_text) if evidence and source_text else None
    if not span:
        return evidence
    start, end = span
    return source_text[max(0, start - radius):min(len(source_text), end + radius)]


def _date_quote_is_in_source_header(evidence: str, source_text: str, max_header_chars: int = 4000) -> bool:
    """Only treat source-level recording dates as global metadata before transcript text."""
    span = find_quote_span(evidence, source_text) if evidence and source_text else None
    if not span:
        return False
    header_end = min(len(source_text), max_header_chars)
    transcript_marker = re.search(
        r"(?:\[\s*\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\s*\]|^\s*\d{1,2}:\d{2}:\d{2}\s*$)",
        source_text, flags=re.MULTILINE,
    )
    if transcript_marker:
        header_end = min(header_end, transcript_marker.start())
    return span[0] < header_end


def _date_context_has_explicit_recording_marker(context: str) -> bool:
    """Recognize source text that explicitly dates an interview, recording, or broadcast."""
    folded = " ".join(context.casefold().split())
    patterns = (
        r"\b(?:в эфире|эфир|интервью|выступлен\w*|трансляц\w*|стенограмм\w*|транскрипт\w*|запис\w*|выпуск)\b.{0,160}\b(?:от|датирован\w*|состоял\w*)\b",
        r"\b(?:дата\s+(?:эфира|интервью|записи|выступления|трансляции))\s*[:—-]",
        r"\b(?:broadcast|recording|interview|speech|transcript|episode)\b.{0,160}\b(?:on|from|dated)\b",
        r"\b(?:date\s+of|recorded\s+on|broadcast\s+on|interview\s+on|transcript\s+from)\b",
    )
    return any(re.search(pattern, folded) for pattern in patterns)


def _direct_statement_date_from_source_text(source_text: str) -> tuple[str | None, str, str]:
    """Find a date explicitly attached to a recording or utterance in source text."""
    header_end = min(len(source_text), 4000)
    transcript_marker = re.search(
        r"(?:\[\s*\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\s*\]|^\s*\d{1,2}:\d{2}:\d{2}\s*$)",
        source_text, flags=re.MULTILINE,
    )
    if transcript_marker:
        header_end = min(header_end, transcript_marker.start())
    source_header = source_text[:header_end]
    date_token = (
        r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4}|"
        r"\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|"
        r"january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}|"
        r"(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|"
        r"january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}|"
        r"(?:19|20|21)\d{2})"
    )
    patterns = (
        rf"\b(?:в эфире|эфир|интервью|выступлен\w*|трансляц\w*|стенограмм\w*|транскрипт\w*|запис\w*|выпуск)\b[^\n.!?]{{0,180}}?\bот\s+({date_token})",
        rf"\b(?:дата\s+(?:эфира|интервью|записи|выступления|трансляции))\s*[:—-]?\s*({date_token})",
        rf"\b(?:broadcast|recording|interview|speech|transcript|episode)\b[^\n.!?]{{0,180}}?\b(?:on|from|dated)\s+({date_token})",
        rf"\b(?:date\s+of\s+(?:the\s+)?(?:broadcast|recording|interview|speech)|recorded\s+on|broadcast\s+on|interview\s+on|transcript\s+from)\s*[:—-]?\s*({date_token})",
    )
    for pattern in patterns:
        match = re.search(pattern, source_header, flags=re.IGNORECASE)
        if not match:
            continue
        candidate, precision = parse_date(match.group(1))
        if candidate and precision in {"year", "month", "day"}:
            return candidate, precision, match.group(1)
    return None, "unknown", ""


def _resolve_statement_date_candidate(
    source: sqlite3.Row | dict[str, Any],
    candidate_date: str | None,
    candidate_precision: str,
    date_quote: str,
    death_date: str | None,
) -> tuple[str | None, str, float, dict[str, Any]]:
    """Validate an extracted date against its exact quote and source context."""
    text_content = str(source.get("text_content") or "") if isinstance(source, dict) else str(source["text_content"] or "") if "text_content" in source.keys() else ""
    candidate_quote_valid = bool(
        candidate_date and date_quote and text_content
        and exact_quote_in_text(date_quote, text_content)
        and _date_evidence_matches(candidate_date, candidate_precision, date_quote)
    )
    candidate_context = _date_evidence_context(date_quote, text_content) if candidate_quote_valid else date_quote
    candidate_rejected_after_death = bool(
        candidate_date and death_date and not is_not_after(candidate_date, death_date)
    )
    candidate_explicitly_dated = bool(
        candidate_quote_valid
        and _date_context_has_explicit_recording_marker(candidate_context)
        and _date_quote_is_in_source_header(date_quote, text_content)
        and (not source["published_at"] or _contemporaneous_statement_date(candidate_date, candidate_precision, source["published_at"]))
    )
    candidate_contemporaneous = bool(
        candidate_quote_valid
        and _contemporaneous_statement_date(candidate_date, candidate_precision, source["published_at"])
        and _date_quote_has_statement_context(candidate_context)
    )
    if (candidate_explicitly_dated or candidate_contemporaneous) and not candidate_rejected_after_death:
        basis = "explicit_dated_recording" if candidate_explicitly_dated else "contemporaneous_source_quote"
        date_evidence: dict[str, Any] = {
            "basis": basis,
            "quote": date_quote,
            "source_url": source["url"],
            "source_title": source["title"],
            "source_publication_date": source["published_at"],
        }
        if candidate_explicitly_dated:
            date_evidence["context"] = candidate_context
            date_evidence["provenance"] = str(source["url"])
        return candidate_date, candidate_precision, 0.95, date_evidence

    statement_date, statement_precision, date_confidence, date_evidence = _source_fallback_date(source, death_date)
    if candidate_date:
        if candidate_rejected_after_death:
            candidate_status = "rejected_after_death"
            date_confidence = 0.0 if not statement_date else date_confidence
        elif candidate_quote_valid:
            candidate_status = "unverified_retrospective_candidate"
            if not statement_date:
                date_confidence = min(date_confidence, 0.4)
        else:
            candidate_status = "unverified_extraction_candidate"
            if not statement_date:
                date_confidence = min(date_confidence, 0.4)
        verified_source_date_evidence = date_evidence
        date_evidence = {
            **(verified_source_date_evidence if statement_date else {}),
            "status": candidate_status if not statement_date else "verified_source_date_with_unverified_extraction_candidate",
            "candidate_status": candidate_status,
            "candidate_date": candidate_date,
            "candidate_precision": candidate_precision,
            "candidate_evidence": date_quote,
            "verified_source_date_evidence": verified_source_date_evidence,
            "source_url": source["url"],
            "source_publication_date": source["published_at"],
        }
    if statement_date and death_date and not is_not_after(statement_date, death_date):
        date_evidence = {
            "status": "rejected_after_death", "candidate_date": statement_date,
            "death_date": death_date, "prior_evidence": date_evidence,
        }
        statement_date, statement_precision, date_confidence = None, "unknown", 0.0
    return statement_date, statement_precision if statement_date else "unknown", date_confidence, date_evidence


def _date_evidence_matches(value: str, precision: str, evidence: str) -> bool:
    if not evidence:
        return False
    parsed, parsed_precision = parse_date(value)
    if not parsed or parsed_precision != precision:
        return False
    if precision == "year":
        return bool(re.search(rf"(?<!\d){re.escape(parsed)}(?!\d)", evidence))
    if precision == "month":
        year, month = map(int, parsed.split("-"))
        month_names = {
            1: ("january", "\u044f\u043d\u0432\u0430\u0440"), 2: ("february", "\u0444\u0435\u0432\u0440\u0430\u043b"),
            3: ("march", "\u043c\u0430\u0440\u0442"), 4: ("april", "\u0430\u043f\u0440\u0435\u043b"),
            5: ("may", "\u043c\u0430\u044f", "\u043c\u0430\u0439"), 6: ("june", "\u0438\u044e\u043d"),
            7: ("july", "\u0438\u044e\u043b"), 8: ("august", "\u0430\u0432\u0433\u0443\u0441\u0442"),
            9: ("september", "\u0441\u0435\u043d\u0442\u044f\u0431\u0440"), 10: ("october", "\u043e\u043a\u0442\u044f\u0431\u0440"),
            11: ("november", "\u043d\u043e\u044f\u0431\u0440"), 12: ("december", "\u0434\u0435\u043a\u0430\u0431\u0440"),
        }
        return bool(re.search(rf"(?<!\d){year:04d}[-/.]{month:02d}(?!\d)", evidence)) or (
            bool(re.search(rf"(?<!\d){year:04d}(?!\d)", evidence))
            and any(name in evidence.casefold() for name in month_names[month])
        )
    day = date.fromisoformat(parsed)
    numeric_forms = (day.strftime("%Y-%m-%d"), day.strftime("%d.%m.%Y"), day.strftime("%d/%m/%Y"), day.strftime("%Y/%m/%d"))
    if any(form in evidence for form in numeric_forms):
        return True
    month_names = {
        1: ("january", "jan", "январ"), 2: ("february", "feb", "феврал"),
        3: ("march", "mar", "март"), 4: ("april", "apr", "апрел"),
        5: ("may", "май"), 6: ("june", "jun", "июн"),
        7: ("july", "jul", "июл"), 8: ("august", "aug", "август"),
        9: ("september", "sep", "sept", "сентябр"), 10: ("october", "oct", "октябр"),
        11: ("november", "nov", "ноябр"), 12: ("december", "dec", "декабр"),
    }
    month_pattern = "|".join(re.escape(name) for name in month_names[day.month])
    month_first = re.search(
        rf"(?:{month_pattern})\s+{day.day}(?:st|nd|rd|th)?[,]?\s+{day.year}(?!\d)", evidence, re.IGNORECASE
    )
    day_first = re.search(
        rf"(?<!\d){day.day}\s+(?:{month_pattern})[,]?\s+{day.year}(?:\s*(?:года|г\.?))?(?!\d)", evidence, re.IGNORECASE
    )
    return bool(month_first or day_first)


def _legacy_speech_act(item: dict[str, Any]) -> str:
    speech_act = str(item.get("speech_act") or "").strip().lower()
    if speech_act:
        return speech_act
    # Compatibility for saved extraction payloads produced before speech-act
    # classification became explicit. New LLM responses are validated above.
    forecast_type = str(item.get("forecast_type") or "forecast").strip().lower()
    return {
        "conditional_scenario": "conditional_prediction",
        "trend": "trend_prediction",
        "warning": "warning_prediction",
        "wish": "wish",
        "opinion": "evaluation",
    }.get(forecast_type, "prediction")


def _persist_excluded_statement(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    source: sqlite3.Row | dict[str, Any],
    fragment: str,
    chunk_start: int,
    item: dict[str, Any],
    prompt_version: str,
    model: str,
    raw: str,
    item_number: int,
) -> None:
    quote = str(item.get("quote") or "").strip()
    quote_type = str(item.get("quote_type") or "verbatim").strip().lower()
    if not quote:
        raise ValueError("Excluded statement requires evidence text")
    if quote_type not in {"verbatim", "llm_verified_verbatim", "llm_paraphrase"}:
        raise ValueError(f"Unsupported excluded-statement quote_type {quote_type!r}")
    parent_quote = " ".join(str(item.get("parent_quote") or quote).split())
    parent_context = " ".join(str(item.get("parent_context") or "").split())
    if quote_type == "verbatim":
        if not exact_quote_in_text(quote, fragment):
            raise ValueError(f"Excluded statement quote is not an exact source-fragment quote: {quote[:120]!r}")
        if not exact_quote_in_text(parent_quote, fragment):
            raise ValueError(f"Excluded parent quote is not an exact source-fragment quote: {parent_quote[:120]!r}")
        if parent_context and not exact_quote_in_text(parent_context, fragment):
            raise ValueError(f"Excluded parent context is not an exact source-fragment quote: {parent_context[:120]!r}")
    speech_act = _legacy_speech_act(item)
    if speech_act not in EXCLUDED_SPEECH_ACTS:
        raise ValueError(f"Excluded statement has unsupported speech_act {speech_act!r}")
    attribution = str(item.get("attribution") or "unclear").strip().lower()
    if attribution not in {"self", "interview_answer", "other", "unclear"}:
        attribution = "unclear"
    span = find_quote_span(quote, str(source["text_content"]), chunk_start) if quote_type == "verbatim" else None
    locator = str(item.get("locator") or "").strip()
    if not locator or locator.casefold() == "unknown":
        locator = f"characters {span[0]}-{span[1]}" if span else f"fragment characters {chunk_start}-{chunk_start + len(fragment)}"
    parent_statement_id = str(item.get("parent_statement_id") or f"excluded-{item_number}").strip()
    normalized = {
        **item,
        "quote": quote,
        "parent_statement_id": parent_statement_id,
        "parent_quote": parent_quote,
        "parent_context": parent_context,
        "speech_act": speech_act,
        "attribution": attribution,
    }
    connection.execute(
        """INSERT OR IGNORE INTO excluded_statements(
           id, person_id, run_id, source_id, parent_statement_id, parent_quote, parent_context,
           quote, summary, locator, speech_act, exclusion_reason, attribution, extraction_json,
           extraction_raw, prompt_version, model, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            uuid.uuid4().hex, run["person_id"], run["id"], source["id"], parent_statement_id,
            parent_quote, parent_context, quote, str(item.get("summary") or "").strip() or None,
            locator, speech_act, str(item.get("exclusion_reason") or "Excluded as a non-predictive speech act."),
            attribution, json.dumps(normalized, ensure_ascii=False), raw, prompt_version, model, utc_now(),
        ),
    )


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
           JOIN source_texts st ON st.source_id=s.id WHERE rs.run_id=? AND rs.status != 'extracted'
           AND COALESCE(rs.discovery_purpose, 'unknown') != 'completeness_audit'"""
        + source_filter
        + " ORDER BY s.published_at, s.id",
        parameters,
    ).fetchall()
    prompt = _prompt("extract_forecasts.md")
    prompt_version = sha256_text(prompt)[:16]
    settings = config.section("pipeline")
    chunk_size = int(settings.get("chunkChars", 18_000))
    overlap = int(settings.get("chunkOverlap", 1_000))
    person = connection.execute("SELECT full_name, death_date FROM people WHERE id=?", (run["person_id"],)).fetchone()
    person_name = person["full_name"]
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
                death_date=person["death_date"],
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
    *,
    death_date: str | None = None,
) -> dict[str, Any]:
    # The source publication date does not date the quoted speech. Archives and
    # retrospective articles remain candidates; extracted statement dates are
    # independently checked against their own evidence and the research window.
    chunks: list[dict[str, Any]] = []
    try:
        for chunk_start, chunk_end, fragment in _chunks(source["text_content"], chunk_size, overlap):
            user = json.dumps(
                {
                    "person": person_name,
                    "source_title": source["title"],
                    "source_author": source["author"],
                    "publication_date": source["published_at"],
                    "source_spoken_date": source.get("spoken_at"),
                    "source_spoken_date_confidence": source.get("spoken_date_confidence"),
                    "source_spoken_date_evidence": source.get("spoken_date_evidence"),
                    "author_death_date": death_date,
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
            quote_check = _repair_unmatched_extraction_quotes(
                response.value, fragment, person_name, client,
            )
            chunk_result = {
                "chunk_start": chunk_start,
                "chunk_end": chunk_end,
                "fragment": fragment,
                "user": user,
                "value": quote_check["value"],
                "raw": response.raw,
                "model": response.model,
            }
            if quote_check.get("request_json") is not None:
                chunk_result.update({
                    "quote_check_request": quote_check["request_json"],
                    "quote_check_response": quote_check.get("response_raw"),
                    "quote_check_model": quote_check.get("model") or client.model,
                    "quote_check_prompt_version": quote_check["prompt_version"],
                    "quote_check_error": quote_check.get("error"),
                })
            chunks.append(chunk_result)
            if quote_check.get("error"):
                return {
                    "outside_period": False,
                    "chunks": chunks,
                    "error": str(quote_check["error"]),
                }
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
        if chunk.get("quote_check_request") is not None:
            quote_check_error = chunk.get("quote_check_error")
            connection.execute(
                """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                   request_json, response_raw, status, error, created_at)
                   VALUES (?, 'extract_quote_verification', ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run["id"], source["id"], chunk["quote_check_prompt_version"],
                    chunk.get("quote_check_model") or client.model, chunk["quote_check_request"],
                    chunk.get("quote_check_response"), "failed" if quote_check_error else "complete",
                    quote_check_error, utc_now(),
                ),
            )
        for excluded_number, excluded_item in enumerate(chunk["value"].get("excluded_statements", []), start=1):
            if isinstance(excluded_item, dict):
                _persist_excluded_statement(
                    connection, run, source, fragment, chunk_start, excluded_item,
                    prompt_version, chunk["model"], chunk["raw"], excluded_number,
                )
        for item_number, item in enumerate(chunk["value"]["forecasts"], start=1):
            if not isinstance(item, dict):
                continue
            summary = str(item.get("summary") or "").strip()
            quote = str(item.get("quote") or "").strip()
            attribution = str(item.get("attribution") or "unclear").strip().lower()
            quote_type = str(item.get("quote_type") or "verbatim").strip().lower()
            if not summary or not quote or attribution not in {"self", "interview_answer"}:
                continue
            if quote_type not in {"verbatim", "llm_verified_verbatim", "llm_paraphrase"}:
                raise ValueError(f"Unsupported forecast quote_type {quote_type!r}")
            if quote_type == "verbatim" and not exact_quote_in_text(quote, fragment):
                raise ValueError(f"Atomic forecast quote is not an exact source-fragment quote: {quote[:120]!r}")
            parent_statement_id = str(item.get("parent_statement_id") or f"legacy-{item_number}").strip()
            parent_quote = " ".join(str(item.get("parent_quote") or quote).split())
            parent_context = " ".join(str(item.get("parent_context") or "").split())
            atomic_id = str(item.get("atomic_id") or item.get("component_id") or f"atomic-{item_number}").strip()
            try:
                atomic_index = int(item.get("component_index") or item.get("atomic_index") or item_number)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid atomic component index in extraction item {item_number}") from exc
            if not parent_statement_id or not parent_quote or not atomic_id or atomic_index < 1:
                raise ValueError(f"Invalid parent or atomic metadata in extraction item {item_number}")
            if quote_type == "verbatim":
                if not exact_quote_in_text(parent_quote, fragment):
                    raise ValueError(f"Parent statement quote is not an exact source-fragment quote: {parent_quote[:120]!r}")
                if parent_context and not exact_quote_in_text(parent_context, fragment):
                    raise ValueError(f"Parent context is not an exact source-fragment quote: {parent_context[:120]!r}")
            dependencies = item.get("dependencies") or []
            if not isinstance(dependencies, list):
                raise ValueError(f"Dependencies for extraction item {item_number} must be an array")
            # Older saved/manual extraction objects have no parent metadata. They
            # remain one atomic assertion each; newly generated LLM output is
            # required to carry the complete schema by _validate_extraction.
            topic = str(item.get("topic") or "other").strip().lower()
            if topic not in {"politics", "economy", "international_relations", "society", "technology", "environment", "other"}:
                topic = "other"
            forecast_type = str(item.get("forecast_type") or "forecast").strip().lower()
            if forecast_type not in {"forecast", "conditional_scenario", "warning", "wish", "trend", "opinion"}:
                forecast_type = "forecast"
            speech_act = _legacy_speech_act(item)
            if speech_act in EXCLUDED_SPEECH_ACTS:
                excluded_item = {
                    **item,
                    "parent_statement_id": parent_statement_id,
                    "parent_quote": parent_quote,
                    "parent_context": parent_context,
                    "quote": quote,
                    "speech_act": speech_act if speech_act in EXCLUDED_SPEECH_ACTS else ("wish" if forecast_type == "wish" else "evaluation"),
                    "exclusion_reason": item.get("exclusion_reason") or "Classified as a non-predictive speech act.",
                    "attribution": attribution,
                }
                _persist_excluded_statement(
                    connection, run, source, fragment, chunk_start, excluded_item,
                    prompt_version, chunk["model"], chunk["raw"], item_number,
                )
                continue
            if speech_act not in FORECAST_SPEECH_ACTS:
                raise ValueError(f"Forecast item has unsupported speech_act {speech_act!r}")
            geography = " ".join(str(item.get("geography") or "").split())
            quantitative = item.get("quantitative_parameters") or ""
            if isinstance(quantitative, (dict, list)):
                quantitative = json.dumps(quantitative, ensure_ascii=False, sort_keys=True)
            else:
                quantitative = " ".join(str(quantitative).split())
            person_row = connection.execute("SELECT death_date FROM people WHERE id=?", (run["person_id"],)).fetchone()
            death_date = person_row["death_date"] if person_row else None
            candidate_date, candidate_precision = parse_date(item.get("statement_date") or item.get("forecast_date"))
            date_quote = str(item.get("date_evidence") or "").strip()
            statement_date, statement_precision, date_confidence, date_evidence_value = _resolve_statement_date_candidate(
                source, candidate_date, candidate_precision, date_quote, death_date
            )
            statement_interval = date_interval(statement_date) if statement_date else None
            window_start = date.fromisoformat(run["period_start"])
            window_end = date.fromisoformat(run["period_end"])
            if statement_interval and date_confidence >= 0.8 and (
                statement_interval[1] < window_start or statement_interval[0] > window_end
            ):
                # Search stratum and publication date are not speech dates. Only
                # a verified utterance date can exclude an atom from this run.
                continue
            deadline = " ".join(str(item.get("deadline") or "").split())
            horizon = " ".join(str(item.get("horizon") or "").split())
            deadline_date = normalize_deadline_date(
                statement_date if date_confidence >= 0.8 else None,
                statement_precision if date_confidence >= 0.8 else "unknown",
                deadline,
                horizon,
            )
            source_span = find_quote_span(quote, source["text_content"], chunk_start) if quote_type == "verbatim" else None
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
            parent_span = find_quote_span(parent_quote, source["text_content"], chunk_start) if quote_type == "verbatim" else None
            if parent_span:
                parent_start, parent_end = parent_span
                group_locator = f"characters {parent_start}-{parent_end}"
            else:
                group_locator = f"fragment characters {chunk_start}-{chunk_end}"
            group_id = uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{run['id']}|{source['id']}|{chunk_start}|{parent_statement_id}",
            ).hex
            group_json = json.dumps(
                {"parent_statement_id": parent_statement_id, "parent_quote": parent_quote, "parent_context": parent_context},
                ensure_ascii=False,
            )
            connection.execute(
                """INSERT OR IGNORE INTO forecast_groups(
                   id, person_id, run_id, source_id, parent_statement_id, chunk_start, chunk_end,
                   parent_quote, parent_context, locator, raw_fragment, extraction_json,
                   extraction_raw, prompt_version, model, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (group_id, run["person_id"], run["id"], source["id"], parent_statement_id,
                 chunk_start, chunk_end, parent_quote, parent_context, group_locator, fragment,
                 group_json, chunk["raw"], prompt_version, chunk["model"], utc_now()),
            )
            stored_group = connection.execute(
                "SELECT parent_quote, parent_context FROM forecast_groups WHERE id=?", (group_id,)
            ).fetchone()
            if not stored_group or stored_group["parent_quote"] != parent_quote or stored_group["parent_context"] != parent_context:
                raise ValueError(f"Parent metadata changed for stable extraction group {parent_statement_id!r}")
            normalized_item = {
                **item,
                "summary": summary,
                "quote": quote,
                "parent_statement_id": parent_statement_id,
                "parent_quote": parent_quote,
                "parent_context": parent_context,
                "atomic_id": atomic_id,
                "component_index": atomic_index,
                "dependencies": dependencies,
                "statement_date": statement_date,
                "statement_date_precision": statement_precision,
                "forecast_date": statement_date,
                "date_precision": statement_precision,
                "date_confidence": date_confidence,
                "date_evidence": date_evidence_value,
                "deadline": deadline,
                "deadline_date": deadline_date,
                "geography": geography,
                "quantitative_parameters": quantitative,
                "attribution": attribution,
                "speech_act": speech_act,
            }
            connection.execute(
                """INSERT INTO forecast_mentions(id, person_id, run_id, source_id, raw_fragment,
                   summary, quote, locator, forecast_date, date_precision, statement_date, statement_date_precision,
                   date_confidence, date_evidence, subject, topic, expected_outcome, geography,
                   quantitative_parameters, condition, deadline, deadline_date, horizon, forecast_type, specificity, verifiability,
                   verifiability_reason, attribution, extraction_status, extraction_json,
                   extraction_raw, prompt_version, model, group_id, atomic_id, atomic_index, dependencies_json, speech_act, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'accepted', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    uuid.uuid4().hex,
                    run["person_id"],
                    run["id"],
                    source["id"],
                    fragment,
                    summary,
                    quote,
                    locator,
                    statement_date,
                    statement_precision,
                    statement_date,
                    statement_precision,
                    date_confidence,
                    json.dumps(date_evidence_value, ensure_ascii=False),
                    str(item.get("subject") or ""),
                    topic,
                    str(item.get("expected_outcome") or ""),
                    geography,
                    quantitative,
                    str(item.get("condition") or ""),
                    deadline,
                    deadline_date,
                    horizon,
                    forecast_type,
                    str(item.get("specificity") or "unknown"),
                    str(item.get("verifiability") or "unknown"),
                    str(item.get("verifiability_reason") or ""),
                    attribution,
                    json.dumps(normalized_item, ensure_ascii=False),
                    chunk["raw"],
                    prompt_version,
                    chunk["model"],
                    group_id,
                    atomic_id,
                    atomic_index,
                    json.dumps(dependencies, ensure_ascii=False),
                    speech_act,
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
        person = connection.execute(
            "SELECT full_name, death_date FROM people WHERE id=?", (run["person_id"],)
        ).fetchone()
        self.person_name = person["full_name"]
        self.death_date = person["death_date"]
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
               WHERE rs.run_id=? AND rs.status IN ('fetched','extract_failed')
               AND COALESCE(rs.discovery_purpose, 'unknown') != 'completeness_audit'"""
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
                death_date=self.death_date,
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


def redate_stage(connection: sqlite3.Connection, run: sqlite3.Row) -> tuple[int, int]:
    """Revalidate stored date candidates and explicit recording dates without an LLM."""
    rows = connection.execute(
        """SELECT m.*, s.url, s.title, s.published_at, s.published_precision, s.spoken_at,
           s.spoken_precision, s.spoken_date_confidence, s.spoken_date_evidence,
           st.text_content, p.death_date
           FROM forecast_mentions m JOIN sources s ON s.id=m.source_id
           LEFT JOIN source_texts st ON st.source_id=s.id
           JOIN people p ON p.id=m.person_id WHERE m.run_id=? ORDER BY m.created_at, m.id""",
        (run["id"],),
    ).fetchall()
    changed = 0
    verified = 0
    connection.execute("SAVEPOINT redate_run")
    try:
        for row in rows:
            stored_evidence = json_value(row["date_evidence"], {})
            if not isinstance(stored_evidence, dict):
                stored_evidence = {}
            candidate_date = None
            candidate_precision = "unknown"
            date_quote = ""
            if stored_evidence.get("candidate_date"):
                candidate_date, candidate_precision = parse_date(stored_evidence.get("candidate_date"))
                candidate_precision = str(stored_evidence.get("candidate_precision") or candidate_precision)
                date_quote = str(stored_evidence.get("candidate_evidence") or "").strip()
            elif row["statement_date"] and row["date_confidence"] >= 0.8:
                candidate_date = str(row["statement_date"])
                candidate_precision = str(row["statement_date_precision"] or "unknown")
                date_quote = str(stored_evidence.get("quote") or "").strip()
            if not candidate_date:
                candidate_date, candidate_precision, date_quote = _direct_statement_date_from_source_text(
                    str(row["text_content"] or "")
                )

            statement_date, statement_precision, date_confidence, date_evidence = _resolve_statement_date_candidate(
                row, candidate_date, candidate_precision, date_quote, row["death_date"]
            )
            deadline_date = normalize_deadline_date(
                statement_date if date_confidence >= 0.8 else None,
                statement_precision if date_confidence >= 0.8 else "unknown",
                str(row["deadline"] or ""),
                str(row["horizon"] or ""),
            )
            extraction = json_value(row["extraction_json"], {})
            if not isinstance(extraction, dict):
                extraction = {}
            extraction.update({
                "statement_date": statement_date,
                "statement_date_precision": statement_precision,
                "forecast_date": statement_date,
                "date_precision": statement_precision,
                "date_confidence": date_confidence,
                "date_evidence": date_evidence,
                "deadline_date": deadline_date,
            })
            old_values = (
                row["forecast_date"], row["date_precision"], row["statement_date"],
                row["statement_date_precision"], float(row["date_confidence"] or 0),
                row["date_evidence"], row["deadline_date"], row["extraction_json"],
            )
            new_values = (
                statement_date, statement_precision, statement_date, statement_precision,
                float(date_confidence), json.dumps(date_evidence, ensure_ascii=False),
                deadline_date, json.dumps(extraction, ensure_ascii=False),
            )
            if old_values != new_values:
                changed += 1
            if date_confidence >= 0.8 and statement_date:
                verified += 1
            connection.execute(
                """UPDATE forecast_mentions SET forecast_date=?, date_precision=?, statement_date=?,
                   statement_date_precision=?, date_confidence=?, date_evidence=?, deadline_date=?, extraction_json=?
                   WHERE id=?""",
                (*new_values, row["id"]),
            )

        from .dedup import _first_confirmed

        roots = connection.execute(
            """SELECT DISTINCT f.canonical_id FROM forecasts f
               JOIN forecast_members fm ON fm.forecast_id=f.id
               JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
            (run["id"],),
        ).fetchall()
        for item in roots:
            root_id = str(item["canonical_id"])
            first_date, precision, confidence, evidence = _first_confirmed(connection, root_id)
            connection.execute(
                """UPDATE forecast_members SET first_mention_date=?, date_precision=?,
                   earliest_verified_statement_date=?, date_confidence=?, date_evidence=? WHERE forecast_id=?""",
                (first_date, precision, first_date, confidence, evidence, root_id),
            )
            root = connection.execute("SELECT deadline FROM forecasts WHERE id=?", (root_id,)).fetchone()
            dated_deadline = connection.execute(
                """SELECT m.deadline_date FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
                   WHERE fm.forecast_id=? AND m.date_confidence>=0.8 AND m.deadline_date IS NOT NULL
                   ORDER BY m.statement_date, m.created_at LIMIT 1""",
                (root_id,),
            ).fetchone()
            normalized_deadline = (
                dated_deadline["deadline_date"] if dated_deadline
                else normalize_deadline_date(None, None, str(root["deadline"] or "")) if root else None
            )
            connection.execute("UPDATE forecasts SET deadline_date=? WHERE id=?", (normalized_deadline, root_id))
        connection.execute("RELEASE SAVEPOINT redate_run")
        connection.commit()
    except Exception:
        connection.execute("ROLLBACK TO SAVEPOINT redate_run")
        connection.execute("RELEASE SAVEPOINT redate_run")
        connection.rollback()
        raise
    return changed, verified
