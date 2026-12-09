"""Evidence collection, conservative status assignment, and metric calculations."""

from __future__ import annotations

import csv
import json
import math
import re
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
from .coverage import source_coverage_for_run
from .concurrency import HostRequestLimiter
from .db import json_value, log_search, mark_stage, save_evidence, utc_now
from .discovery import SearchAdapter, SearchResult
from .fetch import FetchError, FetchResult, fetch_url
from .llm import OpenAICompatibleClient
from .normalize import canonicalize_url, date_interval, exact_quote_in_text, is_definitely_before, is_not_after, normalize_deadline_date, parse_date, sha256_text, token_set
from .pipeline import _date_context_has_explicit_recording_marker, _date_evidence_matches, _prompt


STATUSES = {
    "fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear",
    "not_verifiable", "insufficient_evidence", "condition_not_met",
}


def wilson_score_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Return a two-sided Wilson score interval for a binomial proportion.

    A zero-sized sample has no defined interval. Invalid counts are rejected so
    report generation cannot silently emit a misleading confidence interval.
    """
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Wilson interval requires 0 <= successes <= trials")
    if trials == 0:
        return None
    p = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    center = (p + z2 / (2 * trials)) / denominator
    half_width = z * math.sqrt((p * (1 - p) + z2 / (4 * trials)) / trials) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def effective_status(connection: sqlite3.Connection, evaluation: sqlite3.Row) -> str:
    try:
        if evaluation["status_conflict"]:
            return "unclear"
    except (KeyError, IndexError):
        pass
    row = connection.execute(
        "SELECT new_status FROM override_history WHERE evaluation_id=? ORDER BY changed_at DESC, id DESC LIMIT 1",
        (evaluation["id"],),
    ).fetchone()
    return row["new_status"] if row else evaluation["status"]


def latest_evaluation_groups(connection: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    """Return one visible row per canonical forecast and surface status conflicts."""
    rows = connection.execute(
        """SELECT e.*, f.canonical_id AS canonical_forecast_id FROM evaluations e
           JOIN forecasts f ON f.id=e.forecast_id WHERE e.run_id=?
           AND e.id=(SELECT e2.id FROM evaluations e2 WHERE e2.run_id=e.run_id
             AND e2.forecast_id=e.forecast_id ORDER BY e2.created_at DESC, e2.id DESC LIMIT 1)
           AND NOT EXISTS (SELECT 1 FROM score_tasks st WHERE st.run_id=e.run_id
             AND st.forecast_id=f.canonical_id AND st.verification_status='technical_error')
           ORDER BY e.created_at DESC, e.id DESC""",
        (run_id,),
    ).fetchall()
    grouped: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault(str(row["canonical_forecast_id"]), []).append(row)
    result: list[dict[str, Any]] = []
    terminal = {"fulfilled", "partially_fulfilled", "not_fulfilled"}
    for canonical_id, group in grouped.items():
        representative = max(group, key=lambda row: (row["created_at"], row["id"]))
        statuses = {effective_status(connection, row) for row in group}
        conflicts = sorted(statuses & terminal)
        conflict = len(conflicts) > 1
        item = dict(representative)
        item["canonical_forecast_id"] = canonical_id
        item["status_conflict"] = conflict
        item["conflicting_statuses"] = conflicts if conflict else []
        item["status"] = "unclear" if conflict else effective_status(connection, representative)
        if conflict:
            item["rationale"] = (
                f"Conflicting evaluations were retained across duplicate source mentions: {', '.join(conflicts)}. "
                "The consolidated outcome is unclear pending evidence-based re-evaluation."
            )
            item["temporal_status"] = "unverified"
        result.append(item)
    return result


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
        parsed, _ = parse_date(deadline)
        interval = date_interval(parsed) if parsed else None
        return interval[1] if interval else None
    except (TypeError, ValueError):
        return None


def _deadline_status(forecast: sqlite3.Row | dict[str, Any], as_of: str) -> str:
    deadline_value = forecast["deadline_date"] or forecast["deadline"]
    normalized = normalize_deadline_date(None, None, str(deadline_value or ""))
    end = _deadline_end(normalized)
    if end is None:
        return "deadline_unknown"
    # The deadline remains open through the whole represented date/period.
    return "deadline_not_reached" if date.fromisoformat(as_of) <= end else "deadline_passed"


def _valid_early_preclusion(
    result: dict[str, Any],
    evidence_by_id: dict[str, sqlite3.Row],
    forecast: sqlite3.Row | dict[str, Any],
    as_of: str,
) -> bool:
    """Accept a pre-deadline failure only with dated, directly quoted evidence."""
    if result.get("status") != "not_fulfilled" or result.get("outcome_precluded") is not True:
        return False
    if result.get("condition_status") not in {"not_applicable", "met"}:
        return False
    evidence_id = str(result.get("outcome_date_evidence_id") or "")
    quote = str(result.get("outcome_date_evidence") or "").strip()
    outcome_date, precision = parse_date(result.get("outcome_date"))
    evidence = evidence_by_id.get(evidence_id)
    if (
        not outcome_date or not quote or not evidence
        or evidence["source_kind"] == "search_snippet"
        or not exact_quote_in_text(quote, str(evidence["quote"] or ""))
        or not _date_evidence_matches(outcome_date, precision, quote)
    ):
        return False
    evidence_uses = result.get("evidence_uses")
    if not isinstance(evidence_uses, list) or not any(
        isinstance(usage, dict)
        and str(usage.get("evidence_id") or "") == evidence_id
        and exact_quote_in_text(quote, str(usage.get("quote") or ""))
        for usage in evidence_uses
    ):
        return False

    outcome_interval = date_interval(outcome_date)
    deadline_value = forecast["deadline_date"] or forecast["deadline"]
    normalized_deadline = normalize_deadline_date(None, None, str(deadline_value or ""))
    deadline_interval = date_interval(normalized_deadline)
    if not outcome_interval or not deadline_interval:
        return False
    # Reduced-precision dates must establish that the precluding event happened
    # wholly before the forecast deadline and no later than the report cutoff.
    return outcome_interval[1] <= date.fromisoformat(as_of) and outcome_interval[1] < deadline_interval[0]


def _maturity_status(
    status: str,
    deadline_status: str,
    condition_status: str,
    intrinsically_not_verifiable: bool,
) -> str:
    if intrinsically_not_verifiable:
        return "intrinsically_not_verifiable"
    if condition_status == "not_met":
        return "condition_not_met"
    if condition_status == "unknown":
        return "condition_unknown"
    if status in {"fulfilled", "partially_fulfilled", "not_fulfilled"}:
        return "outcome_settled"
    if deadline_status == "deadline_not_reached":
        return "deadline_not_reached"
    if deadline_status == "deadline_unknown":
        return "deadline_unknown"
    return "outcome_unsettled"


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
        "search_status", "fetch_status", "llm_status", "verification_status", "selected_urls_json",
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
    if value.get("condition_status") not in {None, "not_applicable", "met", "not_met", "unknown"}:
        raise ValueError("condition_status must be not_applicable, met, not_met, or unknown")
    if value.get("condition_evidence_id") is not None and not isinstance(value.get("condition_evidence_id"), str):
        raise ValueError("condition_evidence_id must be a string")
    if value.get("condition_evidence") is not None and not isinstance(value.get("condition_evidence"), str):
        raise ValueError("condition_evidence must be an exact quote")
    if "intrinsically_not_verifiable" in value and not isinstance(value["intrinsically_not_verifiable"], bool):
        raise ValueError("intrinsically_not_verifiable must be a boolean when supplied")
    if "outcome_precluded" in value and not isinstance(value["outcome_precluded"], bool):
        raise ValueError("outcome_precluded must be a boolean when supplied")
    if value.get("outcome_date"):
        outcome_date, _ = parse_date(value["outcome_date"])
        if not outcome_date:
            raise ValueError("outcome_date must be a reduced ISO date or empty")
        if not isinstance(value.get("outcome_date_evidence_id"), str):
            raise ValueError("outcome_date_evidence_id must identify the supporting evidence")
        if not isinstance(value.get("outcome_date_evidence"), str):
            raise ValueError("outcome_date_evidence must be an exact quote")
    confidence = value.get("confidence", 0)
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")


def _evaluation_query(person_name: str, forecast: sqlite3.Row, variant: int = 0) -> str:
    subject = str(forecast["subject"] or "").strip()
    outcome = str(forecast["expected_outcome"] or forecast["canonical_summary"] or "").strip()
    deadline = str(forecast["deadline"] or "").strip()
    try:
        condition = str(forecast["condition"] or "").strip()
    except (KeyError, IndexError):
        condition = ""
    parts = [person_name, subject, outcome, condition]
    if variant == 1 and deadline:
        parts = [subject, outcome, condition, deadline]
    elif variant == 2:
        parts = [subject, outcome, condition]
    return " ".join(part for part in parts if part)[:400]


def _evaluation_queries(person_name: str, forecast: sqlite3.Row) -> list[str]:
    """Return distinct neutral, confirming, and disconfirming outcome searches."""
    queries = [_evaluation_query(person_name, forecast, variant) for variant in range(3)]
    subject = str(forecast["subject"] or "").strip()
    outcome = str(forecast["expected_outcome"] or forecast["canonical_summary"] or "").strip()
    deadline = str(forecast["deadline"] or "").strip()
    try:
        condition = str(forecast["condition"] or "").strip()
    except (KeyError, IndexError):
        condition = ""
    cyrillic = bool(re.search(r"[А-Яа-яЁё]", subject + " " + outcome))
    if cyrillic:
        confirmation_terms = "сбылось произошло подтверждено результат"
        contradiction_terms = "не сбылось не произошло опровергнуто отменено не подтвердилось"
    else:
        confirmation_terms = "happened occurred confirmed result"
        contradiction_terms = "did not happen failed disproved cancelled did not occur"
    base = " ".join(part for part in (subject, outcome, condition, deadline) if part)
    if base:
        def directed_query(terms: str) -> str:
            prefix = base[: max(1, 400 - len(terms) - 1)].rstrip()
            return f"{prefix} {terms}" if prefix else terms

        queries.extend((directed_query(confirmation_terms), directed_query(contradiction_terms)))
    return list(dict.fromkeys(query.strip()[:400] for query in queries if query.strip()))


def _temporal_precedence_verified(
    outcome_date: str | None,
    statement_date: str | None,
    statement_date_confidence: float | None,
    source_publication_dates: list[str | None],
    death_date: str | None = None,
    statement_date_evidence: str | None = None,
) -> bool:
    """Require pre-outcome publication or authenticated primary archival evidence.

    A retrospective article's claim about an earlier utterance is not enough to
    establish temporal precedence. A later publication may qualify only when
    imported provenance explicitly authenticates a primary artifact and its
    date quote matches the verified statement date.
    """
    if not outcome_date or not parse_date(outcome_date)[0]:
        return False
    if statement_date and not is_not_after(statement_date, outcome_date):
        return False
    if any(is_definitely_before(value, outcome_date) for value in source_publication_dates if value):
        return True
    if not (
        statement_date and float(statement_date_confidence or 0) >= 0.8
        and (not death_date or is_not_after(statement_date, death_date))
        and statement_date_evidence
    ):
        return False
    try:
        date_evidence = json.loads(statement_date_evidence)
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(date_evidence, dict):
        return False
    quote = str(date_evidence.get("quote") or "")
    provenance = str(date_evidence.get("provenance") or "").strip()
    statement_precision = parse_date(statement_date)[1]
    authenticated_primary = date_evidence.get("basis") == "authenticated_primary_artifact"
    explicit_dated_recording = bool(
        date_evidence.get("basis") == "explicit_dated_recording"
        and provenance and quote
        and _date_evidence_matches(statement_date, statement_precision, quote)
        and _date_context_has_explicit_recording_marker(str(date_evidence.get("context") or ""))
    )
    return bool(
        (authenticated_primary or explicit_dated_recording)
        and provenance and quote
        and _date_evidence_matches(statement_date, statement_precision, quote)
    )


def refresh_date_dependent_evaluations(connection: sqlite3.Connection, run_id: str) -> int:
    """Refresh temporal eligibility and deadline labels after statement-date correction."""
    rows = connection.execute(
        """SELECT e.*, f.deadline, f.deadline_date, f.condition, f.canonical_id,
           p.death_date FROM evaluations e JOIN forecasts f ON f.id=e.forecast_id
           JOIN people p ON p.id=e.person_id WHERE e.run_id=?
           AND e.id=(SELECT e2.id FROM evaluations e2 WHERE e2.run_id=e.run_id
             AND e2.forecast_id=e.forecast_id ORDER BY e2.created_at DESC, e2.id DESC LIMIT 1)""",
        (run_id,),
    ).fetchall()
    changed = 0
    temporal_note = (
        " Temporal eligibility is unverified: the evidence does not establish that this forecast was made or published before the outcome. "
        "The factual assessment is retained, but it is excluded from success coefficients."
    )
    for row in rows:
        root_id = str(row["canonical_id"])
        member = connection.execute(
            """SELECT earliest_verified_statement_date, date_confidence, date_evidence
               FROM forecast_members WHERE forecast_id=? ORDER BY date_confidence DESC LIMIT 1""",
            (root_id,),
        ).fetchone()
        source_publication_dates = [
            source["published_at"] for source in connection.execute(
                """SELECT DISTINCT s.published_at FROM forecast_members fm
                   JOIN forecast_mentions m ON m.id=fm.mention_id JOIN sources s ON s.id=m.source_id
                   WHERE fm.forecast_id=? AND m.run_id=? AND s.published_at IS NOT NULL""",
                (root_id, run_id),
            ).fetchall()
        ]
        statement_date = member["earliest_verified_statement_date"] if member and float(member["date_confidence"] or 0) >= 0.8 else None
        date_confidence = float(member["date_confidence"] or 0) if member else 0
        date_evidence = member["date_evidence"] if member else None
        result_json = json_value(row["model_result_json"], {})
        if not isinstance(result_json, dict):
            result_json = {}
        temporal_verified = str(row["status"]) in {"fulfilled", "partially_fulfilled", "not_fulfilled"} and _temporal_precedence_verified(
            row["outcome_date"], statement_date, date_confidence,
            source_publication_dates, row["death_date"], date_evidence,
        )
        temporal_status = "verified" if temporal_verified else "unverified"
        forecast = {"deadline": row["deadline"], "deadline_date": row["deadline_date"]}
        deadline_status = _deadline_status(forecast, row["as_of"])
        status = str(row["status"])
        evidence_rows = connection.execute(
            """SELECT ev.* FROM evaluation_evidence ee JOIN evidence ev ON ev.id=ee.evidence_id
               WHERE ee.evaluation_id=?""",
            (row["id"],),
        ).fetchall()
        preclusion_verified = _valid_early_preclusion(
            result_json,
            {str(evidence["id"]): evidence for evidence in evidence_rows},
            forecast,
            row["as_of"],
        )
        result_json["outcome_precluded"] = preclusion_verified
        preclusion_allowed = status == "not_fulfilled" and preclusion_verified
        if (
            deadline_status == "deadline_not_reached"
            and status not in {"fulfilled", "condition_not_met", "not_verifiable"}
            and not preclusion_allowed
        ):
            status = "pending"
        elif deadline_status != "deadline_not_reached" and status == "pending":
            evidence_count = connection.execute(
                "SELECT COUNT(*) FROM evaluation_evidence WHERE evaluation_id=?", (row["id"],)
            ).fetchone()[0]
            status = "insufficient_evidence" if evidence_count else "unclear"
        condition_status = str(row["condition_status"] or ("unknown" if row["condition"] else "not_applicable"))
        intrinsically_not_verifiable = bool(result_json.get("intrinsically_not_verifiable", False))
        maturity_status = _maturity_status(status, deadline_status, condition_status, intrinsically_not_verifiable)
        rationale = str(row["rationale"] or "")
        if temporal_verified:
            rationale = rationale.replace(temporal_note, "")
        elif status in {"fulfilled", "partially_fulfilled", "not_fulfilled"} and temporal_note not in rationale:
            rationale += temporal_note
        result_json.update({
            "status": status,
            "rationale": rationale,
            "temporal_status": temporal_status,
            "deadline_status": deadline_status,
            "condition_status": condition_status,
            "maturity_status": maturity_status,
        })
        new_values = (status, rationale, temporal_status, deadline_status, condition_status, maturity_status,
                      json.dumps(result_json, ensure_ascii=False), row["id"])
        old_values = (row["status"], row["rationale"], row["temporal_status"], row["deadline_status"],
                      row["condition_status"], row["maturity_status"], row["model_result_json"])
        if old_values != new_values[:-1]:
            changed += 1
        connection.execute(
            """UPDATE evaluations SET status=?, rationale=?, temporal_status=?, deadline_status=?,
               condition_status=?, maturity_status=?, model_result_json=? WHERE id=?""",
            new_values,
        )
    connection.commit()
    return changed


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
        """SELECT f.*,
           (SELECT fm.earliest_verified_statement_date FROM forecast_members fm
            WHERE fm.forecast_id=f.id AND fm.date_confidence>=0.8
            ORDER BY fm.earliest_verified_statement_date LIMIT 1) AS earliest_verified_statement_date,
           (SELECT fm.date_confidence FROM forecast_members fm
            WHERE fm.forecast_id=f.id AND fm.date_confidence>=0.8
            ORDER BY fm.earliest_verified_statement_date LIMIT 1) AS verified_date_confidence,
           (SELECT fm.date_evidence FROM forecast_members fm
            WHERE fm.forecast_id=f.id AND fm.date_confidence>=0.8
            ORDER BY fm.earliest_verified_statement_date LIMIT 1) AS verified_date_evidence,
           p.death_date
           FROM forecasts f JOIN people p ON p.id=f.person_id WHERE f.id=f.canonical_id AND EXISTS (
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
        unsupported_prior_status = bool(
            existing
            and existing["status"] == "not_verifiable"
            and not connection.execute(
                """SELECT 1 FROM evaluation_evidence ee JOIN evidence ev ON ev.id=ee.evidence_id
                   WHERE ee.evaluation_id=? AND ev.source_kind != 'search_snippet' LIMIT 1""",
                (existing["id"],),
            ).fetchone()
        )
        retry_search = bool(adapter and (failed_searches or unsupported_prior_status))
        if existing and not evidence_file and not pending_evidence and not retry_search:
            _update_score_task(
                connection, run["id"], forecast["id"], llm_status="complete",
                verification_status="complete", error=None,
            )
            completed += 1
            continue
        all_evidence = connection.execute(
            """SELECT * FROM evidence WHERE run_id=? AND forecast_id=?
               ORDER BY published_at DESC, retrieved_at DESC""",
            (run["id"], forecast["id"]),
        ).fetchall()
        evidence_rows = [
            row for row in all_evidence
            if row["source_kind"] != "search_snippet" and _evidence_available_by(row["published_at"], run["as_of"])
        ]
        atomic_context_rows = connection.execute(
            """SELECT m.atomic_id, m.atomic_index, m.dependencies_json, m.quote AS atomic_quote,
               m.condition AS mention_condition, m.statement_date, m.date_confidence,
               g.parent_quote, g.parent_context, s.url AS source_url
               FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
               LEFT JOIN forecast_groups g ON g.id=m.group_id
               JOIN sources s ON s.id=m.source_id
               WHERE fm.forecast_id=? AND m.run_id=? ORDER BY m.created_at, m.id LIMIT 50""",
            (forecast["id"], run["id"]),
        ).fetchall()
        atomic_contexts: list[dict[str, Any]] = []
        for row in atomic_context_rows:
            try:
                dependencies = json.loads(row["dependencies_json"] or "[]")
            except (TypeError, json.JSONDecodeError):
                dependencies = []
            atomic_contexts.append({
                "atomic_id": row["atomic_id"],
                "component_index": row["atomic_index"],
                "atomic_quote": row["atomic_quote"],
                "parent_quote": row["parent_quote"],
                "parent_context": row["parent_context"],
                "condition": row["mention_condition"],
                "dependencies": dependencies,
                "statement_date": row["statement_date"] if float(row["date_confidence"] or 0) >= 0.8 else None,
                "source_url": row["source_url"],
            })
        context: dict[str, Any] = {
            "forecast": forecast,
            "source_publication_dates": [
                row["published_at"] for row in connection.execute(
                    """SELECT DISTINCT s.published_at FROM forecast_members fm
                       JOIN forecast_mentions m ON m.id=fm.mention_id JOIN sources s ON s.id=m.source_id
                       WHERE fm.forecast_id=? AND m.run_id=? AND s.published_at IS NOT NULL""",
                    (forecast["id"], run["id"]),
                ).fetchall()
            ],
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
            "atomic_contexts": atomic_contexts,
            "fetch_pending": set(),
            "selected": {},
            "fetch_prepared": False,
            "ready": False,
            "ready_monotonic": None,
            "terminal": False,
            "error_parts": [],
            "verification_status": "pending",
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
            queries = _evaluation_queries(person_name, forecast)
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
    failed_fetches_this_run: set[str] = set()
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
        return [
            row for row in rows
            if row["source_kind"] != "search_snippet" and _evidence_available_by(row["published_at"], run["as_of"])
        ][:page_limit]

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
        nonlocal fetch_errors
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
            except ValueError as exc:
                error = f"Could not store outcome evidence: {exc}"
                context["fetch_errors"].append(error)
                context["error_parts"].append(f"{result.url}: {error}")
                fetch_errors += 1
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
            if cached and cached["status"] == "failed" and key in failed_fetches_this_run:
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
        forecast = context["forecast"]
        deadline_status = _deadline_status(forecast, run["as_of"])
        condition_status = str(result_json.get("condition_status") or ("unknown" if forecast["condition"] else "not_applicable"))
        if not forecast["condition"]:
            condition_status = "not_applicable"
        if condition_status not in {"not_applicable", "met", "not_met", "unknown"}:
            condition_status = "unknown"
        result_json["deadline_status"] = deadline_status
        result_json["condition_status"] = condition_status
        result_json["maturity_status"] = _maturity_status(
            str(result_json.get("status") or "unclear"), deadline_status, condition_status,
            bool(result_json.get("intrinsically_not_verifiable", False)),
        )
        evaluation_id = uuid.uuid4().hex
        connection.execute(
            """INSERT INTO evaluations(id, person_id, run_id, forecast_id, as_of, status, rationale,
               verification_date, outcome_date, temporal_status, deadline_status, condition_status,
               maturity_status, confidence, model_result_json, model_result_raw, model, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                evaluation_id,
                run["person_id"],
                run["id"],
                forecast_id,
                run["as_of"],
                result_json["status"],
                str(result_json["rationale"]),
                run["as_of"],
                result_json.get("outcome_date"),
                result_json.get("temporal_status", "unverified"),
                deadline_status,
                condition_status,
                result_json["maturity_status"],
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
        verification_status = context.get("verification_status") or "complete"
        if verification_status == "pending":
            verification_status = "complete"
        if context["search_errors"] or context["fetch_errors"]:
            verification_status = "partial"
        _update_score_task(
            connection, run["id"], forecast_id,
            verification_status=verification_status,
        )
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
        outcome_date, outcome_precision = parse_date(result_json.get("outcome_date"))
        outcome_evidence_id = str(result_json.get("outcome_date_evidence_id") or "")
        outcome_evidence_quote = str(result_json.get("outcome_date_evidence") or "")
        outcome_evidence_row = evidence_map.get(outcome_evidence_id)
        if not (
            outcome_date and outcome_evidence_row and outcome_evidence_quote
            and exact_quote_in_text(outcome_evidence_quote, outcome_evidence_row["quote"])
            and _date_evidence_matches(outcome_date, outcome_precision, outcome_evidence_quote)
        ):
            outcome_date = None
        result_json["outcome_date"] = outcome_date
        forecast = context["forecast"]
        if forecast["condition"]:
            requested_condition_status = str(result_json.get("condition_status") or "unknown")
            condition_evidence_id = str(result_json.get("condition_evidence_id") or "")
            condition_quote = str(result_json.get("condition_evidence") or "")
            condition_row = evidence_map.get(condition_evidence_id)
            if (
                requested_condition_status in {"met", "not_met"}
                and condition_row
                and condition_row["source_kind"] != "search_snippet"
                and condition_quote
                and exact_quote_in_text(condition_quote, condition_row["quote"])
            ):
                condition_status = requested_condition_status
            else:
                condition_status = "unknown"
        else:
            condition_status = "not_applicable"
        result_json["condition_status"] = condition_status
        preclusion_verified = _valid_early_preclusion(
            result_json, evidence_map, forecast, run["as_of"],
        )
        result_json["outcome_precluded"] = preclusion_verified
        outcome_status = result_json["status"] in {"fulfilled", "partially_fulfilled", "not_fulfilled"}
        temporal_verified = outcome_status and _temporal_precedence_verified(
            outcome_date,
            forecast["earliest_verified_statement_date"],
            forecast["verified_date_confidence"],
            context["source_publication_dates"],
            forecast["death_date"],
            forecast["verified_date_evidence"],
        )
        result_json["temporal_status"] = "verified" if temporal_verified else "unverified"
        if outcome_status and not temporal_verified:
            result_json["rationale"] = str(result_json["rationale"]) + (
                " Temporal eligibility is unverified: the evidence does not establish that this forecast was made or published before the outcome. "
                "The factual assessment is retained, but it is excluded from success coefficients."
            )
        if result_json["status"] == "not_fulfilled" and not valid_uses:
            result_json["status"] = "unclear"
            result_json["rationale"] = str(result_json["rationale"]) + " No exact supporting evidence quote passed local validation. Status reduced to unclear."
        if result_json["status"] == "not_verifiable" and not result_json.get("intrinsically_not_verifiable", False):
            result_json["status"] = "insufficient_evidence" if evidence_rows else "unclear"
            result_json["rationale"] = (
                str(result_json["rationale"])
                + " Lack of retrieved evidence does not establish that the claim is intrinsically unverifiable; status reduced to insufficient_evidence."
            )
        if condition_status == "not_met":
            result_json["status"] = "condition_not_met"
            result_json["rationale"] = str(result_json["rationale"]) + " The required condition is explicitly shown as not having occurred; this forecast is not scored as an unconditional outcome."
        elif condition_status == "unknown" and forecast["condition"] and result_json["status"] in {
            "fulfilled", "partially_fulfilled", "not_fulfilled", "pending"
        }:
            result_json["status"] = "insufficient_evidence"
            result_json["rationale"] = str(result_json["rationale"]) + " Evidence did not establish whether the required condition occurred, so the conditional forecast cannot be scored."
        deadline_status = _deadline_status(forecast, run["as_of"])
        preclusion_allowed = result_json["status"] == "not_fulfilled" and preclusion_verified
        if (
            deadline_status == "deadline_not_reached"
            and result_json["status"] not in {"fulfilled", "condition_not_met", "not_verifiable"}
            and not preclusion_allowed
        ):
            result_json["status"] = "pending"
            result_json["rationale"] = str(result_json["rationale"]) + f" The normalized deadline ({forecast['deadline_date'] or 'unknown'}) has not passed as of {run['as_of']}; maturity is assigned by the deterministic date rule."
        elif deadline_status != "deadline_not_reached" and result_json["status"] == "pending":
            result_json["status"] = "insufficient_evidence" if evidence_rows else "unclear"
            result_json["rationale"] = str(result_json["rationale"]) + " The stored evidence does not support a pending status because the deadline passed or is unknown."
        elif result_json["status"] in {"fulfilled", "partially_fulfilled", "not_fulfilled"} and not valid_uses:
            result_json["status"] = "unclear"
            result_json["rationale"] = str(result_json["rationale"]) + " No exact supporting evidence quote passed local validation. Status reduced to unclear."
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
                    failed_fetches_this_run.add(key)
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
                        verification_status="technical_error",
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
                deadline_status = _deadline_status(forecast, run["as_of"])
                if not evidence_rows and (context["search_errors"] or context["fetch_errors"]):
                    context["terminal"] = True
                    context["verification_status"] = "technical_error"
                    _update_score_task(
                        connection, run["id"], forecast_id,
                        llm_status="skipped", verification_status="technical_error",
                        error="; ".join(context["error_parts"]) or "Outcome evidence could not be retrieved because a technical error occurred.",
                    )
                    connection.commit()
                    continue
                if not evidence_rows:
                    if deadline_status == "deadline_not_reached":
                        status = "pending"
                        rationale = f"Search completed but retrieved no usable outcome evidence. The normalized deadline ({forecast['deadline_date'] or 'unknown'}) has not passed as of {run['as_of']}."
                        context["verification_status"] = "complete"
                    else:
                        status = "insufficient_evidence"
                        rationale = (
                            "The outcome searches completed without retrieving usable source evidence. "
                            "This is an evidence gap, not a finding that the forecast is intrinsically unverifiable."
                        )
                        context["verification_status"] = "insufficient_evidence"
                    result_json = {
                        "status": status,
                        "rationale": rationale,
                        "confidence": 1.0,
                        "intrinsically_not_verifiable": False,
                        "condition_status": "unknown" if forecast["condition"] else "not_applicable",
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
                        "deadline_date": forecast["deadline_date"],
                        "horizon": forecast["horizon"],
                        "deadline_status": _deadline_status(forecast, run["as_of"]),
                        "statement_date": forecast["earliest_verified_statement_date"],
                        "statement_date_confidence": forecast["verified_date_confidence"] or 0,
                        "statement_date_evidence": forecast["verified_date_evidence"],
                        "author_death_date": forecast["death_date"],
                        "source_publication_dates": context["source_publication_dates"],
                        "source_contexts": context["atomic_contexts"],
                    },
                    "research_status": {
                        "search_complete": not bool(context["search_errors"]),
                        "search_errors": context["search_errors"],
                        "retrieval_complete": not bool(context["fetch_errors"]),
                        "retrieval_errors": context["fetch_errors"],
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
    atomic_forecasts = connection.execute(
        "SELECT COUNT(*) FROM forecast_mentions WHERE run_id=? AND extraction_status='accepted'",
        (run_id,),
    ).fetchone()[0]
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
        """SELECT f.canonical_id, fm.earliest_verified_statement_date, fm.date_precision, fm.date_confidence FROM forecast_members fm
           JOIN forecast_mentions m ON m.id=fm.mention_id JOIN forecasts f ON f.id=fm.forecast_id
           WHERE m.run_id=? ORDER BY CASE WHEN fm.earliest_verified_statement_date IS NULL THEN 1 ELSE 0 END,
           fm.earliest_verified_statement_date, fm.added_at""",
        (run_id,),
    ).fetchall()
    for row in first_dates:
        confidence = float(row["date_confidence"] or 0)
        if confidence >= 0.8:
            dated_roots.setdefault(row["canonical_id"], (row["earliest_verified_statement_date"], row["date_precision"] or "unknown"))
        else:
            dated_roots.setdefault(row["canonical_id"], (None, "unknown"))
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
    eval_rows = latest_evaluation_groups(connection, run_id)
    counts = {status: 0 for status in STATUSES}
    status_by_forecast: dict[str, str] = {}
    for evaluation in eval_rows:
        status = effective_status(connection, evaluation)
        counts[status] += 1
        status_by_forecast[evaluation["canonical_forecast_id"]] = status
    qualified_counts = {status: 0 for status in STATUSES}
    temporal_unverified = 0
    for evaluation in eval_rows:
        status = effective_status(connection, evaluation)
        if evaluation["temporal_status"] == "verified":
            qualified_counts[status] += 1
        elif status in {"fulfilled", "partially_fulfilled", "not_fulfilled"}:
            temporal_unverified += 1
    coefficient_mature = qualified_counts["fulfilled"] + qualified_counts["partially_fulfilled"] + qualified_counts["not_fulfilled"]
    # Keep the existing public metric name for the coefficient denominator.
    mature = coefficient_mature
    strict_denominator = qualified_counts["fulfilled"] + qualified_counts["not_fulfilled"]
    weighted_numerator = qualified_counts["fulfilled"] + 0.5 * qualified_counts["partially_fulfilled"]
    weighted_score = weighted_numerator / coefficient_mature if coefficient_mature else None
    strict = qualified_counts["fulfilled"] / strict_denominator if strict_denominator else None
    partial_rate = qualified_counts["partially_fulfilled"] / coefficient_mature if coefficient_mature else None

    # Maturity and coefficient eligibility are different cohorts. A passed
    # deadline makes a forecast due for evaluation, even when evidence or a
    # technical failure prevented an outcome. Conditional claims remain outside
    # this cohort until the condition is known to hold.
    roots = connection.execute(
        """SELECT DISTINCT root.* FROM forecasts member
           JOIN forecasts root ON root.id=member.canonical_id
           JOIN forecast_members fm ON fm.forecast_id=member.id
           JOIN forecast_mentions m ON m.id=fm.mention_id
           WHERE m.run_id=? AND root.id=root.canonical_id""",
        (run_id,),
    ).fetchall()
    evaluations_by_root = {str(item["canonical_forecast_id"]): item for item in eval_rows}
    task_rows = connection.execute(
        """SELECT DISTINCT f.canonical_id FROM score_tasks st JOIN forecasts f ON f.id=st.forecast_id
           WHERE st.run_id=? AND st.forecast_id=f.canonical_id
             AND st.verification_status='technical_error'""",
        (run_id,),
    ).fetchall()
    # This is the current task state, not the count of every historical error
    # ever recorded before a later successful retry.
    technical_roots = {str(row["canonical_id"]) for row in task_rows}
    mature_forecast_ids: set[str] = set()
    expired_unresolved_ids: set[str] = set()
    verified_outcome_ids = {
        str(item["canonical_forecast_id"])
        for item in eval_rows
        if item["temporal_status"] == "verified"
        and effective_status(connection, item) in {"fulfilled", "partially_fulfilled", "not_fulfilled"}
    }
    for root in roots:
        root_id = str(root["id"])
        evaluation = evaluations_by_root.get(root_id)
        deadline_status = str(evaluation["deadline_status"] if evaluation else _deadline_status(root, run["as_of"]))
        condition = str(root["condition"] or "").strip()
        condition_status = str(evaluation["condition_status"] if evaluation else ("unknown" if condition else "not_applicable"))
        has_unresolved_condition = bool(condition) and condition_status in {"unknown", "condition_unknown", "not_met"}
        if not has_unresolved_condition and (
            deadline_status == "deadline_passed"
            or (evaluation and str(evaluation["maturity_status"]) == "outcome_settled")
        ):
            mature_forecast_ids.add(root_id)
        # A condition explicitly shown not to have occurred is a separate
        # outcome category; an unknown condition is still unresolved evidence.
        if (
            deadline_status == "deadline_passed"
            and root_id not in verified_outcome_ids
            and condition_status != "not_met"
            and not (
                evaluation
                and effective_status(connection, evaluation) in {"fulfilled", "partially_fulfilled", "not_fulfilled"}
            )
        ):
            expired_unresolved_ids.add(root_id)
    strict_coverage_numerator = strict_denominator
    strict_coverage_denominator = int(unique_forecasts)
    weighted_coverage_numerator = coefficient_mature
    weighted_coverage_denominator = int(unique_forecasts)
    strict_coverage = strict_coverage_numerator / strict_coverage_denominator if strict_coverage_denominator else None
    weighted_coverage = weighted_coverage_numerator / weighted_coverage_denominator if weighted_coverage_denominator else None
    mature_coverage_numerator = len(verified_outcome_ids & mature_forecast_ids)
    mature_coverage_denominator = len(mature_forecast_ids)
    mature_coverage = mature_coverage_numerator / mature_coverage_denominator if mature_coverage_denominator else None
    strict_wilson_95ci = wilson_score_interval(qualified_counts["fulfilled"], strict_denominator)
    source_coverage = source_coverage_for_run(connection, run_id)
    metric_warnings: list[dict[str, str]] = []
    if strict_denominator < 30:
        metric_warnings.append({
            "code": "insufficient_strict_sample",
            "message": f"\u0421\u0442\u0440\u043e\u0433\u0430\u044f \u043e\u0446\u0435\u043d\u043a\u0430 \u043e\u0441\u043d\u043e\u0432\u0430\u043d\u0430 \u0432\u0441\u0435\u0433\u043e \u043d\u0430 {strict_denominator} \u0431\u0438\u043d\u0430\u0440\u043d\u044b\u0445 \u0438\u0441\u0445\u043e\u0434\u0430\u0445; n<30 \u0441\u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044f \u043c\u0430\u043b\u043e\u0439 \u0432\u044b\u0431\u043e\u0440\u043a\u043e\u0439 \u0434\u043b\u044f \u0441\u0442\u0430\u0442\u0438\u0441\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u0432\u044b\u0432\u043e\u0434\u043e\u0432.",
        })
    if coefficient_mature < 30:
        metric_warnings.append({
            "code": "insufficient_weighted_sample",
            "message": f"\u0412\u0437\u0432\u0435\u0448\u0435\u043d\u043d\u0430\u044f \u043e\u0446\u0435\u043d\u043a\u0430 \u043e\u0441\u043d\u043e\u0432\u0430\u043d\u0430 \u043d\u0430 {coefficient_mature} \u043f\u0440\u043e\u0432\u0435\u0440\u0435\u043d\u043d\u044b\u0445 \u0438\u0441\u0445\u043e\u0434\u0430\u0445; n<30 \u0441\u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044f \u043c\u0430\u043b\u043e\u0439 \u0432\u044b\u0431\u043e\u0440\u043a\u043e\u0439 \u0434\u043b\u044f \u0441\u0442\u0430\u0442\u0438\u0441\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u0432\u044b\u0432\u043e\u0434\u043e\u0432.",
        })
    if source_coverage["warnings"]:
        metric_warnings.append({
            "code": "selection_bias_risk",
            "message": "\u0414\u0438\u0430\u0433\u043d\u043e\u0441\u0442\u0438\u043a\u0430 \u043f\u043e\u043a\u0440\u044b\u0442\u0438\u044f \u0432\u044b\u044f\u0432\u0438\u043b\u0430 \u043f\u0440\u043e\u0431\u0435\u043b\u044b \u0438\u043b\u0438 \u043d\u0435\u043e\u043f\u0440\u0435\u0434\u0435\u043b\u0451\u043d\u043d\u043e\u0441\u0442\u044c \u043f\u0440\u043e\u0438\u0441\u0445\u043e\u0436\u0434\u0435\u043d\u0438\u044f \u0438\u0441\u0442\u043e\u0447\u043d\u0438\u043a\u043e\u0432; \u0432\u043e\u0437\u043c\u043e\u0436\u0435\u043d \u044d\u0444\u0444\u0435\u043a\u0442 \u043e\u0442\u0431\u043e\u0440\u0430.",
        })
    if temporal_unverified:
        metric_warnings.append({
            "code": "temporal_precedence_gaps",
            "message": f"{temporal_unverified} \u0438\u0441\u0445\u043e\u0434\u043e\u0432 \u0441 \u0442\u0430\u0442\u0443\u0441\u043e\u043c fulfilled/partially_fulfilled/not_fulfilled \u043d\u0435 \u0438\u043c\u0435\u044e\u0442 \u043f\u043e\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0435\u043d\u0438\u044f, \u0447\u0442\u043e \u0432\u044b\u0441\u043a\u0430\u0437\u044b\u0432\u0430\u043d\u0438\u0435 \u043f\u0440\u0435\u0434\u0448\u0435\u0441\u0442\u0432\u043e\u0432\u0430\u043b\u043e \u0441\u043e\u0431\u044b\u0442\u0438\u044e; \u043e\u043d\u0438 \u0438\u0441\u043a\u043b\u044e\u0447\u0435\u043d\u044b \u0438\u0437 \u043a\u043e\u044d\u0444\u0444\u0438\u0446\u0438\u0435\u043d\u0442\u043e\u0432.",
        })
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
        """SELECT DISTINCT f.canonical_id, f.deadline_date AS deadline, m.statement_date, m.statement_date_precision,
           m.date_confidence
           FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
           JOIN forecasts f ON f.id=fm.forecast_id WHERE m.run_id=?
           AND m.statement_date IS NOT NULL AND m.statement_date_precision='day'
           AND m.date_confidence>=0.8 AND length(f.deadline_date)=10
           ORDER BY m.statement_date""",
        (run_id,),
    ).fetchall()
    horizon_roots: set[str] = set()
    for row in horizon_rows:
        if row["canonical_id"] in horizon_roots:
            continue
        horizon_roots.add(row["canonical_id"])
        try:
            days = (date.fromisoformat(row["deadline"]) - date.fromisoformat(row["statement_date"])).days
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
        "total_extracted_forecast_mentions": int(mentions),
        "atomic_forecasts": int(atomic_forecasts),
        "unique_forecasts": int(unique_forecasts),
        "date_exact": int(date_counts["exact"] or 0),
        "date_approximate": int(date_counts["approximate"] or 0),
        "date_unknown": int(date_counts["unknown"] or 0),
        "evaluated": len(eval_rows),
        "status_counts": counts,
        "mature_n": mature,
        "verified_outcome_count": int(len(verified_outcome_ids)),
        "mature_forecast_count": int(len(mature_forecast_ids)),
        "expired_unresolved_outcome_count": int(len(expired_unresolved_ids)),
        "technical_verification_error_count": int(len(technical_roots)),
        "statement_date_unverified_count": int(date_counts["unknown"]),
        "temporal_unverified": temporal_unverified,
        "qualified_status_counts": qualified_counts,
        "strict_success_numerator": qualified_counts["fulfilled"],
        "strict_success_denominator": strict_denominator,
        "strict_sample_size": strict_denominator,
        "strict_success_rate": strict,
        "strict_wilson_95ci": strict_wilson_95ci,
        "strict_coverage_numerator": strict_coverage_numerator,
        "strict_coverage_denominator": strict_coverage_denominator,
        "strict_coverage": strict_coverage,
        "partial_success_rate": partial_rate,
        "weighted_score": weighted_score,
        "weighted_numerator": weighted_numerator,
        "weighted_denominator": coefficient_mature,
        "weighted_sample_size": coefficient_mature,
        "weighted_coverage_numerator": weighted_coverage_numerator,
        "weighted_coverage_denominator": weighted_coverage_denominator,
        "weighted_coverage": weighted_coverage,
        "mature_coverage_numerator": mature_coverage_numerator,
        "mature_coverage_denominator": mature_coverage_denominator,
        "mature_coverage": mature_coverage,
        "metric_warnings": metric_warnings,
        "weighted_rule": "(fulfilled + 0.5 × partially_fulfilled) / (fulfilled + partially_fulfilled + not_fulfilled), only temporally verified outcomes; 0.5 is a chosen convention",
        "by_year": by_year,
        "by_type": by_type,
        "by_topic": by_topic,
        "by_horizon": by_horizon,
        "median_horizon_days": statistics.median(horizon_days) if horizon_days else None,
        "horizon_n": len(horizon_days),
        "source_types": source_types,
        "source_coverage": source_coverage,
        "run_status": run["status"],
    }
