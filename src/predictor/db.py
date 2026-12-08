"""SQLite schema and persistence helpers."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from .normalize import calendar_years_before, canonicalize_url, is_not_after, parse_date, utc_now


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS people (
    id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    identifiers_json TEXT NOT NULL DEFAULT '[]',
    death_date TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    years INTEGER NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    as_of TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    stage TEXT NOT NULL DEFAULT 'created',
    discover_status TEXT NOT NULL DEFAULT 'not_started',
    ingest_status TEXT NOT NULL DEFAULT 'not_started',
    extract_status TEXT NOT NULL DEFAULT 'not_started',
    deduplicate_status TEXT NOT NULL DEFAULT 'not_started',
    score_status TEXT NOT NULL DEFAULT 'not_started',
    report_status TEXT NOT NULL DEFAULT 'not_started',
    options_json TEXT NOT NULL DEFAULT '{}',
    counters_json TEXT NOT NULL DEFAULT '{}',
    stage_errors_json TEXT NOT NULL DEFAULT '{}',
    code_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_person_date ON runs(person_id, as_of);
CREATE TABLE IF NOT EXISTS search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id),
    query TEXT NOT NULL,
    provider TEXT NOT NULL,
    purpose TEXT NOT NULL DEFAULT 'discovery',
    searched_at TEXT NOT NULL,
    result_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT,
    period_stratum TEXT,
    query_genre TEXT
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    canonical_url TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT,
    author TEXT,
    source_type TEXT NOT NULL DEFAULT 'web',
    published_at TEXT,
    published_precision TEXT NOT NULL DEFAULT 'unknown',
    spoken_at TEXT,
    spoken_precision TEXT NOT NULL DEFAULT 'unknown',
    spoken_date_confidence REAL,
    spoken_date_evidence TEXT,
    source_genre TEXT NOT NULL DEFAULT 'unknown',
    source_role TEXT NOT NULL DEFAULT 'unknown',
    authorship_status TEXT NOT NULL DEFAULT 'unknown',
    fetched_at TEXT,
    language TEXT,
    text_hash TEXT,
    text_path TEXT,
    transcript_source TEXT,
    attribution TEXT NOT NULL DEFAULT 'unclear',
    attribution_confidence REAL,
    fetch_status TEXT NOT NULL DEFAULT 'pending',
    extraction_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(person_id, canonical_url)
);
CREATE INDEX IF NOT EXISTS idx_sources_person_date ON sources(person_id, published_at);
CREATE TABLE IF NOT EXISTS run_sources (
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    discovery_query TEXT,
    snippet TEXT,
    discovery_purpose TEXT NOT NULL DEFAULT 'unknown',
    discovery_stratum TEXT,
    discovery_genre TEXT,
    status TEXT NOT NULL DEFAULT 'discovered',
    error TEXT,
    PRIMARY KEY(run_id, source_id)
);
CREATE TABLE IF NOT EXISTS source_discovery_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    query TEXT NOT NULL,
    purpose TEXT NOT NULL DEFAULT 'discovery',
    period_stratum TEXT,
    genre TEXT,
    provider TEXT,
    snippet TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, source_id, query, purpose)
);
CREATE INDEX IF NOT EXISTS idx_source_discovery_matches_run ON source_discovery_matches(run_id, purpose, period_stratum, genre);
CREATE TABLE IF NOT EXISTS source_texts (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    text_content TEXT NOT NULL,
    extracted_at TEXT NOT NULL,
    extractor TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecast_mentions (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    raw_fragment TEXT NOT NULL,
    summary TEXT NOT NULL,
    quote TEXT NOT NULL,
    locator TEXT,
    forecast_date TEXT,
    date_precision TEXT NOT NULL DEFAULT 'unknown',
    statement_date TEXT,
    statement_date_precision TEXT NOT NULL DEFAULT 'unknown',
    date_confidence REAL NOT NULL DEFAULT 0,
    date_evidence TEXT,
    subject TEXT,
    expected_outcome TEXT,
    condition TEXT,
    geography TEXT,
    quantitative_parameters TEXT,
    topic TEXT,
    deadline TEXT,
    deadline_date TEXT,
    horizon TEXT,
    forecast_type TEXT NOT NULL DEFAULT 'forecast',
    speech_act TEXT NOT NULL DEFAULT 'legacy_unclassified',
    specificity TEXT,
    verifiability TEXT,
    verifiability_reason TEXT,
    attribution TEXT NOT NULL DEFAULT 'unclear',
    extraction_status TEXT NOT NULL DEFAULT 'accepted',
    extraction_json TEXT,
    extraction_raw TEXT,
    prompt_version TEXT,
    model TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mentions_run ON forecast_mentions(run_id, source_id);
CREATE TABLE IF NOT EXISTS forecast_groups (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    parent_statement_id TEXT NOT NULL,
    chunk_start INTEGER NOT NULL DEFAULT 0,
    chunk_end INTEGER NOT NULL DEFAULT 0,
    parent_quote TEXT NOT NULL,
    parent_context TEXT NOT NULL DEFAULT '',
    locator TEXT,
    raw_fragment TEXT NOT NULL,
    extraction_json TEXT,
    extraction_raw TEXT,
    prompt_version TEXT,
    model TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, source_id, chunk_start, parent_statement_id)
);
CREATE INDEX IF NOT EXISTS idx_forecast_groups_run ON forecast_groups(run_id, source_id);
CREATE TABLE IF NOT EXISTS excluded_statements (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    parent_statement_id TEXT,
    parent_quote TEXT NOT NULL,
    parent_context TEXT NOT NULL DEFAULT '',
    quote TEXT NOT NULL,
    summary TEXT,
    locator TEXT NOT NULL DEFAULT 'unknown',
    speech_act TEXT NOT NULL,
    exclusion_reason TEXT NOT NULL,
    attribution TEXT NOT NULL DEFAULT 'unclear',
    extraction_json TEXT,
    extraction_raw TEXT,
    prompt_version TEXT,
    model TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, source_id, quote, speech_act, locator)
);
CREATE INDEX IF NOT EXISTS idx_excluded_statements_run ON excluded_statements(run_id, source_id);
CREATE TABLE IF NOT EXISTS forecasts (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    dedup_key TEXT NOT NULL,
    canonical_id TEXT NOT NULL REFERENCES forecasts(id),
    canonical_summary TEXT NOT NULL,
    subject TEXT,
    topic TEXT,
    expected_outcome TEXT,
    condition TEXT,
    geography TEXT,
    quantitative_parameters TEXT,
    horizon TEXT,
    deadline TEXT,
    deadline_date TEXT,
    speech_act TEXT NOT NULL DEFAULT 'legacy_unclassified',
    created_at TEXT NOT NULL,
    UNIQUE(person_id, dedup_key)
);
CREATE INDEX IF NOT EXISTS idx_forecasts_canonical ON forecasts(person_id, canonical_id);
CREATE TABLE IF NOT EXISTS forecast_relations (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    related_forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    relation_type TEXT NOT NULL CHECK(relation_type IN ('variant')),
    rationale TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    CHECK(forecast_id != related_forecast_id),
    UNIQUE(run_id, forecast_id, related_forecast_id, relation_type)
);
CREATE INDEX IF NOT EXISTS idx_forecast_relations_pair ON forecast_relations(forecast_id, related_forecast_id);
CREATE TABLE IF NOT EXISTS forecast_members (
    forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    mention_id TEXT NOT NULL UNIQUE REFERENCES forecast_mentions(id),
    dedup_basis TEXT NOT NULL,
    first_mention_date TEXT,
    date_precision TEXT NOT NULL DEFAULT 'unknown',
    earliest_verified_statement_date TEXT,
    date_confidence REAL NOT NULL DEFAULT 0,
    date_evidence TEXT,
    rationale TEXT,
    added_at TEXT NOT NULL,
    PRIMARY KEY(forecast_id, mention_id)
);
CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    as_of TEXT NOT NULL,
    verification_date TEXT,
    outcome_date TEXT,
    temporal_status TEXT NOT NULL DEFAULT 'unverified',
    deadline_status TEXT NOT NULL DEFAULT 'deadline_unknown',
    condition_status TEXT NOT NULL DEFAULT 'not_applicable',
    maturity_status TEXT NOT NULL DEFAULT 'outcome_unsettled',
    status TEXT NOT NULL,
    rationale TEXT NOT NULL,
    confidence REAL,
    model_result_json TEXT,
    model_result_raw TEXT,
    model TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evaluations_run ON evaluations(run_id, forecast_id, created_at);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    evaluation_id TEXT REFERENCES evaluations(id),
    source_id TEXT REFERENCES sources(id),
    url TEXT NOT NULL,
    title TEXT,
    published_at TEXT,
    quote TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    query TEXT,
    source_kind TEXT NOT NULL DEFAULT 'search_result'
);
CREATE INDEX IF NOT EXISTS idx_evidence_eval ON evidence(evaluation_id, forecast_id);
CREATE TABLE IF NOT EXISTS evaluation_evidence (
    evaluation_id TEXT NOT NULL REFERENCES evaluations(id),
    evidence_id TEXT NOT NULL REFERENCES evidence(id),
    PRIMARY KEY(evaluation_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS override_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluation_id TEXT NOT NULL REFERENCES evaluations(id),
    previous_status TEXT NOT NULL,
    new_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    changed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id),
    operation TEXT NOT NULL,
    subject_id TEXT,
    prompt_version TEXT NOT NULL,
    model TEXT,
    request_json TEXT,
    response_raw TEXT,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS score_tasks (
    run_id TEXT NOT NULL REFERENCES runs(id),
    forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    search_status TEXT NOT NULL DEFAULT 'pending',
    fetch_status TEXT NOT NULL DEFAULT 'pending',
    llm_status TEXT NOT NULL DEFAULT 'pending',
    verification_status TEXT NOT NULL DEFAULT 'pending',
    selected_urls_json TEXT NOT NULL DEFAULT '[]',
    search_seconds REAL NOT NULL DEFAULT 0,
    fetch_seconds REAL NOT NULL DEFAULT 0,
    llm_seconds REAL NOT NULL DEFAULT 0,
    llm_queue_wait_seconds REAL NOT NULL DEFAULT 0,
    error TEXT,
    ready_at TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(run_id, forecast_id)
);
CREATE INDEX IF NOT EXISTS idx_score_tasks_status ON score_tasks(run_id, llm_status, search_status, fetch_status);
CREATE TABLE IF NOT EXISTS score_searches (
    run_id TEXT NOT NULL REFERENCES runs(id),
    forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    query TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    result_count INTEGER NOT NULL DEFAULT 0,
    results_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    error TEXT,
    elapsed_seconds REAL NOT NULL DEFAULT 0,
    completed_at TEXT NOT NULL,
    PRIMARY KEY(run_id, forecast_id, query)
);
CREATE TABLE IF NOT EXISTS score_url_cache (
    run_id TEXT NOT NULL REFERENCES runs(id),
    url_key TEXT NOT NULL,
    url TEXT NOT NULL,
    status TEXT NOT NULL,
    result_metadata_json TEXT,
    result_blob BLOB,
    error TEXT,
    elapsed_seconds REAL NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY(run_id, url_key)
);
CREATE TABLE IF NOT EXISTS score_progress (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id),
    recorded_at TEXT NOT NULL,
    search_queued INTEGER NOT NULL DEFAULT 0,
    search_active INTEGER NOT NULL DEFAULT 0,
    fetch_queued INTEGER NOT NULL DEFAULT 0,
    fetch_active INTEGER NOT NULL DEFAULT 0,
    llm_ready INTEGER NOT NULL DEFAULT 0,
    llm_active INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0,
    llm_idle_seconds REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS score_run_metrics (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    started_at TEXT NOT NULL,
    completed_at TEXT,
    llm_idle_seconds REAL NOT NULL DEFAULT 0,
    search_queue_peak INTEGER NOT NULL DEFAULT 0,
    fetch_queue_peak INTEGER NOT NULL DEFAULT 0,
    llm_queue_peak INTEGER NOT NULL DEFAULT 0
);
"""


def connect(database: Path | str) -> sqlite3.Connection:
    path = Path(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(runs)")}
    if "stage_errors_json" not in columns:
        connection.execute("ALTER TABLE runs ADD COLUMN stage_errors_json TEXT NOT NULL DEFAULT '{}' ")
    mention_columns = {row["name"] for row in connection.execute("PRAGMA table_info(forecast_mentions)")}
    if "topic" not in mention_columns:
        connection.execute("ALTER TABLE forecast_mentions ADD COLUMN topic TEXT")
    forecast_columns = {row["name"] for row in connection.execute("PRAGMA table_info(forecasts)")}
    if "topic" not in forecast_columns:
        connection.execute("ALTER TABLE forecasts ADD COLUMN topic TEXT")
    run_source_columns = {row["name"] for row in connection.execute("PRAGMA table_info(run_sources)")}
    if "error" not in run_source_columns:
        connection.execute("ALTER TABLE run_sources ADD COLUMN error TEXT")
    task_columns = {row["name"] for row in connection.execute("PRAGMA table_info(score_tasks)")}
    if "verification_status" not in task_columns:
        connection.execute("ALTER TABLE score_tasks ADD COLUMN verification_status TEXT NOT NULL DEFAULT 'pending'")
    migrations = {
        "people": {"death_date": "TEXT"},
        "search_log": {
            "period_stratum": "TEXT",
            "query_genre": "TEXT",
        },
        "sources": {
            "spoken_date_confidence": "REAL",
            "spoken_date_evidence": "TEXT",
            "source_genre": "TEXT NOT NULL DEFAULT 'unknown'",
            "source_role": "TEXT NOT NULL DEFAULT 'unknown'",
            "authorship_status": "TEXT NOT NULL DEFAULT 'unknown'",
        },
        "run_sources": {
            "discovery_purpose": "TEXT NOT NULL DEFAULT 'unknown'",
            "discovery_stratum": "TEXT",
            "discovery_genre": "TEXT",
        },
        "forecast_mentions": {
            "statement_date": "TEXT",
            "statement_date_precision": "TEXT NOT NULL DEFAULT 'unknown'",
            "date_confidence": "REAL NOT NULL DEFAULT 0",
            "date_evidence": "TEXT",
            "deadline_date": "TEXT",
            "geography": "TEXT",
            "quantitative_parameters": "TEXT",
            "group_id": "TEXT REFERENCES forecast_groups(id)",
            "atomic_id": "TEXT",
            "atomic_index": "INTEGER NOT NULL DEFAULT 1",
            "dependencies_json": "TEXT NOT NULL DEFAULT '[]'",
            "speech_act": "TEXT NOT NULL DEFAULT 'legacy_unclassified'",
        },
        "forecasts": {
            "deadline_date": "TEXT",
            "geography": "TEXT",
            "quantitative_parameters": "TEXT",
            "horizon": "TEXT",
            "speech_act": "TEXT NOT NULL DEFAULT 'legacy_unclassified'",
        },
        "forecast_members": {
            "earliest_verified_statement_date": "TEXT",
            "date_confidence": "REAL NOT NULL DEFAULT 0",
            "date_evidence": "TEXT",
        },
        "evaluations": {
            "verification_date": "TEXT",
            "outcome_date": "TEXT",
            "temporal_status": "TEXT NOT NULL DEFAULT 'unverified'",
            "deadline_status": "TEXT NOT NULL DEFAULT 'deadline_unknown'",
            "condition_status": "TEXT NOT NULL DEFAULT 'not_applicable'",
            "maturity_status": "TEXT NOT NULL DEFAULT 'outcome_unsettled'",
        },
    }
    for table, additions in migrations.items():
        present = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        for column, declaration in additions.items():
            if column not in present:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    # Keep legacy forecast_date values for compatibility, but do not promote
    # them to verified statement dates: older versions sometimes copied
    # sources.spoken_at into forecast_date without retaining its provenance.
    connection.execute(
        "UPDATE forecasts SET deadline_date=deadline WHERE deadline_date IS NULL AND deadline IS NOT NULL"
    )
    connection.execute(
        "UPDATE evaluations SET verification_date=as_of WHERE verification_date IS NULL"
    )
    # Legacy first_mention_date may have been copied from published_at. Leave it
    # intact as historical data, but new verified-date fields start empty and
    # are recomputed from source evidence by deduplication.
    connection.execute("PRAGMA user_version = 9")
    connection.commit()


def ensure_person(
    connection: sqlite3.Connection,
    name: str,
    aliases: list[str] | None = None,
    death_date: str | None = None,
) -> sqlite3.Row:
    name = " ".join(name.split()).strip()
    if not name:
        raise ValueError("Person name must not be empty")
    aliases = [" ".join(a.split()).strip() for a in (aliases or []) if a.strip()]
    if death_date is not None:
        parsed_death, precision = parse_date(death_date)
        if not parsed_death or precision != "day":
            raise ValueError("death_date must be a full ISO calendar date")
        death_date = parsed_death
    row = connection.execute("SELECT * FROM people WHERE full_name = ? COLLATE NOCASE", (name,)).fetchone()
    if row:
        stored = json.loads(row["aliases_json"] or "[]")
        combined = list(dict.fromkeys([*stored, *aliases]))
        connection.execute(
            "UPDATE people SET aliases_json = ?, death_date=COALESCE(?, death_date), updated_at = ? WHERE id = ?",
            (json.dumps(combined, ensure_ascii=False), death_date, utc_now(), row["id"]),
        )
        connection.commit()
        if death_date:
            set_person_death_date(connection, row["id"], death_date)
        return connection.execute("SELECT * FROM people WHERE id = ?", (row["id"],)).fetchone()
    person_id = uuid.uuid4().hex
    now = utc_now()
    connection.execute(
        "INSERT INTO people(id, full_name, aliases_json, death_date, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (person_id, name, json.dumps(list(dict.fromkeys(aliases)), ensure_ascii=False), death_date, now, now),
    )
    connection.commit()
    return connection.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()


def set_person_death_date(connection: sqlite3.Connection, person_id: str, death_date: str) -> None:
    parsed_death, precision = parse_date(death_date)
    if not parsed_death or precision != "day":
        raise ValueError("death_date must be a full ISO calendar date")
    if not connection.execute("SELECT 1 FROM people WHERE id=?", (person_id,)).fetchone():
        raise ValueError(f"Unknown person id: {person_id}")
    connection.execute(
        "UPDATE people SET death_date=?, updated_at=? WHERE id=?",
        (parsed_death, utc_now(), person_id),
    )
    invalid_dates = connection.execute(
        "SELECT id, statement_date, statement_date_precision FROM forecast_mentions WHERE person_id=? AND statement_date IS NOT NULL",
        (person_id,),
    ).fetchall()
    invalid_mentions: set[str] = set()
    for row in invalid_dates:
        if not is_not_after(row["statement_date"], parsed_death):
            connection.execute(
                """UPDATE forecast_mentions SET forecast_date=NULL, date_precision='unknown', statement_date=NULL,
                   statement_date_precision='unknown', date_confidence=0, date_evidence=? WHERE id=?""",
                (json.dumps({"status": "rejected_after_death", "candidate_date": row["statement_date"],
                            "death_date": parsed_death, "previous_precision": row["statement_date_precision"]}, ensure_ascii=False), row["id"]),
            )
            invalid_mentions.add(row["id"])
    if invalid_mentions:
        placeholders = ",".join("?" for _ in invalid_mentions)
        roots = connection.execute(
            f"""SELECT DISTINCT f.canonical_id FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
               WHERE fm.mention_id IN ({placeholders})""",
            tuple(invalid_mentions),
        ).fetchall()
        root_ids = {row["canonical_id"] for row in roots}
        if root_ids:
            root_placeholders = ",".join("?" for _ in root_ids)
            connection.execute(
                f"""UPDATE forecast_members SET first_mention_date=NULL, date_precision='unknown',
                   earliest_verified_statement_date=NULL, date_confidence=0, date_evidence=NULL
                   WHERE forecast_id IN ({root_placeholders})""",
                tuple(root_ids),
            )
    connection.commit()


def create_or_resume_run(
    connection: sqlite3.Connection,
    person: sqlite3.Row,
    years: int,
    as_of: str,
    code_version: str,
    refresh: bool = False,
) -> tuple[sqlite3.Row, bool]:
    if years <= 0:
        raise ValueError("--years must be a positive integer")
    end = date.fromisoformat(as_of)
    start = calendar_years_before(end, years)
    if not refresh:
        existing = connection.execute(
            "SELECT * FROM runs WHERE person_id = ? AND years = ? AND as_of = ? ORDER BY created_at DESC LIMIT 1",
            (person["id"], years, as_of),
        ).fetchone()
        if existing:
            return existing, False
    run_id = uuid.uuid4().hex
    now = utc_now()
    connection.execute(
        """INSERT INTO runs(id, person_id, years, period_start, period_end, as_of, status,
           code_version, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)""",
        (run_id, person["id"], years, start.isoformat(), as_of, as_of, code_version, now, now),
    )
    connection.commit()
    return connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone(), True


def get_run(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        raise ValueError(f"Unknown run id: {run_id}")
    return row


def mark_stage(connection: sqlite3.Connection, run_id: str, stage: str, status: str, error: str | None = None) -> None:
    allowed = {"discover", "ingest", "extract", "deduplicate", "score", "report"}
    if stage not in allowed:
        raise ValueError(f"Unknown pipeline stage: {stage}")
    column = f"{stage}_status"
    row = connection.execute("SELECT stage_errors_json FROM runs WHERE id=?", (run_id,)).fetchone()
    errors = json_value(row["stage_errors_json"] if row else None, {})
    if error:
        errors[stage] = error
    elif status == "complete":
        errors.pop(stage, None)
    connection.execute(
        f"UPDATE runs SET {column} = ?, stage = ?, stage_errors_json = ?, updated_at = ? WHERE id = ?",
        (status, f"{stage}:{error}" if error else stage, json.dumps(errors, ensure_ascii=False), utc_now(), run_id),
    )
    connection.commit()


def finish_run(connection: sqlite3.Connection, run_id: str) -> None:
    statuses = get_run(connection, run_id)
    stage_values = [statuses[f"{stage}_status"] for stage in ("discover", "ingest", "extract", "deduplicate", "score")]
    final = "complete" if all(value == "complete" for value in stage_values) else "partial"
    counters = {
        "sources_found": connection.execute("SELECT COUNT(*) FROM run_sources WHERE run_id=?", (run_id,)).fetchone()[0],
        "sources_fetched": connection.execute(
            """SELECT COUNT(*) FROM run_sources rs WHERE rs.run_id=?
               AND rs.status IN ('fetched','extracted','extract_failed','outside_period')""",
            (run_id,),
        ).fetchone()[0],
        "forecast_mentions": connection.execute("SELECT COUNT(*) FROM forecast_mentions WHERE run_id=?", (run_id,)).fetchone()[0],
        "unique_forecasts": connection.execute(
            """SELECT COUNT(DISTINCT f.canonical_id) FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
               JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
            (run_id,),
        ).fetchone()[0],
        "evaluations": connection.execute("SELECT COUNT(*) FROM evaluations WHERE run_id=?", (run_id,)).fetchone()[0],
    }
    connection.execute(
        "UPDATE runs SET status = ?, stage = 'finished', counters_json=?, updated_at = ? WHERE id = ?",
        (final, json.dumps(counters, ensure_ascii=False), utc_now(), run_id),
    )
    connection.commit()


def reset_stages(connection: sqlite3.Connection, run_id: str, stages: list[str], reason: str) -> None:
    allowed = {"discover", "ingest", "extract", "deduplicate", "score", "report"}
    if any(stage not in allowed for stage in stages):
        raise ValueError("Unknown pipeline stage in reset request")
    row = connection.execute("SELECT stage_errors_json FROM runs WHERE id=?", (run_id,)).fetchone()
    errors = json_value(row["stage_errors_json"] if row else None, {})
    assignments = []
    for stage in stages:
        assignments.append(f"{stage}_status='not_started'")
        errors.pop(stage, None)
    assignments.extend(["status='running'", "stage=?", "stage_errors_json=?", "updated_at=?"])
    values = [reason, json.dumps(errors, ensure_ascii=False), utc_now(), run_id]
    connection.execute(f"UPDATE runs SET {', '.join(assignments)} WHERE id=?", values)
    connection.commit()


def save_source(
    connection: sqlite3.Connection,
    person_id: str,
    url: str,
    metadata: dict[str, Any] | None = None,
) -> sqlite3.Row:
    metadata = metadata or {}
    spoken_confidence = metadata.get("spoken_date_confidence")
    if spoken_confidence is not None:
        try:
            spoken_confidence = float(spoken_confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("spoken_date_confidence must be between 0 and 1") from exc
        if not 0 <= spoken_confidence <= 1:
            raise ValueError("spoken_date_confidence must be between 0 and 1")
    source_genre = str(metadata.get("source_genre") or "unknown").strip().lower().replace("-", "_")
    if source_genre not in {"interview", "speech", "transcript", "archive", "press", "official_record", "video", "other", "unknown"}:
        source_genre = "unknown"
    source_role = str(metadata.get("source_role") or "unknown").strip().lower().replace("-", "_")
    if source_role not in {"primary", "contemporaneous_secondary", "retrospective_secondary", "unknown"}:
        source_role = "unknown"
    authorship_status = str(metadata.get("authorship_status") or "unknown").strip().lower().replace("-", "_")
    if authorship_status not in {"confirmed", "attributed", "disputed", "unknown"}:
        authorship_status = "unknown"
    attribution_confidence = metadata.get("attribution_confidence")
    if attribution_confidence is not None:
        try:
            attribution_confidence = float(attribution_confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("attribution_confidence must be between 0 and 1") from exc
        if not 0 <= attribution_confidence <= 1:
            raise ValueError("attribution_confidence must be between 0 and 1")
    canonical = canonicalize_url(url)
    row = connection.execute(
        "SELECT * FROM sources WHERE person_id = ? AND canonical_url = ?", (person_id, canonical)
    ).fetchone()
    now = utc_now()
    if row:
        updates = {
            "title": metadata.get("title") or row["title"],
            "author": metadata.get("author") or row["author"],
            "source_type": metadata.get("source_type") or row["source_type"],
            "published_at": metadata.get("published_at") or row["published_at"],
            "published_precision": metadata.get("published_precision") or row["published_precision"],
            "spoken_at": metadata.get("spoken_at") or row["spoken_at"],
            "spoken_precision": metadata.get("spoken_precision") or row["spoken_precision"],
            "spoken_date_confidence": spoken_confidence if metadata.get("spoken_at") else row["spoken_date_confidence"],
            "spoken_date_evidence": metadata.get("spoken_date_evidence") if metadata.get("spoken_at") else row["spoken_date_evidence"],
            "source_genre": source_genre if source_genre != "unknown" else row["source_genre"],
            "source_role": source_role if source_role != "unknown" else row["source_role"],
            "authorship_status": authorship_status if authorship_status != "unknown" else row["authorship_status"],
            "attribution": metadata.get("attribution") or row["attribution"],
            "attribution_confidence": attribution_confidence if attribution_confidence is not None else row["attribution_confidence"],
            "transcript_source": metadata.get("transcript_source") or row["transcript_source"],
            "updated_at": now,
        }
        connection.execute(
            """UPDATE sources SET title=:title, author=:author, source_type=:source_type,
               published_at=:published_at, published_precision=:published_precision,
               spoken_at=:spoken_at, spoken_precision=:spoken_precision,
               spoken_date_confidence=:spoken_date_confidence, spoken_date_evidence=:spoken_date_evidence,
               source_genre=:source_genre, source_role=:source_role, authorship_status=:authorship_status,
               attribution=:attribution, attribution_confidence=:attribution_confidence,
               transcript_source=:transcript_source, updated_at=:updated_at WHERE id=:id""",
            {**updates, "id": row["id"]},
        )
        connection.commit()
        return connection.execute("SELECT * FROM sources WHERE id = ?", (row["id"],)).fetchone()
    source_id = uuid.uuid4().hex
    connection.execute(
        """INSERT INTO sources(id, person_id, canonical_url, url, title, author, source_type,
           published_at, published_precision, spoken_at, spoken_precision, spoken_date_confidence,
           spoken_date_evidence, source_genre, source_role, authorship_status, attribution,
           attribution_confidence, transcript_source, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            source_id,
            person_id,
            canonical,
            url,
            metadata.get("title"),
            metadata.get("author"),
            metadata.get("source_type") or "web",
            metadata.get("published_at"),
            metadata.get("published_precision") or "unknown",
            metadata.get("spoken_at"),
            metadata.get("spoken_precision") or "unknown",
            spoken_confidence,
            metadata.get("spoken_date_evidence"),
            source_genre,
            source_role,
            authorship_status,
            metadata.get("attribution") or "unclear",
            attribution_confidence,
            metadata.get("transcript_source"),
            now,
            now,
        ),
    )
    connection.commit()
    return connection.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()


def attach_source(
    connection: sqlite3.Connection,
    run_id: str,
    source_id: str,
    query: str | None = None,
    snippet: str | None = None,
    status: str = "discovered",
    discovery_purpose: str = "discovery",
    period_stratum: str | None = None,
    discovery_genre: str | None = None,
    provider: str | None = None,
) -> None:
    connection.execute(
        """INSERT INTO run_sources(run_id, source_id, discovery_query, snippet,
           discovery_purpose, discovery_stratum, discovery_genre, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, source_id) DO UPDATE SET
           discovery_query=CASE WHEN excluded.discovery_purpose='discovery' OR discovery_purpose!='discovery'
                                THEN COALESCE(excluded.discovery_query, discovery_query) ELSE discovery_query END,
           snippet=COALESCE(excluded.snippet, snippet),
           discovery_purpose=CASE WHEN excluded.discovery_purpose='discovery' THEN 'discovery'
                                  WHEN discovery_purpose='discovery' THEN 'discovery'
                                  ELSE excluded.discovery_purpose END,
           discovery_stratum=CASE WHEN excluded.discovery_purpose='discovery' OR discovery_purpose!='discovery'
                                  THEN COALESCE(excluded.discovery_stratum, discovery_stratum) ELSE discovery_stratum END,
           discovery_genre=CASE WHEN excluded.discovery_purpose='discovery' OR discovery_purpose!='discovery'
                                THEN COALESCE(excluded.discovery_genre, discovery_genre) ELSE discovery_genre END,
           status=CASE WHEN run_sources.status IN ('fetched','extracted','outside_period')
                       THEN run_sources.status ELSE excluded.status END,
           error=CASE WHEN run_sources.status IN ('fetched','extracted','outside_period')
                      THEN run_sources.error ELSE NULL END""",
        (run_id, source_id, query, snippet, discovery_purpose, period_stratum, discovery_genre, status),
    )
    if query:
        connection.execute(
            """INSERT OR IGNORE INTO source_discovery_matches(run_id, source_id, query, purpose,
               period_stratum, genre, provider, snippet, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, source_id, query, discovery_purpose, period_stratum, discovery_genre, provider, snippet, utc_now()),
        )
    connection.commit()


def log_search(
    connection: sqlite3.Connection,
    run_id: str,
    query: str,
    provider: str,
    purpose: str,
    result_count: int,
    status: str,
    error: str | None = None,
    period_stratum: str | None = None,
    query_genre: str | None = None,
) -> None:
    connection.execute(
        """INSERT INTO search_log(run_id, query, provider, purpose, searched_at,
           result_count, status, error, period_stratum, query_genre)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, query, provider, purpose, utc_now(), result_count, status, error, period_stratum, query_genre),
    )
    connection.commit()


def save_evidence(
    connection: sqlite3.Connection,
    *,
    person_id: str,
    run_id: str,
    forecast_id: str,
    url: str,
    quote: str,
    title: str | None = None,
    published_at: str | None = None,
    evaluation_id: str | None = None,
    source_id: str | None = None,
    query: str | None = None,
    source_kind: str = "search_result",
) -> sqlite3.Row:
    row = connection.execute(
        """SELECT * FROM evidence WHERE run_id=? AND forecast_id=? AND url=? AND quote=?
           ORDER BY CASE WHEN source_kind IN ('fetched_source','manual_import') THEN 0 ELSE 1 END,
           retrieved_at LIMIT 1""",
        (run_id, forecast_id, url, quote),
    ).fetchone()
    if row:
        if source_kind in {"fetched_source", "manual_import"} and row["source_kind"] == "search_snippet":
            if row["evaluation_id"] is None:
                connection.execute(
                    """UPDATE evidence SET source_kind=?, title=COALESCE(?, title),
                       published_at=COALESCE(?, published_at), query=COALESCE(?, query)
                       WHERE id=?""",
                    (source_kind, title, published_at, query, row["id"]),
                )
                connection.commit()
                return connection.execute("SELECT * FROM evidence WHERE id=?", (row["id"],)).fetchone()
            # Keep the evidence already attached to an older evaluation immutable;
            # a newly fetched/manual copy becomes a pending evidence row.
        else:
            return row
    evidence_id = uuid.uuid4().hex
    connection.execute(
        """INSERT INTO evidence(id, person_id, run_id, forecast_id, evaluation_id, source_id,
           url, title, published_at, quote, retrieved_at, query, source_kind)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            evidence_id,
            person_id,
            run_id,
            forecast_id,
            evaluation_id,
            source_id,
            url,
            title,
            published_at,
            quote,
            utc_now(),
            query,
            source_kind,
        ),
    )
    connection.commit()
    return connection.execute("SELECT * FROM evidence WHERE id=?", (evidence_id,)).fetchone()


def json_value(raw: str | None, fallback: Any) -> Any:
    try:
        return json.loads(raw) if raw else fallback
    except (json.JSONDecodeError, TypeError):
        return fallback
