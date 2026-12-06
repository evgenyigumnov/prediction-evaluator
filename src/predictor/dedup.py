"""Forecast grouping that preserves every source mention."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date

from .db import mark_stage
from .llm import LLMError, OpenAICompatibleClient
from .normalize import comparable_text, jaccard, sha256_text, token_set, utc_now
from .pipeline import _prompt


def _signature(row: sqlite3.Row) -> str:
    fields = [
        row["subject"] or "",
        row["expected_outcome"] or "",
        row["condition"] or "",
        row["deadline"] or "",
        row["forecast_type"] or "",
        row["summary"] or "",
    ]
    return "|".join(comparable_text(str(value)) for value in fields)


def _create_or_get_forecast(connection: sqlite3.Connection, person_id: str, mention: sqlite3.Row) -> sqlite3.Row:
    signature = _signature(mention)
    key = sha256_text(signature)
    found = connection.execute(
        "SELECT * FROM forecasts WHERE person_id=? AND dedup_key=?", (person_id, key)
    ).fetchone()
    if found:
        return found
    forecast_id = uuid.uuid4().hex
    connection.execute(
        """INSERT INTO forecasts(id, person_id, dedup_key, canonical_id, canonical_summary,
           subject, topic, expected_outcome, condition, deadline, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            forecast_id,
            person_id,
            key,
            forecast_id,
            mention["summary"],
            mention["subject"],
            mention["topic"],
            mention["expected_outcome"],
            mention["condition"],
            mention["deadline"],
            utc_now(),
        ),
    )
    return connection.execute("SELECT * FROM forecasts WHERE id=?", (forecast_id,)).fetchone()


def _date_order(value: str | None) -> date | None:
    if not value:
        return None
    try:
        if len(value) == 4:
            return date(int(value), 1, 1)
        if len(value) == 7:
            year, month = map(int, value.split("-"))
            return date(year, month, 1)
        return date.fromisoformat(value)
    except ValueError:
        return None


def _first_confirmed(connection: sqlite3.Connection, forecast_id: str) -> tuple[str | None, str]:
    rows = connection.execute(
        """SELECT m.forecast_date, m.date_precision, s.spoken_at, s.spoken_precision,
           s.published_at, s.published_precision FROM forecast_members fm
           JOIN forecast_mentions m ON m.id=fm.mention_id JOIN sources s ON s.id=m.source_id
           WHERE fm.forecast_id=?""",
        (forecast_id,),
    ).fetchall()
    dated: list[tuple[date, str, str]] = []
    for row in rows:
        value = row["forecast_date"] or row["spoken_at"] or row["published_at"]
        precision = row["date_precision"] if row["forecast_date"] else row["spoken_precision"] if row["spoken_at"] else row["published_precision"]
        ordered = _date_order(value)
        if ordered and value:
            dated.append((ordered, value, precision or "unknown"))
    if not dated:
        return None, "unknown"
    _, value, precision = min(dated, key=lambda item: item[0])
    return value, precision


def _merge_forecasts(connection: sqlite3.Connection, winner: str, loser: str, rationale: str) -> None:
    winner_row = connection.execute("SELECT canonical_id FROM forecasts WHERE id=?", (winner,)).fetchone()
    loser_row = connection.execute("SELECT canonical_id FROM forecasts WHERE id=?", (loser,)).fetchone()
    if not winner_row or not loser_row:
        return
    winner_root, loser_root = winner_row["canonical_id"], loser_row["canonical_id"]
    if winner_root == loser_root:
        return
    connection.execute("UPDATE forecasts SET canonical_id=? WHERE canonical_id=? OR id=?", (winner_root, loser_root, loser_root))
    members = connection.execute("SELECT mention_id, first_mention_date, date_precision FROM forecast_members WHERE forecast_id=?", (loser_root,)).fetchall()
    for member in members:
        current = connection.execute("SELECT 1 FROM forecast_members WHERE mention_id=?", (member["mention_id"],)).fetchone()
        if current:
            connection.execute("UPDATE forecast_members SET forecast_id=?, rationale=? WHERE mention_id=?", (winner_root, rationale, member["mention_id"]))
    connection.commit()


def deduplicate_stage(
    connection: sqlite3.Connection,
    run: sqlite3.Row,
    client: OpenAICompatibleClient,
) -> tuple[int, int]:
    if run["deduplicate_status"] == "complete":
        unique = connection.execute(
            """SELECT COUNT(DISTINCT f.canonical_id) FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
               JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
            (run["id"],),
        ).fetchone()[0]
        return int(unique), 0
    mentions = connection.execute(
        """SELECT m.*, s.published_at, s.published_precision, s.spoken_at, s.spoken_precision
           FROM forecast_mentions m JOIN sources s ON s.id=m.source_id
           WHERE m.run_id=? AND m.extraction_status='accepted' ORDER BY m.created_at, m.id""",
        (run["id"],),
    ).fetchall()
    forecast_by_id: dict[str, sqlite3.Row] = {}
    for mention in mentions:
        forecast = _create_or_get_forecast(connection, run["person_id"], mention)
        first_date = mention["forecast_date"] or mention["spoken_at"] or mention["published_at"]
        precision = mention["date_precision"] if mention["forecast_date"] else mention["spoken_precision"] if mention["spoken_at"] else mention["published_precision"]
        root = connection.execute("SELECT canonical_id FROM forecasts WHERE id=?", (forecast["id"],)).fetchone()[0]
        connection.execute(
            """INSERT OR IGNORE INTO forecast_members(forecast_id, mention_id, dedup_basis,
               first_mention_date, date_precision, rationale, added_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (root, mention["id"], "exact-normalized-signature", first_date, precision or "unknown", "Exact normalized assertion signature", utc_now()),
        )
        forecast_by_id[root] = connection.execute("SELECT * FROM forecasts WHERE id=?", (root,)).fetchone()
    connection.commit()

    run_forecast_ids = set(forecast_by_id)
    forecasts = connection.execute(
        "SELECT * FROM forecasts WHERE person_id=? AND id=canonical_id ORDER BY created_at, id",
        (run["person_id"],),
    ).fetchall()
    candidate_ids: set[tuple[str, str]] = set()
    token_index: dict[str, list[str]] = {}
    forecast_map = {row["id"]: row for row in forecasts}
    for right in forecasts:
        right_text = " ".join(filter(None, [right["subject"], right["expected_outcome"], right["canonical_summary"]]))
        for token in token_set(right_text):
            for left_id in token_index.get(token, []):
                if right["id"] not in run_forecast_ids and left_id not in run_forecast_ids:
                    continue
                candidate_ids.add(tuple(sorted((left_id, right["id"]))))
            token_index.setdefault(token, []).append(right["id"])
    candidate_pairs: list[tuple[sqlite3.Row, sqlite3.Row]] = []
    for left_id, right_id in sorted(candidate_ids):
        left, right = forecast_map[left_id], forecast_map[right_id]
        if left["id"] not in run_forecast_ids and right["id"] not in run_forecast_ids:
            continue
        if left["canonical_id"] == right["canonical_id"]:
            continue
        if left["deadline"] and right["deadline"] and left["deadline"] != right["deadline"]:
            continue
        if left["condition"] and right["condition"] and comparable_text(left["condition"]) != comparable_text(right["condition"]):
            continue
        left_text = " ".join(filter(None, [left["subject"], left["expected_outcome"], left["canonical_summary"]]))
        right_text = " ".join(filter(None, [right["subject"], right["expected_outcome"], right["canonical_summary"]]))
        same_subject = bool(left["subject"] and right["subject"] and comparable_text(left["subject"]) == comparable_text(right["subject"]))
        if jaccard(left_text, right_text) >= 0.72 or (same_subject and jaccard(left_text, right_text) >= 0.5):
            candidate_pairs.append((left, right))

    merge_count = 0
    failures: list[str] = []
    if candidate_pairs and not client.configured:
        mark_stage(connection, run["id"], "deduplicate", "partial", f"{len(candidate_pairs)} similar pair(s) await configured LLM review")
    else:
        prompt = _prompt("compare_forecasts.md")
        prompt_version = sha256_text(prompt)[:16]
        for left, right in candidate_pairs:
            # A previous candidate may have been merged by an earlier pair.
            left_root = connection.execute("SELECT canonical_id FROM forecasts WHERE id=?", (left["id"],)).fetchone()[0]
            right_root = connection.execute("SELECT canonical_id FROM forecasts WHERE id=?", (right["id"],)).fetchone()[0]
            if left_root == right_root:
                continue
            request_data = {"forecast_a": dict(left), "forecast_b": dict(right)}
            request_text = json.dumps(request_data, ensure_ascii=False)
            try:
                response = client.ask_json(
                    prompt,
                    request_text,
                    lambda value: (
                        None if isinstance(value.get("same_forecast"), bool) and isinstance(value.get("rationale"), str)
                        else (_ for _ in ()).throw(ValueError("Expected same_forecast boolean and rationale string"))
                    ),
                )
                connection.execute(
                    """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                       request_json, response_raw, status, created_at) VALUES (?, 'deduplicate', ?, ?, ?, ?, ?, 'complete', ?)""",
                    (run["id"], left["id"] + ":" + right["id"], prompt_version, response.model, request_text, response.raw, utc_now()),
                )
                if response.value["same_forecast"]:
                    left_date, _ = _first_confirmed(connection, left_root)
                    right_date, _ = _first_confirmed(connection, right_root)
                    left_order, right_order = _date_order(left_date), _date_order(right_date)
                    if right_order and (not left_order or right_order < left_order):
                        winner, loser = right_root, left_root
                    else:
                        winner, loser = left_root, right_root
                    _merge_forecasts(connection, winner, loser, str(response.value["rationale"]))
                    merge_count += 1
            except (LLMError, ValueError) as exc:
                failures.append(str(exc))
                connection.execute(
                    """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                       request_json, status, error, created_at) VALUES (?, 'deduplicate', ?, ?, ?, ?, 'failed', ?, ?)""",
                    (run["id"], left["id"] + ":" + right["id"], prompt_version, client.model, request_text, str(exc), utc_now()),
                )
                connection.commit()
    if failures:
        mark_stage(connection, run["id"], "deduplicate", "partial", f"{len(failures)} model comparison(s) failed")
    elif not candidate_pairs or client.configured:
        mark_stage(connection, run["id"], "deduplicate", "complete")
    unique = connection.execute(
        """SELECT COUNT(DISTINCT f.canonical_id) FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
           JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
        (run["id"],),
    ).fetchone()[0]
    return int(unique), merge_count
