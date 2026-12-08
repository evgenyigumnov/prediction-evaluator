"""Forecast grouping that preserves every source mention."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import date

from .db import mark_stage
from .llm import LLMError, OpenAICompatibleClient
from .normalize import comparable_text, is_not_after, sha256_text, token_set, utc_now
from .pipeline import _prompt


_STOPWORDS = {
    "a", "an", "and", "as", "at", "be", "by", "for", "from", "in", "into", "is", "it",
    "of", "on", "or", "that", "the", "their", "then", "there", "this", "to", "was", "were",
    "will", "with", "would", "будет", "будут", "быть", "в", "во", "для", "до", "за", "и",
    "из", "к", "ко", "на", "не", "но", "о", "об", "от", "по", "под", "при", "с", "со",
    "станет", "станут", "это", "что", "через", "чтобы", "весь", "все", "год", "году",
}
_SEMANTIC_ALIASES: tuple[tuple[str, str], ...] = (
    (r"north atlantic treaty organization|north atlantic alliance|североатлантическ\w* альянс|\bnato\b|нато", "nato"),
    (r"united states of america|united states|\busa\b|\bu\.s\.a?\.?\b|соединенн\w* штат\w*|\bсша\b", "usa"),
    (r"russian federation|российск\w* федерац\w*|\bрф\b|\brussia\b|росси\w*", "russia"),
    (r"\bcanada\b|канад\w*", "canada"),
    (r"\bmexico\b|мексик\w*", "mexico"),
    (r"\bturkey\b|\bturkiye\b|турци\w*", "turkey"),
    (r"\biran\b|иран\w*", "iran"),
    (r"\bsyria\b|сири\w*", "syria"),
    (r"\biraq\b|ирак\w*", "iraq"),
    (r"\bukraine\b|украин\w*", "ukraine"),
    (r"\bchina\b|\bprc\b|\bкнр\b|кита\w*", "china"),
    (r"north american union|североамериканск\w* союз", "usa canada mexico union"),
    (r"cease to exist|break up|break apart|disintegrat\w*|collapse|распад\w*|развал\w*|прекрат\w* существован\w*", "collapse"),
    (r"unite|unifies|unification|unify|merge into one state|one state|объедин\w*|единое государство|создад\w* союз", "union"),
    (r"oil price|crude oil|\boil\b|нефт\w*", "oil"),
    (r"superpower|super-power|сверхдержав\w*|могуч\w* импери\w*", "superpower"),
    (r"new world order|world order|multipolar world|миров\w* поряд\w*|миропоряд\w*|передел мира", "worldorder"),
    (r"coastal cities|coastal towns|прибрежн\w* город\w*", "coastalcities"),
    (r"flood\w*|submerg\w*|затоп\w*|уйд\w* под воду", "flood"),
    (r"military operation|military action|armed conflict|start of the war|войн\w*|военн\w* действ\w*|военн\w* операц\w*|боев\w* действ\w*", "militaryaction"),
    (r"alliance|coalition|союз\w*|альянс\w*", "alliance"),
)


def _semantic_tokens(value: str) -> set[str]:
    text = value.casefold()
    for pattern, replacement in _SEMANTIC_ALIASES:
        text = re.sub(pattern, f" {replacement} ", text, flags=re.IGNORECASE)
    # Deadlines and values stay in the stored event dimensions. Normalize them
    # only for candidate retrieval so changed terms can be linked as versions.
    text = re.sub(r"\b(?:19|20)\d{2}\b", " year ", text)
    text = re.sub(r"\d+(?:[.,]\d+)?", " quantity ", text)
    return {token for token in token_set(text) if token not in _STOPWORDS}


def _text(row: sqlite3.Row | dict[str, object], key: str) -> str:
    try:
        value = row[key]
    except (KeyError, IndexError):
        return ""
    return " ".join(str(value or "").split())


def _event_features(row: sqlite3.Row | dict[str, object]) -> tuple[set[str], set[str]]:
    anchors = _semantic_tokens(" ".join(filter(None, (_text(row, "subject"), _text(row, "geography")))))
    # Broad labels describe a topic but do not identify a forecast event.
    generic_anchors = {
        "politics", "political", "climate", "economy", "economic", "world",
        "global", "society", "humanity", "future", "country", "countries",
        "nation", "people", "change", "situation",
    }
    anchors -= generic_anchors
    outcome_text = _text(row, "expected_outcome") or _text(row, "canonical_summary") or _text(row, "summary")
    outcome = _semantic_tokens(outcome_text)
    if not anchors:
        anchors = set(outcome)
    return anchors, outcome


def _overlap_coefficient(left: set[str], right: set[str]) -> float:
    return len(left & right) / min(len(left), len(right)) if left and right else 0.0


def _could_be_same_event(left: sqlite3.Row | dict[str, object], right: sqlite3.Row | dict[str, object]) -> bool:
    left_anchors, left_outcome = _event_features(left)
    right_anchors, right_outcome = _event_features(right)
    anchor_overlap = _overlap_coefficient(left_anchors, right_anchors)
    outcome_overlap = _overlap_coefficient(left_outcome, right_outcome)
    common = left_anchors & right_anchors
    # A shared theme such as politics or climate is not an event anchor.
    if common and (outcome_overlap >= 0.25 or anchor_overlap >= 0.75):
        return True
    all_left, all_right = left_anchors | left_outcome, right_anchors | right_outcome
    non_event_terms = {"alliance", "union", "collapse", "oil", "superpower", "worldorder", "flood", "militaryaction", "quantity", "year"}
    specific_common = (all_left & all_right) - non_event_terms
    return len(specific_common) >= 2 and outcome_overlap >= 0.3


def _signature(row: sqlite3.Row) -> str:
    subject = _text(row, "subject")
    expected_outcome = _text(row, "expected_outcome")
    fields = [
        subject,
        expected_outcome,
        _text(row, "geography"),
        _text(row, "quantitative_parameters"),
        _text(row, "condition"),
        _text(row, "deadline_date") or _text(row, "deadline"),
        _text(row, "horizon"),
        _text(row, "forecast_type"),
    ]
    # Incomplete extraction must not make unrelated assertions share the same
    # all-empty key. Include source wording when either core event field is
    # absent; complete structured forecasts keep their existing stable key.
    if not subject or not expected_outcome:
        summary = comparable_text(_text(row, "summary"))
        quote = comparable_text(_text(row, "quote"))
        raw_fragment = comparable_text(_text(row, "raw_fragment"))
        fallback = summary or quote or raw_fragment
        if fallback:
            fields.extend(("incomplete-assertion", summary, quote or raw_fragment))
        else:
            fields.extend(("incomplete-assertion", _text(row, "id")))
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
           subject, topic, expected_outcome, condition, geography, quantitative_parameters,
           horizon, deadline, deadline_date, speech_act, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
            _text(mention, "geography"),
            _text(mention, "quantitative_parameters"),
            _text(mention, "horizon"),
            mention["deadline"],
            mention["deadline_date"] if "deadline_date" in mention.keys() else mention["deadline"],
            _text(mention, "speech_act") or "legacy_unclassified",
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


def _first_confirmed(connection: sqlite3.Connection, forecast_id: str) -> tuple[str | None, str, float, str | None]:
    rows = connection.execute(
        """SELECT m.statement_date, m.statement_date_precision, m.date_confidence, m.date_evidence,
           p.death_date FROM forecast_members fm
           JOIN forecast_mentions m ON m.id=fm.mention_id JOIN sources s ON s.id=m.source_id
           JOIN people p ON p.id=m.person_id
           WHERE fm.forecast_id=?""",
        (forecast_id,),
    ).fetchall()
    dated: list[tuple[date, str, str, float, str | None]] = []
    for row in rows:
        value = row["statement_date"]
        precision = row["statement_date_precision"] or "unknown"
        confidence = float(row["date_confidence"] or 0)
        evidence = row["date_evidence"]
        if confidence < 0.8 or not evidence:
            continue
        if row["death_date"] and value and not is_not_after(value, row["death_date"]):
            continue
        ordered = _date_order(value)
        if ordered and value:
            dated.append((ordered, value, precision or "unknown", confidence, evidence))
    if not dated:
        return None, "unknown", 0.0, None
    _, value, precision, confidence, evidence = min(dated, key=lambda item: item[0])
    return value, precision, confidence, evidence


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


def _candidate_pairs(
    forecasts: list[sqlite3.Row],
    run_forecast_ids: set[str],
) -> list[tuple[sqlite3.Row, sqlite3.Row]]:
    """Block likely same-event pairs using structured anchors, not topic alone."""
    token_index: dict[str, list[str]] = {}
    forecast_map = {str(row["id"]): row for row in forecasts}
    candidate_ids: set[tuple[str, str]] = set()
    for row in forecasts:
        forecast_id = str(row["id"])
        if forecast_id not in run_forecast_ids:
            continue
        anchors, outcome = _event_features(row)
        for token in anchors | outcome:
            if token in _STOPWORDS or len(token) < 3:
                continue
            for other_id in token_index.get(token, []):
                candidate_ids.add(tuple(sorted((other_id, forecast_id))))
            token_index.setdefault(token, []).append(forecast_id)
    result: list[tuple[sqlite3.Row, sqlite3.Row]] = []
    for left_id, right_id in sorted(candidate_ids):
        left, right = forecast_map[left_id], forecast_map[right_id]
        if left["canonical_id"] == right["canonical_id"]:
            continue
        if _could_be_same_event(left, right):
            result.append((left, right))
    return result


def _normalize_relationship(value: dict[str, object]) -> str:
    relation = str(value.get("relationship") or value.get("relation") or "").strip().lower()
    if relation in {"duplicate", "variant", "different"}:
        return relation
    # Accept the previous prompt contract while the cache of model responses
    # and custom compatible endpoints migrate to the relationship schema.
    legacy = value.get("same_forecast")
    if isinstance(legacy, bool):
        return "duplicate" if legacy else "different"
    raise ValueError("Expected relationship to be duplicate, variant, or different")


def _record_variant(
    connection: sqlite3.Connection,
    run_id: str,
    left: sqlite3.Row,
    right: sqlite3.Row,
    rationale: str,
    evidence: dict[str, object],
) -> None:
    left_date, _, _, _ = _first_confirmed(connection, left["id"])
    right_date, _, _, _ = _first_confirmed(connection, right["id"])
    left_order, right_order = _date_order(left_date), _date_order(right_date)
    if left_order and right_order and left_order != right_order:
        variant, original = (left, right) if left_order > right_order else (right, left)
    elif left_order and not right_order:
        variant, original = right, left
    elif right_order and not left_order:
        variant, original = left, right
    else:
        variant, original = (left, right) if left["created_at"] > right["created_at"] else (right, left)
    connection.execute(
        """INSERT OR IGNORE INTO forecast_relations(
           id, run_id, forecast_id, related_forecast_id, relation_type, rationale, evidence_json, created_at)
           VALUES (?, ?, ?, ?, 'variant', ?, ?, ?)""",
        (uuid.uuid4().hex, run_id, variant["id"], original["id"], rationale,
         json.dumps(evidence, ensure_ascii=False, sort_keys=True), utc_now()),
    )
    connection.commit()


def _mention_context(connection: sqlite3.Connection, forecast_id: str, limit: int = 3) -> list[dict[str, object]]:
    rows = connection.execute(
        """SELECT m.summary, m.quote, m.raw_fragment, m.statement_date, m.date_confidence,
           s.url, s.title, s.published_at FROM forecast_members fm
           JOIN forecast_mentions m ON m.id=fm.mention_id JOIN sources s ON s.id=m.source_id
           WHERE fm.forecast_id=? ORDER BY CASE WHEN m.statement_date IS NULL THEN 1 ELSE 0 END,
           m.statement_date, m.created_at LIMIT ?""",
        (forecast_id, limit),
    ).fetchall()
    return [dict(row) for row in rows]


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
        """SELECT m.*, s.published_at, s.published_precision, s.spoken_at, s.spoken_precision,
           s.spoken_date_confidence, s.spoken_date_evidence, s.url AS source_url, s.title AS source_title
           FROM forecast_mentions m JOIN sources s ON s.id=m.source_id
           WHERE m.run_id=? AND m.extraction_status='accepted' ORDER BY m.created_at, m.id""",
        (run["id"],),
    ).fetchall()
    forecast_by_id: dict[str, sqlite3.Row] = {}
    for mention in mentions:
        forecast = _create_or_get_forecast(connection, run["person_id"], mention)
        root = connection.execute("SELECT canonical_id FROM forecasts WHERE id=?", (forecast["id"],)).fetchone()[0]
        connection.execute(
            """INSERT OR IGNORE INTO forecast_members(forecast_id, mention_id, dedup_basis,
               first_mention_date, date_precision, earliest_verified_statement_date, date_confidence,
               date_evidence, rationale, added_at) VALUES (?, ?, ?, NULL, 'unknown', NULL, 0, NULL, ?, ?)""",
            (root, mention["id"], "exact-normalized-signature", "Exact normalized assertion signature", utc_now()),
        )
        forecast_by_id[root] = connection.execute("SELECT * FROM forecasts WHERE id=?", (root,)).fetchone()
    connection.commit()
    run_forecast_ids = set(forecast_by_id)
    forecasts = connection.execute(
        "SELECT * FROM forecasts WHERE person_id=? AND id=canonical_id ORDER BY created_at, id",
        (run["person_id"],),
    ).fetchall()
    candidate_pairs = _candidate_pairs(forecasts, run_forecast_ids)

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
            request_data = {
                "forecast_a": dict(left),
                "forecast_a_source_mentions": _mention_context(connection, left_root),
                "forecast_b": dict(right),
                "forecast_b_source_mentions": _mention_context(connection, right_root),
            }
            request_text = json.dumps(request_data, ensure_ascii=False)
            try:
                response = client.ask_json(
                    prompt,
                    request_text,
                    lambda value: (
                        None if isinstance(value.get("rationale"), str) and (
                            value.get("relationship") in {"duplicate", "variant", "different"}
                            or isinstance(value.get("same_forecast"), bool)
                        ) else (_ for _ in ()).throw(ValueError("Expected relationship and rationale"))
                    ),
                )
                connection.execute(
                    """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                       request_json, response_raw, status, created_at) VALUES (?, 'deduplicate', ?, ?, ?, ?, ?, 'complete', ?)""",
                    (run["id"], left["id"] + ":" + right["id"], prompt_version, response.model, request_text, response.raw, utc_now()),
                )
                relation = _normalize_relationship(response.value)
                if relation == "duplicate":
                    left_date, _, _, _ = _first_confirmed(connection, left_root)
                    right_date, _, _, _ = _first_confirmed(connection, right_root)
                    left_order, right_order = _date_order(left_date), _date_order(right_date)
                    if right_order and (not left_order or right_order < left_order):
                        winner, loser = right_root, left_root
                    else:
                        winner, loser = left_root, right_root
                    _merge_forecasts(connection, winner, loser, str(response.value["rationale"]))
                    merge_count += 1
                elif relation == "variant":
                    _record_variant(
                        connection, run["id"], left, right, str(response.value["rationale"]),
                        {"relationship": relation, "dimensions": response.value.get("changed_dimensions", [])},
                    )
            except (LLMError, ValueError) as exc:
                failures.append(str(exc))
                connection.execute(
                    """INSERT INTO prompt_runs(run_id, operation, subject_id, prompt_version, model,
                       request_json, status, error, created_at) VALUES (?, 'deduplicate', ?, ?, ?, ?, 'failed', ?, ?)""",
                    (run["id"], left["id"] + ":" + right["id"], prompt_version, client.model, request_text, str(exc), utc_now()),
                )
                connection.commit()
    final_roots = connection.execute(
        """SELECT DISTINCT f.canonical_id FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
           JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=?""",
        (run["id"],),
    ).fetchall()
    for item in final_roots:
        root = item["canonical_id"]
        first_date, precision, confidence, evidence = _first_confirmed(connection, root)
        connection.execute(
            """UPDATE forecast_members SET first_mention_date=?, date_precision=?,
               earliest_verified_statement_date=?, date_confidence=?, date_evidence=? WHERE forecast_id=?""",
            (first_date, precision, first_date, confidence, evidence, root),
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
