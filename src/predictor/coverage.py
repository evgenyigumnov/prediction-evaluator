"""Deterministic source coverage and selection-bias diagnostics."""

from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Any

from .discovery import DISCOVERY_GENRES, period_strata


def source_coverage_for_run(connection: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    run = connection.execute("SELECT period_start, period_end FROM runs WHERE id=?", (run_id,)).fetchone()
    if not run:
        raise ValueError(f"Unknown run: {run_id}")

    strata = period_strata(run["period_start"], run["period_end"])
    query_rows = connection.execute(
        """SELECT purpose, period_stratum, query_genre, status, result_count
           FROM search_log WHERE run_id=? AND purpose IN ('discovery','completeness_audit')""",
        (run_id,),
    ).fetchall()
    match_rows = connection.execute(
        """SELECT source_id, purpose, period_stratum, genre
           FROM source_discovery_matches WHERE run_id=?""",
        (run_id,),
    ).fetchall()
    source_rows = connection.execute(
        """SELECT s.source_type, s.source_genre, s.source_role, s.authorship_status,
                  rs.discovery_purpose
           FROM run_sources rs JOIN sources s ON s.id=rs.source_id WHERE rs.run_id=?""",
        (run_id,),
    ).fetchall()

    by_stratum: list[dict[str, Any]] = []
    missing_strata: list[str] = []
    for first, last in strata:
        label = f"{first}-{last}"
        queries = [row for row in query_rows if row["purpose"] == "discovery" and row["period_stratum"] == label]
        matched_sources = {
            row["source_id"] for row in match_rows
            if row["purpose"] == "discovery" and row["period_stratum"] == label
        }
        completed = sum(row["status"] == "complete" for row in queries)
        failures = sum(row["status"] == "failed" for row in queries)
        result_items = sum(int(row["result_count"] or 0) for row in queries if row["status"] == "complete")
        entry = {
            "stratum": label,
            "queries": len(queries),
            "successful_queries": completed,
            "failed_queries": failures,
            "search_items_returned": result_items,
            "source_matches": len(matched_sources),
        }
        by_stratum.append(entry)
        if completed == 0 or result_items == 0 or not matched_sources:
            missing_strata.append(label)

    source_counts: dict[str, dict[str, int]] = {}
    for field in ("source_type", "source_genre", "source_role", "authorship_status"):
        counter: Counter[str] = Counter()
        for row in source_rows:
            if row["discovery_purpose"] == "completeness_audit":
                continue
            counter[str(row[field] or "unknown")] += 1
        source_counts[field] = dict(sorted(counter.items()))

    normal_sources = [row for row in source_rows if row["discovery_purpose"] != "completeness_audit"]
    total_normal_sources = len(normal_sources)
    roles = Counter(str(row["source_role"] or "unknown") for row in normal_sources)
    retrospective_share = roles["retrospective_secondary"] / total_normal_sources if total_normal_sources else 0.0
    unknown_role_share = roles["unknown"] / total_normal_sources if total_normal_sources else 0.0

    completed_by_genre = Counter(
        str(row["query_genre"] or "unknown") for row in query_rows
        if row["purpose"] == "discovery" and row["status"] == "complete"
    )
    source_matches_by_stratum = [entry["source_matches"] for entry in by_stratum]
    nonzero_matches = [count for count in source_matches_by_stratum if count > 0]
    imbalance = bool(
        len(nonzero_matches) >= 2
        and max(nonzero_matches) > 2 * (sum(nonzero_matches) / len(nonzero_matches))
    )

    warnings: list[dict[str, str]] = []
    if missing_strata:
        warnings.append({
            "code": "period_coverage_gaps",
            "message": "Нет пригодного покрытия источниками для периодов: " + ", ".join(missing_strata),
        })
    if not any(row["status"] == "complete" for row in query_rows if row["purpose"] == "discovery"):
        warnings.append({
            "code": "discovery_provider_failure",
            "message": "Первичные поисковые запросы не завершились; надёжно оценить покрытие источников нельзя.",
        })
    if imbalance:
        warnings.append({
            "code": "uneven_period_coverage",
            "message": "Найденные источники сосредоточены лишь в части временных страт.",
        })
    if retrospective_share > 0.5:
        warnings.append({
            "code": "retrospective_source_dominance",
            "message": "Ретроспективные вторичные источники составляют больше половины корпуса с известной ролью.",
        })
    if unknown_role_share > 0.5:
        warnings.append({
            "code": "unknown_source_role_dominance",
            "message": "У большинства источников неизвестна роль; риск смещения выборки не снят.",
        })
    missing_genres = [genre for genre, _ in DISCOVERY_GENRES if not completed_by_genre[genre]]
    if missing_genres:
        warnings.append({
            "code": "source_genre_query_gaps",
            "message": "Не было успешных поисковых запросов для жанров: " + ", ".join(missing_genres),
        })

    audit_queries = [row for row in query_rows if row["purpose"] == "completeness_audit"]
    audit_matches = {row["source_id"] for row in match_rows if row["purpose"] == "completeness_audit"}
    audit_only_sources = sum(row["discovery_purpose"] == "completeness_audit" for row in source_rows)
    if not audit_queries:
        warnings.append({
            "code": "completeness_audit_not_run",
            "message": "Отдельный поиск для аудита полноты выборки не выполнялся.",
        })
    elif not any(row["status"] == "complete" for row in audit_queries):
        warnings.append({
            "code": "completeness_audit_failed",
            "message": "Запросы аудита полноты завершились ошибкой; риск смещения выборки не проверен.",
        })
    return {
        "by_stratum": by_stratum,
        "missing_strata": missing_strata,
        "source_counts": source_counts,
        "normal_source_total": total_normal_sources,
        "audit_query_count": len(audit_queries),
        "audit_source_matches": len(audit_matches),
        "audit_only_source_count": audit_only_sources,
        "completed_queries_by_genre": dict(sorted(completed_by_genre.items())),
        "warnings": warnings,
    }
