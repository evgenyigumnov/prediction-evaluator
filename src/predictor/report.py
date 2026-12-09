"""Reproducible Markdown reporting with counts, denominators, and citations."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import AppConfig
from .db import finish_run, get_run, json_value, mark_stage
from .normalize import markdown_cell, safe_slug
from .scoring import _deadline_status, effective_status, latest_evaluation_groups, metrics_for_run


STATUS_LABELS = {
    "fulfilled": "Сбылся",
    "partially_fulfilled": "Сбылся частично",
    "not_fulfilled": "Не сбылся",
    "pending": "Срок не наступил / прогноз открыт",
    "unclear": "Неясно",
    "not_verifiable": "Непроверяемо",
    "insufficient_evidence": "Недостаточно доказательств",
    "condition_not_met": "\u0423\u0441\u043b\u043e\u0432\u0438\u0435 \u043d\u0435 \u043d\u0430\u0441\u0442\u0443\u043f\u0438\u043b\u043e",
    "unscored": "Оценка не выполнена",
}


def _markdown_link(label: str, url: str) -> str:
    label = label.replace("[", "\\[").replace("]", "\\]")
    url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    return f"[{label}]({url})"


def _run_forecasts(connection: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    evaluations_by_root = {
        str(row["canonical_forecast_id"]): row for row in latest_evaluation_groups(connection, run_id)
    }
    roots = connection.execute(
        """SELECT DISTINCT f.id, f.canonical_summary, f.subject, f.topic, f.expected_outcome, f.condition,
           f.geography, f.quantitative_parameters, f.horizon, f.deadline, f.deadline_date, f.speech_act FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
           JOIN forecast_mentions m ON m.id=fm.mention_id WHERE f.id=f.canonical_id AND m.run_id=?
           ORDER BY f.id""",
        (run_id,),
    ).fetchall()
    result: list[dict[str, Any]] = []
    as_of = connection.execute("SELECT as_of FROM runs WHERE id=?", (run_id,)).fetchone()[0]
    for forecast in roots:
        mentions = connection.execute(
            """SELECT m.*, g.parent_statement_id, g.parent_quote, g.parent_context,
               fm.earliest_verified_statement_date, fm.date_precision AS verified_date_precision,
               fm.date_confidence AS verified_date_confidence, fm.date_evidence AS verified_date_evidence,
               s.url, s.title AS source_title, s.author AS source_author,
               s.published_at, s.published_precision, s.spoken_at, s.spoken_precision,
               s.spoken_date_confidence, s.spoken_date_evidence
               , s.transcript_source
               FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
               LEFT JOIN forecast_groups g ON g.id=m.group_id
               JOIN sources s ON s.id=m.source_id WHERE fm.forecast_id=? AND m.run_id=?
               ORDER BY CASE WHEN fm.earliest_verified_statement_date IS NULL THEN 1 ELSE 0 END,
               fm.earliest_verified_statement_date, m.created_at""",
            (forecast["id"], run_id),
        ).fetchall()
        if not mentions:
            continue
        rendered_mentions: list[dict[str, Any]] = []
        for mention in mentions:
            mention_data = dict(mention)
            extraction = json_value(mention_data.get("extraction_json"), {})
            if not isinstance(extraction, dict):
                extraction = {}
            mention_data["quote_type"] = str(extraction.get("quote_type") or "verbatim")
            mention_data["quote_verification"] = extraction.get("source_support_verification")
            rendered_mentions.append(mention_data)
        first = next((row for row in mentions if row["earliest_verified_statement_date"] and row["verified_date_confidence"] >= 0.8), mentions[0])
        first_date = first["earliest_verified_statement_date"] if first["verified_date_confidence"] >= 0.8 else None
        precision = first["verified_date_precision"] if first_date else "unknown"
        first_date_basis = "подтверждённая дата оригинального высказывания" if first_date else "дата высказывания не подтверждена; дата публикации хранится отдельно"
        evaluation = evaluations_by_root.get(str(forecast["id"]))
        task = connection.execute(
            "SELECT verification_status, error FROM score_tasks WHERE run_id=? AND forecast_id=?",
            (run_id, forecast["id"]),
        ).fetchone()
        evidence_rows = []
        if evaluation:
            evidence_rows = connection.execute(
                """SELECT DISTINCT evidence.* FROM evidence LEFT JOIN evaluation_evidence ee ON ee.evidence_id=evidence.id
                   WHERE ee.evaluation_id=? OR evidence.evaluation_id=? ORDER BY evidence.published_at, evidence.url""",
                (evaluation["id"], evaluation["id"]),
            ).fetchall()
        variant_relations = connection.execute(
            """SELECT fr.forecast_id, fr.related_forecast_id, fr.rationale,
               variant.canonical_summary AS variant_summary, original.canonical_summary AS original_summary,
               variant.canonical_id AS variant_root, original.canonical_id AS original_root
               FROM forecast_relations fr JOIN forecasts variant ON variant.id=fr.forecast_id
               JOIN forecasts original ON original.id=fr.related_forecast_id
               WHERE fr.run_id=? AND (variant.canonical_id=? OR original.canonical_id=?)
               ORDER BY fr.created_at, fr.id""",
            (run_id, forecast["id"], forecast["id"]),
        ).fetchall()
        result.append(
            {
                "id": forecast["id"],
                "summary": forecast["canonical_summary"],
                "subject": forecast["subject"],
                "topic": forecast["topic"],
                "expected_outcome": forecast["expected_outcome"],
                "condition": forecast["condition"],
                "speech_act": forecast["speech_act"],
                "deadline": forecast["deadline"],
                "deadline_date": forecast["deadline_date"],
                "geography": forecast["geography"] if "geography" in forecast.keys() else None,
                "quantitative_parameters": forecast["quantitative_parameters"] if "quantitative_parameters" in forecast.keys() else None,
                "horizon": forecast["horizon"] if "horizon" in forecast.keys() else None,
                "mentions": rendered_mentions,
                "first_date": first_date,
                "first_precision": precision or "unknown",
                "first_date_basis": first_date_basis,
                "date_confidence": float(first["verified_date_confidence"] or 0),
                "date_evidence": first["verified_date_evidence"],
                "evaluation": evaluation,
                "evaluation_conflict": bool(evaluation and evaluation.get("status_conflict")),
                "conflicting_statuses": evaluation.get("conflicting_statuses", []) if evaluation else [],
                "status": effective_status(connection, evaluation) if evaluation else "unscored",
                "deadline_status": evaluation["deadline_status"] if evaluation else _deadline_status(forecast, as_of),
                "condition_status": evaluation["condition_status"] if evaluation else ("unknown" if forecast["condition"] else "not_applicable"),
                "maturity_status": evaluation["maturity_status"] if evaluation else ("technical_error" if task and task["verification_status"] == "technical_error" else "unscored"),
                "verification_status": task["verification_status"] if task else "pending",
                "verification_error": task["error"] if task else None,
                "evidence": evidence_rows,
                "variant_relations": variant_relations,
            }
        )
    return result


def _stage_rows(run: sqlite3.Row) -> list[tuple[str, str, str]]:
    details = json_value(run["stage_errors_json"], {})
    return [
        (label, run[f"{key}_status"], details.get(key, ""))
        for key, label in (
            ("discover", "Поиск и импорт"),
            ("ingest", "Загрузка материалов"),
            ("extract", "Извлечение прогнозов"),
            ("deduplicate", "Дедупликация"),
            ("score", "Проверка исходов"),
            ("report", "Формирование отчета"),
        )
    ]


def _render(connection: sqlite3.Connection, run: sqlite3.Row, forecasts: list[dict[str, Any]]) -> str:
    person = connection.execute("SELECT * FROM people WHERE id=?", (run["person_id"],)).fetchone()
    metrics = metrics_for_run(connection, run["id"])
    logs = connection.execute("SELECT * FROM search_log WHERE run_id=? ORDER BY id", (run["id"],)).fetchall()
    score_metrics = connection.execute(
        "SELECT * FROM score_run_metrics WHERE run_id=?", (run["id"],)
    ).fetchone()
    score_task_metrics = connection.execute(
        """SELECT COUNT(*) AS total, SUM(search_seconds) AS search_seconds,
           SUM(fetch_seconds) AS fetch_seconds, SUM(llm_seconds) AS llm_seconds,
           SUM(llm_queue_wait_seconds) AS llm_queue_wait_seconds,
           SUM(CASE WHEN search_status='partial' THEN 1 ELSE 0 END) AS search_partial,
           SUM(CASE WHEN fetch_status='partial' THEN 1 ELSE 0 END) AS fetch_partial,
           SUM(CASE WHEN llm_status='failed' THEN 1 ELSE 0 END) AS llm_failed,
           SUM(CASE WHEN verification_status='technical_error' THEN 1 ELSE 0 END) AS technical_errors
           FROM score_tasks WHERE run_id=?""",
        (run["id"],),
    ).fetchone()
    failed_sources = connection.execute(
        """SELECT s.*, rs.error AS run_error FROM run_sources rs JOIN sources s ON s.id=rs.source_id
           WHERE rs.run_id=? AND rs.status='fetch_failed' ORDER BY s.url""",
        (run["id"],),
    ).fetchall()
    source_inventory = connection.execute(
        """SELECT s.*, rs.status AS run_source_status, rs.error AS run_error FROM run_sources rs
           JOIN sources s ON s.id=rs.source_id WHERE rs.run_id=? ORDER BY s.published_at, s.title, s.url""",
        (run["id"],),
    ).fetchall()
    excluded_rows = connection.execute(
        """SELECT x.*, s.url, s.title AS source_title, s.published_at
           FROM excluded_statements x JOIN sources s ON s.id=x.source_id
           WHERE x.run_id=? ORDER BY x.speech_act, s.published_at, x.id""",
        (run["id"],),
    ).fetchall()
    excluded_counts = connection.execute(
        "SELECT speech_act, COUNT(*) AS n FROM excluded_statements WHERE run_id=? GROUP BY speech_act ORDER BY speech_act",
        (run["id"],),
    ).fetchall()
    unknown_date = metrics["date_unknown"]
    status_total = sum(metrics["status_counts"].values())
    out: list[str] = [
        f"# Оценка прогнозов: {person['full_name']}",
        "",
        f"- Период корпуса: **{run['period_start']} — {run['period_end']}** включительно ({run['years']} лет).",
        f"- Дата среза результатов: **{run['as_of']}**.",
        f"- Внутренний профиль: `{run['person_id']}`; запуск: `{run['id']}`.",
        f"- Статус запуска: **{run['status']}**.",
        f"- Версия системы: `{run['code_version']}`.",
        "",
        "> Охват включает публичные материалы, найденные в подключенном поиске или переданные через импорт. Он не означает полноту всего интернета. Будущие, условные и неподтвержденные исходы не считаются ошибочными автоматически.",
        "",
        "## Состояние этапов",
        "",
        "| Этап | Статус | Причина незавершенности |",
        "|---|---|---|",
    ]
    for label, status, detail in _stage_rows(run):
        out.append(f"| {markdown_cell(label)} | {markdown_cell(status)} | {markdown_cell(detail)} |")
    out.extend(
        [
            "",
            "## Сводные показатели",
            "",
            "| Показатель | Значение |",
            "|---|---:|",
            f"| Найдено материалов | {metrics['source_total']} |",
            f"| Материалов с доступным текстом | {metrics['source_fetched']} / {metrics['source_total']} |",
            f"| Упоминаний прогнозов до дедупликации | {metrics['mentions']} |",
            f"| Атомарных прогнозных компонентов до дедупликации | {metrics['atomic_forecasts']} |",
            f"| Высказываний, сохранённых как не-прогнозы | {len(excluded_rows)} |",
            f"| Уникальных прогнозов | {metrics['unique_forecasts']} |",
            f"| Дата первого подтвержденного прогноза точная / приблизительная / неизвестная | {metrics['date_exact']} / {metrics['date_approximate']} / {unknown_date} уникальных прогнозов |",
            f"| Прогнозов без подтвержденной даты высказывания | {metrics['statement_date_unverified_count']} / {metrics['unique_forecasts']} |",
            f"| Оценено уникальных прогнозов | {metrics['evaluated']} / {metrics['unique_forecasts']} |",
            f"| Зрелых прогнозов (срок истёк или исход установлен; условие наступило/не требуется) | {metrics['mature_forecast_count']} |",
            f"| Успешно проверенных исходов с подтвержденной хронологией | {metrics['verified_outcome_count']} |",
            f"| Прогнозов с истёкшим сроком и неустановленным исходом | {metrics['expired_unresolved_outcome_count']} |",
            f"| \u041f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432, \u0441\u0435\u0439\u0447\u0430\u0441 \u043f\u043e\u043c\u0435\u0447\u0435\u043d\u043d\u044b\u0445 \u043a\u0430\u043a technical_error | {metrics['technical_verification_error_count']} |",
            f"| Зрелые исходы без подтвержденной хронологии | {metrics['temporal_unverified']} |",
        ]
    )
    if metrics["strict_success_rate"] is None:
        strict_value = f"\u043d/\u0434 ({metrics['strict_success_numerator']} / {metrics['strict_success_denominator']}; n=0)"
    else:
        interval = metrics["strict_wilson_95ci"]
        ci_text = f"; 95% Wilson \u0414\u0418 {interval[0]:.1%}\u2013{interval[1]:.1%}" if interval else ""
        strict_value = f"{metrics['strict_success_rate']:.1%} ({metrics['strict_success_numerator']} / {metrics['strict_success_denominator']}; n={metrics['strict_sample_size']}{ci_text})"
    if metrics["weighted_score"] is None:
        weighted_value = f"\u043d/\u0434 ({metrics['weighted_numerator']:g} / {metrics['weighted_denominator']}; n=0)"
    else:
        weighted_value = f"{metrics['weighted_score']:.1%} ({metrics['weighted_numerator']:g} / {metrics['weighted_denominator']}; n={metrics['weighted_sample_size']})"
    out.extend(
        [
            f"| \u0421\u0442\u0440\u043e\u0433\u0430\u044f \u0434\u043e\u043b\u044f \u0443\u0441\u043f\u0435\u0445\u0430 fulfilled / (fulfilled + not_fulfilled) | {strict_value} |",
            f"| \u041e\u0445\u0432\u0430\u0442 \u0441\u0442\u0440\u043e\u0433\u043e\u0439 \u043e\u0446\u0435\u043d\u043a\u043e\u0439 \u0441\u0440\u0435\u0434\u0438 \u0443\u043d\u0438\u043a\u0430\u043b\u044c\u043d\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 | {metrics['strict_coverage_numerator']} / {metrics['strict_coverage_denominator']} ({metrics['strict_coverage']:.1%}) |" if metrics["strict_coverage"] is not None else f"| \u041e\u0445\u0432\u0430\u0442 \u0441\u0442\u0440\u043e\u0433\u043e\u0439 \u043e\u0446\u0435\u043d\u043a\u043e\u0439 \u0441\u0440\u0435\u0434\u0438 \u0443\u043d\u0438\u043a\u0430\u043b\u044c\u043d\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 | {metrics['strict_coverage_numerator']} / 0 (\u043d/\u0434) |",
            f"| \u0427\u0430\u0441\u0442\u0438\u0447\u043d\u044b\u0435 \u0443\u0441\u043f\u0435\u0445\u0438 / \u0437\u0440\u0435\u043b\u044b\u0435 \u0438\u0441\u0445\u043e\u0434\u044b | {metrics['status_counts']['partially_fulfilled']} / {metrics['mature_n']} ({metrics['partial_success_rate']:.1%}) |" if metrics['partial_success_rate'] is not None else f"| \u0427\u0430\u0441\u0442\u0438\u0447\u043d\u044b\u0435 \u0443\u0441\u043f\u0435\u0445\u0438 / \u0437\u0440\u0435\u043b\u044b\u0435 \u0438\u0441\u0445\u043e\u0434\u044b | {metrics['status_counts']['partially_fulfilled']} / 0 (\u0434\u043e\u043b\u044f \u043d/\u0434) |",
            f"| \u0412\u0437\u0432\u0435\u0448\u0435\u043d\u043d\u044b\u0439 \u0431\u0430\u043b\u043b: {metrics['weighted_rule']} | {weighted_value} |",
            f"| \u041e\u0445\u0432\u0430\u0442 \u0432\u0437\u0432\u0435\u0448\u0435\u043d\u043d\u043e\u0439 \u043e\u0446\u0435\u043d\u043a\u043e\u0439 \u0441\u0440\u0435\u0434\u0438 \u0443\u043d\u0438\u043a\u0430\u043b\u044c\u043d\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 | {metrics['weighted_coverage_numerator']} / {metrics['weighted_coverage_denominator']} ({metrics['weighted_coverage']:.1%}) |" if metrics["weighted_coverage"] is not None else f"| \u041e\u0445\u0432\u0430\u0442 \u0432\u0437\u0432\u0435\u0448\u0435\u043d\u043d\u043e\u0439 \u043e\u0446\u0435\u043d\u043a\u043e\u0439 \u0441\u0440\u0435\u0434\u0438 \u0443\u043d\u0438\u043a\u0430\u043b\u044c\u043d\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 | {metrics['weighted_coverage_numerator']} / 0 (\u043d/\u0434) |",
            f"| \u041f\u0440\u043e\u0432\u0435\u0440\u043a\u0430 \u0441\u0440\u0435\u0434\u0438 \u0437\u0440\u0435\u043b\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 | {metrics['mature_coverage_numerator']} / {metrics['mature_coverage_denominator']} ({metrics['mature_coverage']:.1%}) |" if metrics["mature_coverage"] is not None else f"| \u041f\u0440\u043e\u0432\u0435\u0440\u043a\u0430 \u0441\u0440\u0435\u0434\u0438 \u0437\u0440\u0435\u043b\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 | {metrics['mature_coverage_numerator']} / 0 (\u043d/\u0434) |",
            f"| \u041c\u0435\u0434\u0438\u0430\u043d\u043d\u044b\u0439 \u0433\u043e\u0440\u0438\u0437\u043e\u043d \u0434\u043e \u0441\u0440\u043e\u043a\u0430 | {metrics['median_horizon_days']} \u0434\u043d\u0435\u0439 (n={metrics['horizon_n']}; \u0442\u043e\u043b\u044c\u043a\u043e \u0442\u043e\u0447\u043d\u044b\u0435 \u0434\u0430\u0442\u044b) |" if metrics['median_horizon_days'] is not None else "| \u041c\u0435\u0434\u0438\u0430\u043d\u043d\u044b\u0439 \u0433\u043e\u0440\u0438\u0437\u043e\u043d \u0434\u043e \u0441\u0440\u043e\u043a\u0430 | \u043d/\u0434 (\u043d\u0435\u0442 \u043f\u0430\u0440 \u0442\u043e\u0447\u043d\u044b\u0445 \u0434\u0430\u0442) |",
            "",
            "### \u041e\u0433\u0440\u0430\u043d\u0438\u0447\u0435\u043d\u0438\u044f \u0434\u043b\u044f \u0438\u043d\u0442\u0435\u0440\u043f\u0440\u0435\u0442\u0430\u0446\u0438\u0438",
            "",
        ]
    )
    if metrics["metric_warnings"]:
        for warning in metrics["metric_warnings"]:
            out.append(f"- **{warning['code']}**: {warning['message']}")
    else:
        out.append("- \u0421\u0443\u0449\u0435\u0441\u0442\u0432\u0435\u043d\u043d\u044b\u0445 \u043e\u0433\u0440\u0430\u043d\u0438\u0447\u0435\u043d\u0438\u0439 \u043f\u043e \u0440\u0430\u0437\u043c\u0435\u0440\u0443 \u0432\u044b\u0431\u043e\u0440\u043a\u0438 \u0438 \u0434\u0438\u0430\u0433\u043d\u043e\u0441\u0442\u0438\u043a\u0435 \u043f\u043e\u043a\u0440\u044b\u0442\u0438\u044f \u043d\u0435 \u0432\u044b\u044f\u0432\u043b\u0435\u043d\u043e.")
    out.extend([
        "",
        "### \u0420\u0430\u0441\u043f\u0440\u0435\u0434\u0435\u043b\u0435\u043d\u0438\u0435 \u0441\u0442\u0430\u0442\u0443\u0441\u043e\u0432",
        "",
        "| \u0421\u0442\u0430\u0442\u0443\u0441 | \u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e / \u0432\u0441\u0435 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u044b \u0441 \u043e\u0446\u0435\u043d\u043a\u043e\u0439 |",
        "|---|---:|",
    ])
    for status in ("fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "insufficient_evidence", "not_verifiable", "condition_not_met"):
        out.append(f"| {STATUS_LABELS[status]} (`{status}`) | {metrics['status_counts'][status]} / {status_total} |")
    unscored = max(0, metrics["unique_forecasts"] - metrics["evaluated"])
    out.append(f"| {STATUS_LABELS['unscored']} | {unscored} / {metrics['unique_forecasts']} |")
    out.extend(["", "### Материалы по типу", "", "| Тип материала | Текст доступен / найдено |", "|---|---:|"])
    if metrics["source_types"]:
        for row in metrics["source_types"]:
            out.append(f"| {markdown_cell(row['source_type'])} | {row['fetched'] or 0} / {row['n']} |")
    else:
        out.append("| Материалов пока нет | 0 / 0 |")
    coverage = metrics["source_coverage"]
    out.extend([
        "",
        "## Охват источников и риск смещения",
        "",
        f"- Источников в основном корпусе: **{coverage['normal_source_total']}**; отдельные запросы аудита полноты: **{coverage['audit_query_count']}**, совпадений источников: **{coverage['audit_source_matches']}**, только аудитом найдено: **{coverage['audit_only_source_count']}**. Материалы только из аудита полноты не извлекаются и не влияют на оценку.",
        "- Поисковые выдачи — это список потенциальных материалов. Короткие фрагменты поисковой выдачи не сохраняются как доказательства исхода.",
        "",
        "### Покрытие временных страт",
        "",
        "| Период поисковых запросов | Запросы | Успешные | Ошибки | Элементы выдачи | Источники |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in coverage["by_stratum"]:
        out.append(
            f"| {row['stratum']} | {row['queries']} | {row['successful_queries']} | {row['failed_queries']} | "
            f"{row['search_items_returned']} | {row['source_matches']} |"
        )
    if coverage["missing_strata"]:
        out.append("")
        out.append("Пробелы покрытия: " + ", ".join(coverage["missing_strata"]) + ".")
    out.extend(["", "### Типы и происхождение источников", "", "| Поле | Значение | Источников |", "|---|---|---:|"])
    for field, values in coverage["source_counts"].items():
        for value, count in values.items():
            out.append(f"| {field} | `{markdown_cell(value)}` | {count} |")
    if coverage["warnings"]:
        out.extend(["", "### Предупреждения о полноте выборки", ""])
        for warning in coverage["warnings"]:
            out.append(f"- **{warning['code']}**: {warning['message']}")
    else:
        out.extend(["", "Проверки не выявили явного перекоса покрытия по сохранённым метаданным."])
    if excluded_rows:
        out.extend(["", "### Исключённые речевые акты", "", "| Речевой акт | Количество |", "|---|---:|"])
        for row in excluded_counts:
            out.append(f"| `{row['speech_act']}` | {row['n']} |")
    distribution_headers = ["n", "fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "insufficient_evidence", "not_verifiable", "condition_not_met", "unscored"]
    for title, key, rows in (
        ("Уникальные прогнозы по теме", "topic", metrics["by_topic"]),
        ("Уникальные прогнозы по типу", "type", metrics["by_type"]),
        ("Исходы по горизонту", "horizon", metrics["by_horizon"]),
    ):
        out.extend(["", f"### {title}", "", "| " + " | ".join([key, *distribution_headers]) + " |", "|" + "---:|" * (len(distribution_headers) + 1)])
        if rows:
            for row in rows:
                out.append("| " + " | ".join([markdown_cell(row[key]), *[str(row.get(header, 0)) for header in distribution_headers]]) + " |")
        else:
            out.append("| нет данных | " + " | ".join("0" for _ in distribution_headers) + " |")
    out.extend(["", "## Прогнозы и основания", ""])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for forecast in forecasts:
        grouped[forecast["status"]].append(forecast)
    for status in ("fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "insufficient_evidence", "not_verifiable", "unscored", "condition_not_met"):
        group = grouped.get(status, [])
        out.extend([f"### {STATUS_LABELS[status]} — {len(group)}", ""])
        if not group:
            out.extend(["Нет записей.", ""])
            continue
        for item in group:
            out.append(f"#### {item['summary']}")
            out.append("")
            out.append(f"- Дата первого подтвержденного высказывания: **{item['first_date'] or 'неизвестна'}** (основание: {item['first_date_basis']}; точность: {item['first_precision']}).")
            out.append(f"- Тип речевого акта: `{item['speech_act'] or 'legacy_unclassified'}` (прогнозное утверждение).")
            if item["deadline"]:
                out.append(f"- Срок: **{item['deadline']}**.")
            out.append(f"- \u041d\u043e\u0440\u043c\u0430\u043b\u0438\u0437\u043e\u0432\u0430\u043d\u043d\u044b\u0439 \u0441\u0440\u043e\u043a: **{item['deadline_date'] or 'unknown'}**; \u0441\u0442\u0430\u0442\u0443\u0441 \u0441\u0440\u043e\u043a\u0430: **{item['deadline_status']}**.")
            if item["condition"]:
                out.append(f"- \u0423\u0441\u043b\u043e\u0432\u0438\u0435: {item['condition']} (\u0441\u043e\u0441\u0442\u043e\u044f\u043d\u0438\u0435: {item['condition_status']}; \u0437\u0440\u0435\u043b\u043e\u0441\u0442\u044c: {item['maturity_status']}).")
            if item["topic"]:
                out.append(f"- Тема: {item['topic']}.")
            for mention in item["mentions"]:
                title = mention["source_title"] or mention["url"]
                published = mention["published_at"] or "неизвестна"
                statement_date = mention["statement_date"] if float(mention["date_confidence"] or 0) >= 0.8 else "не подтверждена"
                out.append(
                    f"- Источник прогноза: {_markdown_link(title, mention['url'])}; место: {mention['locator'] or 'не указано'}; "
                    f"дата публикации источника: {published}; дата оригинального высказывания: {statement_date}."
                )
                out.append(f"  - Тип речевого акта: `{mention['speech_act'] or 'legacy_unclassified'}`.")
                if mention["transcript_source"]:
                    out.append(f"  - Опубликованный транскрипт: {_markdown_link('ссылка', mention['transcript_source'])}.")
                quote_type = mention.get("quote_type", "verbatim")
                if mention["quote"]:
                    quote_text = mention["quote"].replace(chr(10), " ")
                    if quote_type == "llm_paraphrase":
                        out.append(f"  - LLM-verified paraphrase (not a verbatim quote): {quote_text}")
                    elif quote_type == "llm_verified_verbatim":
                        out.append(f"  - LLM-identified wording (LLM marked verbatim; no CPU exact match): {quote_text}")
                    else:
                        out.append(f"  - Source quote: {quote_text}")
                    verification = mention.get("quote_verification")
                    if isinstance(verification, dict) and verification.get("rationale"):
                        out.append(f"  - LLM support check: {verification['rationale']}")
                if quote_type == "verbatim" and mention["parent_quote"] and mention["parent_quote"] != mention["quote"]:
                    out.append(f"  - Parent utterance: {mention['parent_quote'].replace(chr(10), ' ')}")
                if quote_type == "verbatim" and mention["parent_context"]:
                    out.append(f"  - Parent context: {mention['parent_context'].replace(chr(10), ' ')}")
                dependencies = json_value(mention["dependencies_json"], [])
                if dependencies:
                    rendered_dependencies = "; ".join(
                        f"{dependency.get('relation', 'related')} → {dependency.get('component_id', 'unknown')}"
                        for dependency in dependencies if isinstance(dependency, dict)
                    )
                    if rendered_dependencies:
                        out.append(f"  - Atomic dependency: {rendered_dependencies}.")
                if mention["date_evidence"]:
                    out.append(f"  - Доказательство датирования: `{mention['date_evidence']}`")
            if item["variant_relations"]:
                out.append("- Связанные версии того же события:")
                for relation in item["variant_relations"]:
                    if relation["variant_root"] == item["id"]:
                        label, related_summary = "Версия связана с исходным прогнозом", relation["original_summary"]
                    else:
                        label, related_summary = "Для прогноза сохранена изменённая версия", relation["variant_summary"]
                    out.append(f"  - {label}: {related_summary}. Причина различия: {relation['rationale']}")
            if item["verification_status"] == "technical_error":
                out.append(f"- Outcome verification stopped because of a technical error; this forecast is excluded from outcome metrics: {item['verification_error'] or 'error details were not saved'}")
            evaluation = item["evaluation"]
            if evaluation:
                out.append(f"- Статус модели: **{evaluation['status']}** на {evaluation['as_of']}. Обоснование: {evaluation['rationale']}")
                if item["evaluation_conflict"]:
                    out.append(f"- Противоречивые статусы повторных оценок: {', '.join(item['conflicting_statuses'])}. Сводный статус: **unclear**.")
                if evaluation["status"] in {"fulfilled", "partially_fulfilled", "not_fulfilled"}:
                    temporal_label = "подтверждена" if evaluation["temporal_status"] == "verified" else "не подтверждена; этот исход не входит в коэффициенты"
                    out.append(f"- Предварительный характер высказывания до исхода: {temporal_label}; дата исхода: {evaluation['outcome_date'] or 'не установлена'}.")
                if evaluation["confidence"] is not None:
                    out.append(f"- Уверенность модели: {float(evaluation['confidence']):.0%} (субъективная оценка модели).")
                overrides = connection.execute(
                    "SELECT * FROM override_history WHERE evaluation_id=? ORDER BY changed_at, id", (evaluation["id"],)
                ).fetchall()
                for override in overrides:
                    out.append(f"- Ручное изменение {override['previous_status']} → {override['new_status']} ({override['changed_at']}): {override['reason']}")
            else:
                out.append("- Оценка исхода не выполнена; этот прогноз не включен в метрики успеха.")
            if item["evidence"]:
                out.append("- Свидетельства результата:")
                for evidence in item["evidence"]:
                    label = evidence["title"] or evidence["url"]
                    published = f", опубликовано {evidence['published_at']}" if evidence["published_at"] else ""
                    out.append(f"  - {_markdown_link(label, evidence['url'])}{published} (тип: {evidence['source_kind']}): “{evidence['quote'].replace(chr(10), ' ')[:500]}”")
            elif evaluation:
                out.append("- Свидетельства результата: не сохранены.")
            out.append("")
    if excluded_rows:
        out.extend(["## Исключённые из прогнозной выборки фрагменты", ""])
        for row in excluded_rows:
            title = row["source_title"] or row["url"]
            out.append(f"### `{row['speech_act']}` — {row['summary'] or row['exclusion_reason']}")
            out.append("")
            out.append(f"- Источник: {_markdown_link(title, row['url'])}; публикация: {row['published_at'] or 'неизвестна'}; место: {row['locator']}.")
            extraction = json_value(row["extraction_json"], {})
            quote_type = str(extraction.get("quote_type") or "verbatim") if isinstance(extraction, dict) else "verbatim"
            quote_text = row["quote"].replace(chr(10), " ")
            if quote_type == "llm_paraphrase":
                out.append(f"- LLM-verified paraphrase (not a verbatim quote): {quote_text}")
            elif quote_type == "llm_verified_verbatim":
                out.append(f"- LLM-identified wording (LLM marked verbatim; no CPU exact match): {quote_text}")
            else:
                out.append(f"- Source quote: {quote_text}")
            verification = extraction.get("source_support_verification") if isinstance(extraction, dict) else None
            if isinstance(verification, dict) and verification.get("rationale"):
                out.append(f"- LLM presence check: {verification['rationale']}")
            if quote_type == "verbatim" and row["parent_quote"] != row["quote"]:
                out.append(f"- Parent utterance: {row['parent_quote'].replace(chr(10), ' ')}")
            if quote_type == "verbatim" and row["parent_context"]:
                out.append(f"- Parent context: {row['parent_context'].replace(chr(10), ' ')}")
            out.append(f"- Основание исключения: {row['exclusion_reason']} (атрибуция: `{row['attribution']}`).")
            out.append("")
    out.extend(["## Охват и ограничения", ""])
    out.append(f"- Обработано поисковых запросов/импортов: {len(logs)} записей журнала.")
    failures = [row for row in logs if row["status"] not in {"complete"}]
    out.append(f"- Запросов с ошибкой: {len(failures)}.")
    out.append(f"- Материалов, которые не удалось загрузить: {len(failed_sources)}.")
    if score_metrics and score_task_metrics and score_task_metrics["total"]:
        out.extend(
            [
                "",
                "### Очереди проверки исходов",
                "",
                f"- Поиск: {float(score_task_metrics['search_seconds'] or 0):.1f} с; загрузка: {float(score_task_metrics['fetch_seconds'] or 0):.1f} с; LLM: {float(score_task_metrics['llm_seconds'] or 0):.1f} с.",
                f"- Ожидание готового пакета для LLM: {float(score_metrics['llm_idle_seconds'] or 0):.1f} с; ожидание в очереди LLM: {float(score_task_metrics['llm_queue_wait_seconds'] or 0):.1f} с.",
                f"- Пиковая очередь I/O: поиск {score_metrics['search_queue_peak']}, загрузка {score_metrics['fetch_queue_peak']}; очередь готовых пакетов: {score_metrics['llm_queue_peak']}.",
                f"- \u041f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432 \u0441 \u043e\u0448\u0438\u0431\u043a\u0430\u043c\u0438: \u043f\u043e\u0438\u0441\u043a {score_task_metrics['search_partial'] or 0}, \u0437\u0430\u0433\u0440\u0443\u0437\u043a\u0430 {score_task_metrics['fetch_partial'] or 0}, LLM {score_task_metrics['llm_failed'] or 0}; \u0442\u0435\u0445\u043d\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u043e\u0448\u0438\u0431\u043e\u043a \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0438 {score_task_metrics['technical_errors'] or 0}.",
            ]
        )
    out.append("- Материал с датой только по году или месяцу включается в корпус, только если весь этот календарный интервал помещается в заданный период; так неизвестная часть даты не попадает за границу среза.")
    if unknown_date:
        out.append(f"- У {unknown_date} уникальных прогнозов дата первого подтвержденного высказывания неизвестна.")
    if failures:
        for row in failures[:20]:
            out.append(f"  - `{row['purpose']}` — {row['query']}: {row['error'] or row['status']}")
    if failed_sources:
        for source in failed_sources:
            out.append(f"  - {_markdown_link(source['title'] or source['url'], source['url'])}: {source['run_error'] or source['extraction_error'] or 'неизвестная причина'}")
    if metrics["by_year"]:
        out.extend(["", "### Найденные прогнозы по году высказывания", "", "| Год | Уникальных прогнозов (n) |", "|---:|---:|"])
        # Count canonical forecast IDs by the first known year within this run.
        for row in metrics["by_year"]:
            out.append(f"| {row['year']} | {row['n']} |")
    out.extend(["", "### Инвентарь найденных источников", "", "| Материал | Дата публикации | Дата высказывания | Тип | Этап | Ошибка/пробел |", "|---|---|---|---|---|---|"])
    if source_inventory:
        for source in source_inventory:
            title = source["title"] or source["url"]
            out.append(
                "| "
                + " | ".join(
                    [
                        markdown_cell(_markdown_link(title, source["url"])),
                        markdown_cell(source["published_at"] or "неизвестна"),
                        markdown_cell(source["spoken_at"] or "неизвестна"),
                        markdown_cell(source["source_type"]),
                        markdown_cell(source["run_source_status"]),
                        markdown_cell(source["run_error"] or source["extraction_error"] or ""),
                    ]
                )
                + " |"
            )
    else:
        out.append("| Источники не найдены | — | — | — | — | — |")
    out.extend(["", "---", "Числа рассчитаны кодом из сохраненных записей SQLite. Поисковая выдача и доступность источников ограничивают охват.", ""])
    return "\n".join(out)


def write_report(connection: sqlite3.Connection, run_id: str, config: AppConfig) -> Path:
    run = get_run(connection, run_id)
    forecasts = _run_forecasts(connection, run_id)
    person = connection.execute("SELECT full_name FROM people WHERE id=?", (run["person_id"],)).fetchone()
    report_dir = config.path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{safe_slug(person['full_name'])}_{run['id'][:8]}_{run['years']}y_{run['as_of']}.md"
    path = report_dir / filename
    try:
        path.write_text(_render(connection, run, forecasts), encoding="utf-8")
        mark_stage(connection, run_id, "report", "complete")
        finish_run(connection, run_id)
        run = get_run(connection, run_id)
        forecasts = _run_forecasts(connection, run_id)
        path.write_text(_render(connection, run, forecasts), encoding="utf-8")
        if run["status"] == "complete":
            (report_dir / "latest.md").write_text(_render(connection, run, forecasts), encoding="utf-8")
        return path
    except OSError as exc:
        mark_stage(connection, run_id, "report", "failed", str(exc))
        raise
