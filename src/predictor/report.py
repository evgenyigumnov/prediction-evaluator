"""Reproducible Markdown reporting with counts, denominators, and citations."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import AppConfig
from .db import finish_run, get_run, json_value, mark_stage
from .normalize import markdown_cell, safe_slug
from .scoring import effective_status, metrics_for_run


STATUS_LABELS = {
    "fulfilled": "Сбылся",
    "partially_fulfilled": "Сбылся частично",
    "not_fulfilled": "Не сбылся",
    "pending": "Срок не наступил / прогноз открыт",
    "unclear": "Неясно",
    "not_verifiable": "Непроверяемо",
    "unscored": "Оценка не выполнена",
}


def _markdown_link(label: str, url: str) -> str:
    label = label.replace("[", "\\[").replace("]", "\\]")
    url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    return f"[{label}]({url})"


def _run_forecasts(connection: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    roots = connection.execute(
        """SELECT DISTINCT f.id, f.canonical_summary, f.subject, f.topic, f.expected_outcome, f.condition,
           f.deadline FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id
           JOIN forecast_mentions m ON m.id=fm.mention_id WHERE f.id=f.canonical_id AND m.run_id=?
           ORDER BY f.id""",
        (run_id,),
    ).fetchall()
    result: list[dict[str, Any]] = []
    for forecast in roots:
        mentions = connection.execute(
            """SELECT m.*, s.url, s.title AS source_title, s.author AS source_author,
               s.published_at, s.published_precision, s.spoken_at, s.spoken_precision
               , s.transcript_source
               FROM forecast_members fm JOIN forecast_mentions m ON m.id=fm.mention_id
               JOIN sources s ON s.id=m.source_id WHERE fm.forecast_id=? AND m.run_id=?
               ORDER BY COALESCE(m.forecast_date, s.spoken_at, s.published_at), m.created_at""",
            (forecast["id"], run_id),
        ).fetchall()
        if not mentions:
            continue
        first = next((row for row in mentions if row["forecast_date"] or row["spoken_at"] or row["published_at"]), mentions[0])
        first_date = first["forecast_date"] or first["spoken_at"] or first["published_at"]
        precision = first["date_precision"] if first["forecast_date"] else first["spoken_precision"] if first["spoken_at"] else first["published_precision"]
        if first["forecast_date"]:
            first_date_basis = "дата высказывания из текста"
        elif first["spoken_at"]:
            first_date_basis = "дата высказывания/записи"
        elif first["published_at"]:
            first_date_basis = "дата публикации источника"
        else:
            first_date_basis = "неизвестна"
        evaluation = connection.execute(
            """SELECT e.* FROM evaluations e JOIN forecasts evaluated ON evaluated.id=e.forecast_id
               WHERE e.run_id=? AND evaluated.canonical_id=? ORDER BY e.created_at DESC, e.id DESC LIMIT 1""",
            (run_id, forecast["id"]),
        ).fetchone()
        evidence_rows = []
        if evaluation:
            evidence_rows = connection.execute(
                """SELECT DISTINCT evidence.* FROM evidence LEFT JOIN evaluation_evidence ee ON ee.evidence_id=evidence.id
                   WHERE ee.evaluation_id=? OR evidence.evaluation_id=? ORDER BY evidence.published_at, evidence.url""",
                (evaluation["id"], evaluation["id"]),
            ).fetchall()
        result.append(
            {
                "id": forecast["id"],
                "summary": forecast["canonical_summary"],
                "subject": forecast["subject"],
                "topic": forecast["topic"],
                "expected_outcome": forecast["expected_outcome"],
                "condition": forecast["condition"],
                "deadline": forecast["deadline"],
                "mentions": mentions,
                "first_date": first_date,
                "first_precision": precision or "unknown",
                "first_date_basis": first_date_basis,
                "evaluation": evaluation,
                "status": effective_status(connection, evaluation) if evaluation else "unscored",
                "evidence": evidence_rows,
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
           SUM(CASE WHEN llm_status='failed' THEN 1 ELSE 0 END) AS llm_failed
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
            f"| Уникальных прогнозов | {metrics['unique_forecasts']} |",
            f"| Дата первого подтвержденного прогноза точная / приблизительная / неизвестная | {metrics['date_exact']} / {metrics['date_approximate']} / {unknown_date} уникальных прогнозов |",
            f"| Оценено уникальных прогнозов | {metrics['evaluated']} / {metrics['unique_forecasts']} |",
            f"| Зрелые проверяемые исходы | {metrics['mature_n']} |",
        ]
    )
    if metrics["strict_success_rate"] is None:
        strict_value = f"н/д ({metrics['strict_success_numerator']} / {metrics['strict_success_denominator']}, знаменатель равен 0)"
    else:
        strict_value = f"{metrics['strict_success_rate']:.1%} ({metrics['strict_success_numerator']} / {metrics['strict_success_denominator']})"
    if metrics["weighted_score"] is None:
        weighted_value = "н/д (зрелых исходов нет)"
    else:
        weighted_value = f"{metrics['weighted_score']:.1%} ({metrics['mature_n']} зрелых исхода)"
    out.extend(
        [
            f"| Строгая доля успеха fulfilled / (fulfilled + not_fulfilled) | {strict_value} |",
            f"| Частичные успехи / зрелые исходы | {metrics['status_counts']['partially_fulfilled']} / {metrics['mature_n']} ({metrics['partial_success_rate']:.1%}) |" if metrics["partial_success_rate"] is not None else f"| Частичные успехи / зрелые исходы | {metrics['status_counts']['partially_fulfilled']} / 0 (доля н/д) |",
            f"| Взвешенный балл: {metrics['weighted_rule']} | {weighted_value} |",
            f"| Медианный горизонт до срока | {metrics['median_horizon_days']} дней (n={metrics['horizon_n']}; только точные даты) |" if metrics["median_horizon_days"] is not None else "| Медианный горизонт до срока | н/д (нет пар точных дат) |",
            "",
            "### Распределение статусов",
            "",
            "| Статус | Количество / все прогнозы с оценкой |",
            "|---|---:|",
        ]
    )
    for status in ("fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "not_verifiable"):
        out.append(f"| {STATUS_LABELS[status]} (`{status}`) | {metrics['status_counts'][status]} / {status_total} |")
    unscored = max(0, metrics["unique_forecasts"] - metrics["evaluated"])
    out.append(f"| {STATUS_LABELS['unscored']} | {unscored} / {metrics['unique_forecasts']} |")
    out.extend(["", "### Материалы по типу", "", "| Тип материала | Текст доступен / найдено |", "|---|---:|"])
    if metrics["source_types"]:
        for row in metrics["source_types"]:
            out.append(f"| {markdown_cell(row['source_type'])} | {row['fetched'] or 0} / {row['n']} |")
    else:
        out.append("| Материалов пока нет | 0 / 0 |")
    distribution_headers = ["n", "fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "not_verifiable", "unscored"]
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
    for status in ("fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "not_verifiable", "unscored"):
        group = grouped.get(status, [])
        out.extend([f"### {STATUS_LABELS[status]} — {len(group)}", ""])
        if not group:
            out.extend(["Нет записей.", ""])
            continue
        for item in group:
            out.append(f"#### {item['summary']}")
            out.append("")
            out.append(f"- Дата первого подтвержденного высказывания: **{item['first_date'] or 'неизвестна'}** (основание: {item['first_date_basis']}; точность: {item['first_precision']}).")
            if item["deadline"]:
                out.append(f"- Срок: **{item['deadline']}**.")
            if item["condition"]:
                out.append(f"- Условие: {item['condition']}")
            if item["topic"]:
                out.append(f"- Тема: {item['topic']}.")
            for mention in item["mentions"]:
                title = mention["source_title"] or mention["url"]
                out.append(f"- Источник прогноза: {_markdown_link(title, mention['url'])}; место: {mention['locator'] or 'не указано'}.")
                if mention["transcript_source"]:
                    out.append(f"  - Опубликованный транскрипт: {_markdown_link('ссылка', mention['transcript_source'])}.")
                if mention["quote"]:
                    out.append(f"  - Цитата: “{mention['quote'].replace(chr(10), ' ')}”")
            evaluation = item["evaluation"]
            if evaluation:
                out.append(f"- Статус модели: **{evaluation['status']}** на {evaluation['as_of']}. Обоснование: {evaluation['rationale']}")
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
                f"- Прогнозов с ошибками: поиск {score_task_metrics['search_partial'] or 0}, загрузка {score_task_metrics['fetch_partial'] or 0}, LLM {score_task_metrics['llm_failed'] or 0}.",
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
