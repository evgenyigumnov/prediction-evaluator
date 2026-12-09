"""Command line interface for the prediction evaluation pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import date

from . import __version__
from .config import AppConfig, load_config
from .db import connect, create_or_resume_run, ensure_person, get_run, initialize, reset_stages, set_person_death_date
from .dedup import deduplicate_stage
from .discovery import build_adapter
from .llm import OpenAICompatibleClient
from .pipeline import (
    StreamingExtractor, StageIncomplete, discover_stage, extract_stage, ingest_stage, redate_stage,
    youtube_discovery_needed,
)
from .report import write_report
from .scoring import import_evidence_file, override_status, refresh_date_dependent_evaluations, score_stage


def _date_arg(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use YYYY-MM-DD") from exc


def _add_common(parser: argparse.ArgumentParser, *, run: bool = True, person: bool = True) -> None:
    parser.add_argument("--config", help="YAML configuration file (default: config.yaml or PREDICTOR_CONFIG)")
    if run:
        parser.add_argument("--run-id", help="Continue a specific run")
    if person:
        parser.add_argument("--person", help="Full name of the person being evaluated")
        parser.add_argument("--years", type=int, help="Inclusive calendar-year lookback period")
        parser.add_argument("--as-of", type=_date_arg, default=date.today().isoformat(), help="End date for the evaluation (default: today)")
        parser.add_argument("--aliases", default="", help="Optional alternate names separated by semicolons")
        parser.add_argument("--death-date", type=_date_arg, help="Known date of death (YYYY-MM-DD), used only to validate statement dates")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="predictor", description="Collect and evaluate public forecasts with evidence.")
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate = sub.add_parser("evaluate", help="Run all available stages and write a Markdown report")
    _add_common(evaluate)
    evaluate.add_argument("--import-file", help="JSONL/CSV file of discovered source URLs")
    evaluate.add_argument("--evidence-file", help="JSONL/CSV file of result evidence, imported before scoring")
    evaluate.add_argument("--refresh", action="store_true", help="Create a new run instead of resuming a matching run")

    discover = sub.add_parser("discover", help="Search for sources and/or import search results")
    _add_common(discover)
    discover.add_argument("--import-file", help="JSONL/CSV file of discovered source URLs")

    import_urls = sub.add_parser("import-urls", help="Import found URLs into a run")
    _add_common(import_urls)
    import_urls.add_argument("--file", required=True, help="JSONL/CSV search results")

    ingest = sub.add_parser("ingest", help="Fetch public source pages and extract readable text")
    _add_common(ingest)

    extract = sub.add_parser("extract", help="Extract attributed forecasts from source texts")
    _add_common(extract)

    deduplicate = sub.add_parser("deduplicate", help="Group repeated forecast mentions")
    _add_common(deduplicate)

    score = sub.add_parser("score", help="Search outcome evidence and evaluate forecasts")
    _add_common(score)
    score.add_argument("--evidence-file", help="JSONL/CSV evidence with forecast_id, url, and quote")

    import_evidence = sub.add_parser("import-evidence", help="Import evidence excerpts for forecasts")
    _add_common(import_evidence)
    import_evidence.add_argument("--file", required=True, help="JSONL/CSV evidence records")
    import_evidence.add_argument("--forecast-id", help="Apply this forecast ID to each imported row")

    report = sub.add_parser("report", help="Build or rebuild the Markdown report")
    _add_common(report)

    redate = sub.add_parser("redate", help="Revalidate forecast dates from saved extraction and source text, then rebuild the full report")
    _add_common(redate, run=False, person=False)
    redate.add_argument("--run-id", required=True, help="Run whose dates should be recalculated")

    forecasts = sub.add_parser("forecasts", help="List canonical forecast IDs for evidence research")
    _add_common(forecasts)

    doctor = sub.add_parser("doctor", help="Check local setup and configured service reachability")
    _add_common(doctor, run=False, person=False)
    doctor.add_argument("--skip-network", action="store_true", help="Skip the model endpoint check")

    override = sub.add_parser("override", help="Record a manual evaluation status override")
    _add_common(override, run=False, person=False)
    override.add_argument("--evaluation-id", required=True)
    override.add_argument("--status", required=True, choices=["fulfilled", "partially_fulfilled", "not_fulfilled", "pending", "unclear", "not_verifiable", "insufficient_evidence"])
    override.add_argument("--reason", required=True)
    return parser


def _open(config: AppConfig):
    connection = connect(config.path("database"))
    initialize(connection)
    return connection


def _resolve_run(args: argparse.Namespace, connection):
    if getattr(args, "run_id", None):
        run = get_run(connection, args.run_id)
        if getattr(args, "death_date", None):
            set_person_death_date(connection, run["person_id"], args.death_date)
        return run
    if not getattr(args, "person", None) or not getattr(args, "years", None):
        raise ValueError("Supply --run-id or both --person and --years")
    aliases = [item.strip() for item in args.aliases.split(";") if item.strip()]
    person = ensure_person(connection, args.person, aliases, getattr(args, "death_date", None))
    run, _ = create_or_resume_run(
        connection,
        person,
        args.years,
        args.as_of,
        __version__,
        refresh=bool(getattr(args, "refresh", False)),
    )
    return run


def _doctor(config: AppConfig, skip_network: bool) -> int:
    connection = _open(config)
    connection.close()
    print(f"Python package: predictor {__version__}")
    print(f"Configuration: {config.config_file or 'defaults (no config.yaml found)'}")
    print(f"SQLite database: {config.path('database')}")
    print(f"LLM: {'configured' if config.llm_configured else 'not configured'}")
    search_status = "built-in public provider fallbacks available"
    settings = config.section("search")
    brave_env = str(settings.get("braveApiKeyEnv") or "BRAVE_SEARCH_API_KEY")
    if config.search_configured and os.environ.get(brave_env):
        search_status = f"Brave Search API enabled via {brave_env}; public providers remain as fallbacks"
    if settings.get("endpoint"):
        search_status += "; custom JSON endpoint enabled"
    print(f"Search: {search_status}")
    if not config.llm_configured:
        print("LLM readiness: configure llm.baseUrl and llm.model before extraction/scoring")
        return 1
    llm_settings = config.section("llm")
    if str(llm_settings.get("auth", "none")).lower() != "none" and not config.secret("llm"):
        print(f"LLM authentication: environment variable {llm_settings.get('apiKeyEnv')} is empty")
        return 1
    if skip_network:
        return 0
    if config.llm_configured:
        ok, detail = OpenAICompatibleClient(config).check()
        print(f"LLM endpoint: {detail}")
        return 0 if ok else 1
    print("LLM endpoint: not checked because no endpoint/model is configured")
    return 0


def _print_report(connection, run_id: str, config: AppConfig) -> None:
    path = write_report(connection, run_id, config)
    run = get_run(connection, run_id)
    print(f"Run: {run_id} ({run['status']})")
    print(f"Report: {path}")


def _run_all(args: argparse.Namespace, config: AppConfig, connection, run) -> int:
    run_id = run["id"]
    adapter = build_adapter(config)
    client = OpenAICompatibleClient(config)
    incomplete = False
    streaming_extraction_done = False
    stages = [
        ("discover", lambda current: discover_stage(connection, current, config, adapter, args.import_file)),
        ("ingest", lambda current: ingest_stage(connection, current, config)),
        ("extract", lambda current: extract_stage(connection, current, config, client)),
        ("deduplicate", lambda current: deduplicate_stage(connection, current, client)),
        ("score", lambda current: score_stage(connection, current, config, adapter, client, args.evidence_file)),
    ]
    for name, action in stages:
        current = get_run(connection, run_id)
        skip_complete = current[f"{name}_status"] == "complete"
        if skip_complete and name == "discover" and args.import_file:
            skip_complete = False
        if skip_complete and name == "discover" and youtube_discovery_needed(connection, current):
            skip_complete = False
        if skip_complete:
            continue
        printed_result = False
        try:
            if name == "ingest":
                extractor = None
                on_fetched = None
                on_progress = None
                if client.configured and current["extract_status"] != "complete":
                    extractor = StreamingExtractor(connection, current, config, client)
                    on_fetched = extractor.kick
                    on_progress = extractor.poll
                try:
                    result = ingest_stage(
                        connection, current, config,
                        on_fetched=on_fetched, on_progress=on_progress,
                    )
                except Exception:
                    if extractor:
                        extractor.finish()
                        streaming_extraction_done = True
                    raise
                if extractor:
                    print(f"{name}: {result}")
                    printed_result = True
                    extraction_result = extractor.finish()
                    streaming_extraction_done = True
                    print(f"extract: {extraction_result}")
            else:
                if name == "extract" and streaming_extraction_done:
                    continue
                result = action(current)
            if not printed_result:
                print(f"{name}: {result}")
        except StageIncomplete as exc:
            print(f"{name}: incomplete — {exc}", file=sys.stderr)
            incomplete = True
            break
        except Exception as exc:
            from .db import mark_stage

            mark_stage(connection, run_id, name, "failed", str(exc))
            print(f"{name}: failed — {exc}", file=sys.stderr)
            incomplete = True
            break
    _print_report(connection, run_id, config)
    final_run = get_run(connection, run_id)
    if final_run["status"] != "complete":
        incomplete = True
    return 2 if incomplete else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_config(getattr(args, "config", None))
        if args.command == "doctor":
            return _doctor(config, args.skip_network)
        connection = _open(config)
        try:
            if args.command == "override":
                evaluation = connection.execute("SELECT run_id FROM evaluations WHERE id=?", (args.evaluation_id,)).fetchone()
                override_status(connection, args.evaluation_id, args.status, args.reason)
                print(f"Recorded status override for evaluation {args.evaluation_id}: {args.status}")
                if evaluation:
                    path = write_report(connection, evaluation["run_id"], config)
                    print(f"Updated report: {path}")
                return 0
            run = _resolve_run(args, connection)
            if args.command == "evaluate":
                return _run_all(args, config, connection, run)
            if args.command == "redate":
                changed, verified = redate_stage(connection, run)
                evaluations_changed = refresh_date_dependent_evaluations(connection, run["id"])
                path = write_report(connection, run["id"], config)
                print(f"Revalidated dates for {changed} mention(s); {verified} mention(s) now have a confirmed statement date.")
                print(f"Updated date-dependent evaluations: {evaluations_changed}")
                print(f"Run: {run['id']} ({get_run(connection, run['id'])['status']})")
                print(f"Full report: {path}")
                return 0
            adapter = build_adapter(config)
            client = OpenAICompatibleClient(config)
            if args.command == "discover":
                count = discover_stage(connection, run, config, adapter, args.import_file)
                print(f"Attached {count} source(s) to run {run['id']}")
            elif args.command == "import-urls":
                count = discover_stage(connection, run, config, None, args.file)
                print(f"Imported {count} source(s) to run {run['id']}")
            elif args.command == "ingest":
                print(f"Ingest result (fetched, failed): {ingest_stage(connection, run, config)}")
            elif args.command == "extract":
                print(f"Extraction result (mentions, failed sources): {extract_stage(connection, run, config, client)}")
            elif args.command == "deduplicate":
                print(f"Deduplication result (unique forecasts, merged pairs): {deduplicate_stage(connection, run, client)}")
            elif args.command == "score":
                print(f"Scoring result (created evaluations, errors): {score_stage(connection, run, config, adapter, client, args.evidence_file)}")
            elif args.command == "import-evidence":
                count = import_evidence_file(connection, run, args.file, args.forecast_id)
                reset_stages(connection, run["id"], ["score", "report"], "new evidence imported")
                print(f"Imported {count} evidence record(s) for run {run['id']}")
            elif args.command == "report":
                _print_report(connection, run["id"], config)
            elif args.command == "forecasts":
                rows = connection.execute(
                    """SELECT DISTINCT f.id, f.canonical_summary, f.deadline FROM forecasts f
                       JOIN forecast_members fm ON fm.forecast_id=f.id
                       JOIN forecast_mentions m ON m.id=fm.mention_id
                       WHERE f.id=f.canonical_id AND m.run_id=? ORDER BY f.id""",
                    (run["id"],),
                ).fetchall()
                for row in rows:
                    summary = " ".join(row["canonical_summary"].split())
                    print(f"{row['id']}\t{row['deadline'] or 'no stated deadline'}\t{summary}")
            return 0
        finally:
            connection.close()
    except StageIncomplete as exc:
        print(f"Incomplete: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, RuntimeError, OSError, sqlite3.Error, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
