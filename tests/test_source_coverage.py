from __future__ import annotations

import sqlite3
import unittest
import json
from datetime import datetime, timezone
from unittest.mock import patch

from predictor.config import AppConfig
from predictor.coverage import source_coverage_for_run
from predictor.db import attach_source, create_or_resume_run, ensure_person, initialize, log_search, save_source
from predictor.discovery import (
    DISCOVERY_GENRES,
    MAX_DISCOVERY_QUERY_CHARS,
    MAX_URLENCODED_DISCOVERY_QUERY_CHARS,
    SearchResult,
    make_completeness_audit_queries,
    make_discovery_query_plans,
    period_strata,
    urlencoded_query_length,
)
from predictor.llm import LLMResponse
from predictor.pipeline import StageIncomplete, _extract_source_worker, discover_stage, extract_stage


class AllowSourceTriageClient:
    configured = True
    model = "source-coverage-triage-test"

    def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
        candidates = json.loads(request_text)["candidates"]
        value = {"decisions": [
            {"index": candidate["index"], "decision": "download", "reason": "Kept for the discovery fixture."}
            for candidate in candidates
        ]}
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class SourceCoverageTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        self.person = ensure_person(
            self.connection, "Владимир Жириновский", ["Жириновский", "Vladimir Zhirinovsky"], "2022-04-06"
        )
        self.run, _ = create_or_resume_run(
            self.connection, self.person, 20, "2010-01-01", "source-coverage-test"
        )
        self.addCleanup(self.connection.close)

    def test_period_strata_are_inclusive_and_balanced(self):
        self.assertEqual(period_strata("1991-05-01", "2021-12-31"), [
            (1991, 1995), (1996, 2000), (2001, 2005), (2006, 2010),
            (2011, 2015), (2016, 2020), (2021, 2021),
        ])
        with self.assertRaisesRegex(ValueError, "must not precede"):
            period_strata("2021-01-01", "2020-12-31")

    def test_initial_queries_are_neutral_stratified_and_cover_source_genres(self):
        plans = make_discovery_query_plans(
            "Владимир Жириновский", ["Жириновский", "Vladimir Zhirinovsky"], "1991-01-01", "2010-12-31", 32,
        )
        self.assertEqual(len(plans), 18)  # 16 period/genre plans plus two direct person queries
        self.assertEqual({plan.period_stratum for plan in plans if plan.period_stratum is not None}, {
            "1991-1995", "1996-2000", "2001-2005", "2006-2010",
        })
        self.assertEqual({plan.genre for plan in plans}, {
            *(genre for genre, _ in DISCOVERY_GENRES), "direct_forecast", "direct_interview",
        })
        self.assertTrue(all(plan.purpose == "discovery" for plan in plans))
        self.assertTrue(all(len(plan.query) <= MAX_DISCOVERY_QUERY_CHARS for plan in plans))
        self.assertTrue(all(
            urlencoded_query_length(plan.query) <= MAX_URLENCODED_DISCOVERY_QUERY_CHARS
            for plan in plans
        ))
        combined = " ".join(plan.query.lower() for plan in plans)
        self.assertIn('"жириновский"', combined)
        self.assertIn("vladimir", combined)
        for outcome_term in ("сбыл", "ошибоч", "failed prediction", "did not come true"):
            self.assertNotIn(outcome_term, combined)
        self.assertIn("интервью", combined)
        self.assertIn("стенограмма", combined)
        self.assertIn("архив", combined)
        alias_queries = {plan.query for plan in plans}
        self.assertTrue(any('"Vladimir Zhirinovsky"' in query for query in alias_queries))
        self.assertTrue(any('"Жириновский"' in query for query in alias_queries))

    def test_reduced_query_budget_rotates_genres_and_keeps_strata_even(self):
        plans = make_discovery_query_plans(
            "Expert", [], "1991-01-01", "2010-12-31", 4,
        )
        period_plans = [plan for plan in plans if plan.period_stratum is not None]
        direct_plans = [plan for plan in plans if plan.period_stratum is None]
        self.assertEqual([plan.period_stratum for plan in period_plans], [
            "1991-1995", "1996-2000", "2001-2005", "2006-2010",
        ])
        self.assertEqual(len({plan.genre for plan in period_plans}), 4)
        self.assertEqual([plan.genre for plan in direct_plans], ["direct_forecast", "direct_interview"])
        sparse = make_discovery_query_plans("Expert", [], "1981-01-01", "2021-12-31", 3)
        self.assertEqual([plan.period_stratum for plan in sparse if plan.period_stratum is not None], [
            "1981-1985", "2001-2005", "2021-2021",
        ])

    def test_completeness_queries_are_separately_marked(self):
        plans = make_completeness_audit_queries(
            "Expert", [], "1991-01-01", "2010-12-31", 2,
        )
        self.assertEqual(len(plans), 2)
        self.assertTrue(all(plan.purpose == "completeness_audit" for plan in plans))
        self.assertTrue(all(plan.genre == "completeness_audit" for plan in plans))
        self.assertTrue(all(len(plan.query) <= MAX_DISCOVERY_QUERY_CHARS for plan in plans))
        self.assertTrue(all(
            urlencoded_query_length(plan.query) <= MAX_URLENCODED_DISCOVERY_QUERY_CHARS
            for plan in plans
        ))
        self.assertTrue(any("ошибочный прогноз" in plan.query for plan in plans))
        self.assertTrue(any("не сбылось" in plan.query for plan in plans))

    def test_old_source_migration_defaults_new_provenance_fields_to_unknown(self):
        legacy = sqlite3.connect(":memory:")
        legacy.row_factory = sqlite3.Row
        legacy.execute("CREATE TABLE people(id TEXT PRIMARY KEY)")
        legacy.execute("""CREATE TABLE sources(
            id TEXT PRIMARY KEY, person_id TEXT NOT NULL, canonical_url TEXT NOT NULL, url TEXT NOT NULL,
            title TEXT, author TEXT, source_type TEXT NOT NULL DEFAULT 'web', published_at TEXT,
            published_precision TEXT NOT NULL DEFAULT 'unknown', spoken_at TEXT,
            spoken_precision TEXT NOT NULL DEFAULT 'unknown', fetched_at TEXT, language TEXT,
            text_hash TEXT, text_path TEXT, transcript_source TEXT, attribution TEXT NOT NULL DEFAULT 'unclear',
            attribution_confidence REAL, fetch_status TEXT NOT NULL DEFAULT 'pending', extraction_error TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(person_id, canonical_url))""")
        legacy.execute("INSERT INTO people VALUES ('p')")
        legacy.execute(
            """INSERT INTO sources(id,person_id,canonical_url,url,title,source_type,published_at,created_at,updated_at)
               VALUES ('s','p','https://archive.example/item','https://archive.example/item','Archive copy','web','2026-05-02','t','t')"""
        )
        initialize(legacy)
        row = legacy.execute("SELECT * FROM sources WHERE id='s'").fetchone()
        self.assertEqual(row["url"], "https://archive.example/item")
        self.assertEqual(row["published_at"], "2026-05-02")
        self.assertEqual(row["title"], "Archive copy")
        self.assertEqual(row["source_genre"], "unknown")
        self.assertEqual(row["source_role"], "unknown")
        self.assertEqual(row["authorship_status"], "unknown")
        legacy.close()

    def test_source_metadata_is_preserved_when_later_search_has_unknown_values(self):
        source = save_source(self.connection, self.person["id"], "https://archive.example/interview", {
            "title": "Archival interview", "published_at": "2026-05-02", "source_type": "video",
            "source_genre": "interview", "source_role": "primary", "authorship_status": "confirmed",
            "author": "Archive editor",
        })
        updated = save_source(self.connection, self.person["id"], "https://archive.example/interview", {
            "title": "", "source_genre": "unknown", "source_role": "unknown",
            "authorship_status": "unknown",
        })
        self.assertEqual(updated["id"], source["id"])
        self.assertEqual(updated["published_at"], "2026-05-02")
        self.assertEqual(updated["source_type"], "video")
        self.assertEqual(updated["source_genre"], "interview")
        self.assertEqual(updated["source_role"], "primary")
        self.assertEqual(updated["authorship_status"], "confirmed")

    def test_coverage_report_exposes_empty_periods_unknown_roles_and_bias_warnings(self):
        source = save_source(self.connection, self.person["id"], "https://archive.example/a", {
            "published_at": "2026-05-02", "source_type": "video",
        })
        attach_source(self.connection, self.run["id"], source["id"], "query", "snippet",
                      discovery_purpose="discovery", period_stratum="1990-1994", discovery_genre="archive")
        log_search(self.connection, self.run["id"], "query", "test", "discovery", 1, "complete",
                   period_stratum="1990-1994", query_genre="archive")
        coverage = source_coverage_for_run(self.connection, self.run["id"])
        self.assertIn("1995-1999", coverage["missing_strata"])
        self.assertEqual(coverage["source_counts"]["source_role"], {"unknown": 1})
        codes = {warning["code"] for warning in coverage["warnings"]}
        self.assertIn("period_coverage_gaps", codes)
        self.assertIn("unknown_source_role_dominance", codes)
        self.assertIn("source_genre_query_gaps", codes)

    def test_discovery_preserves_post_window_publication_and_audit_is_excluded(self):
        class Adapter:
            provider = "test"

            def search(self, query: str):
                is_audit = "ошибочный прогноз" in query
                return [SearchResult(
                    url=("https://archive.example/audit.mp4" if is_audit else "https://archive.example/primary.mp4"),
                    title="Archive result", published_at="2026-05-02", published_precision="day",
                    source_genre="unknown",
                )]

        config = AppConfig(values={"pipeline": {
            "maxSearchQueries": 5,
            "includeCompletenessAudit": True,
            "maxCompletenessAuditQueries": 1,
            "discoveryWorkers": 1,
        }})
        with (
            patch("predictor.pipeline.OpenAICompatibleClient", return_value=AllowSourceTriageClient()),
            patch("predictor.pipeline.search_youtube_videos", return_value=([], {}, {})),
        ):
            count = discover_stage(self.connection, self.run, config, Adapter())
        self.assertEqual(count, 2)
        sources = self.connection.execute(
            """SELECT s.url,s.published_at,s.source_type,rs.discovery_purpose
               FROM run_sources rs JOIN sources s ON s.id=rs.source_id ORDER BY s.url"""
        ).fetchall()
        self.assertEqual([row["discovery_purpose"] for row in sources], ["completeness_audit", "discovery"])
        self.assertTrue(all(row["published_at"] == "2026-05-02" for row in sources))
        self.assertTrue(all(row["source_type"] == "video" for row in sources))
        purposes = {row[0] for row in self.connection.execute(
            "SELECT DISTINCT purpose FROM search_log WHERE run_id=?", (self.run["id"],)
        )}
        self.assertEqual(purposes, {"discovery", "completeness_audit"})
        self.assertEqual(self.connection.execute(
            "SELECT COUNT(*) FROM source_discovery_matches WHERE run_id=? AND purpose='completeness_audit'",
            (self.run["id"],),
        ).fetchone()[0], 1)

        class EmptyExtractionClient:
            model = "archive-test"
            settings = {}

            def ask_json(self, _prompt, _request, validator=None, **_kwargs):
                value = {"forecasts": [], "excluded_statements": []}
                if validator:
                    validator(value)
                return LLMResponse(value=value, raw=json.dumps(value), model=self.model)

        archive = self.connection.execute(
            "SELECT * FROM sources WHERE url LIKE '%primary.mp4'"
        ).fetchone()
        result = _extract_source_worker(
            {**dict(archive), "text_content": "An archival record.", "extractor": "test"},
            self.person["full_name"], self.run["period_start"], self.run["period_end"],
            "test prompt", 1000, 0, EmptyExtractionClient(),
        )
        self.assertFalse(result["outside_period"])
        self.assertEqual(len(result["chunks"]), 1)

        source_ids = [row["id"] for row in self.connection.execute(
            "SELECT id FROM sources ORDER BY url"
        ).fetchall()]
        for source_id in source_ids:
            self.connection.execute(
                "INSERT INTO source_texts(source_id,text_content,extracted_at,extractor) VALUES (?,?,?,?)",
                (source_id, "Archive material without a verified utterance date.", "test", "test"),
            )
            self.connection.execute(
                "UPDATE run_sources SET status='fetched' WHERE run_id=? AND source_id=?",
                (self.run["id"], source_id),
            )
        self.connection.commit()

        class EmptyExtractionClient:
            configured = True
            model = "coverage-test"
            settings = {}

            def __init__(self):
                self.requests = []

            def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
                self.requests.append(json.loads(request_text))
                value = {"forecasts": [], "excluded_statements": []}
                if validator:
                    validator(value)
                return LLMResponse(value=value, raw=json.dumps(value), model=self.model)

        extraction_client = EmptyExtractionClient()
        extract_stage(self.connection, self.run, config, extraction_client)
        self.assertEqual(len(extraction_client.requests), 1)

    def test_failed_provider_records_partial_coverage_without_losing_successes(self):
        class FlakyAdapter:
            provider = "flaky"

            def search(self, query: str):
                if "interview" in query:
                    raise RuntimeError("provider unavailable")
                return [SearchResult(url="https://archive.example/success")]

        config = AppConfig(values={"pipeline": {"maxSearchQueries": 2, "discoveryWorkers": 1}})
        with (
            patch("predictor.pipeline.OpenAICompatibleClient", return_value=AllowSourceTriageClient()),
            patch("predictor.pipeline.search_youtube_videos", return_value=([], {}, {})),
        ):
            count = discover_stage(self.connection, self.run, config, FlakyAdapter())
        self.assertGreaterEqual(count, 1)
        self.assertEqual(self.run["id"], self.connection.execute(
            "SELECT id FROM runs WHERE id=?", (self.run["id"],)
        ).fetchone()[0])
        current = self.connection.execute("SELECT discover_status FROM runs WHERE id=?", (self.run["id"],)).fetchone()[0]
        self.assertEqual(current, "partial")
        self.assertGreaterEqual(self.connection.execute(
            "SELECT COUNT(*) FROM search_log WHERE run_id=? AND status='failed'", (self.run["id"],)
        ).fetchone()[0], 1)

    def test_all_failed_providers_are_a_technical_discovery_failure(self):
        class DeadAdapter:
            provider = "dead"

            def search(self, _query: str):
                raise RuntimeError("provider unavailable")

        config = AppConfig(values={"pipeline": {"maxSearchQueries": 1, "discoveryWorkers": 1}})
        with (
            patch("predictor.pipeline.OpenAICompatibleClient", return_value=AllowSourceTriageClient()),
            patch("predictor.pipeline.search_youtube_videos", return_value=([], {}, {})),
            self.assertRaisesRegex(StageIncomplete, "All configured discovery queries failed"),
        ):
            discover_stage(self.connection, self.run, config, DeadAdapter())
        self.assertEqual(self.connection.execute(
            "SELECT discover_status FROM runs WHERE id=?", (self.run["id"],)
        ).fetchone()[0], "partial")


if __name__ == "__main__":
    unittest.main()
