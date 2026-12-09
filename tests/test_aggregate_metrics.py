from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from predictor.config import AppConfig
from predictor.db import create_or_resume_run, ensure_person, get_run, initialize, save_source, utc_now
from predictor.dedup import deduplicate_stage
from predictor.discovery import SearchResult, make_discovery_query_plans
from predictor.fetch import FetchResult
from predictor.llm import LLMResponse
from predictor.normalize import sha256_text
from predictor.pipeline import discover_stage, extract_stage, ingest_stage
from predictor.report import _render, _run_forecasts, write_report
from predictor.scoring import metrics_for_run, score_stage, wilson_score_interval


class AggregateMetricsTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        person = ensure_person(self.connection, "Metric Test")
        self.run, _ = create_or_resume_run(self.connection, person, 20, "2010-12-31", "metrics-test")
        self.counter = 0

    def tearDown(self):
        self.connection.close()

    def _claim(
        self,
        *,
        status: str | None,
        temporal: str = "verified",
        deadline: str | None = None,
        condition: str = "",
        condition_status: str = "not_applicable",
        technical_error: bool = False,
        statement_date: str | None = "1998-01-01",
        date_confidence: float = 0.95,
    ) -> str:
        self.counter += 1
        n = self.counter
        source = save_source(self.connection, self.run["person_id"], f"https://metric.example/{n}")
        now = f"2010-12-{n:02d}T00:00:00+00:00"
        mention_id = f"mention-{n}"
        forecast_id = f"forecast-{n}"
        summary = f"Claim {n} will occur"
        self.connection.execute(
            """INSERT INTO forecast_mentions(
                   id, person_id, run_id, source_id, raw_fragment, summary, quote, forecast_date,
                   date_precision, statement_date, statement_date_precision, date_confidence,
                   subject, expected_outcome, condition, deadline, deadline_date, forecast_type,
                   speech_act, attribution, extraction_status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'forecast',
                       'prediction', 'self', 'accepted', ?)""",
            (
                mention_id, self.run["person_id"], self.run["id"], source["id"], summary,
                summary, summary, statement_date, "day" if statement_date else "unknown",
                statement_date, "day" if statement_date else "unknown", date_confidence,
                f"subject-{n}", f"outcome-{n}", condition, deadline, deadline, now,
            ),
        )
        self.connection.execute(
            """INSERT INTO forecasts(
                   id, person_id, dedup_key, canonical_id, canonical_summary, subject, topic,
                   expected_outcome, condition, deadline, deadline_date, speech_act, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'politics', ?, ?, ?, ?, 'prediction', ?)""",
            (
                forecast_id, self.run["person_id"], f"signature-{n}", forecast_id, summary,
                f"subject-{n}", f"outcome-{n}", condition, deadline, deadline, now,
            ),
        )
        self.connection.execute(
            """INSERT INTO forecast_members(forecast_id, mention_id, dedup_basis,
                   first_mention_date, date_precision, earliest_verified_statement_date,
                   date_confidence, rationale, added_at)
               VALUES (?, ?, 'test', ?, ?, ?, ?, 'test fixture', ?)""",
            (
                forecast_id, mention_id, statement_date, "day" if statement_date else "unknown",
                statement_date if date_confidence >= 0.8 else None, date_confidence, now,
            ),
        )
        if technical_error:
            self.connection.execute(
                """INSERT INTO score_tasks(run_id, forecast_id, verification_status, error, updated_at)
                   VALUES (?, ?, 'technical_error', 'mock provider failure', ?)""",
                (self.run["id"], forecast_id, now),
            )
        if status:
            deadline_status = "deadline_unknown" if not deadline else ("deadline_passed" if deadline <= "2010-12-31" else "deadline_not_reached")
            maturity = "condition_not_met" if condition_status == "not_met" else (
                "condition_unknown" if condition_status == "unknown" else
                "outcome_settled" if status in {"fulfilled", "partially_fulfilled", "not_fulfilled"} else
                "deadline_not_reached" if deadline_status == "deadline_not_reached" else "outcome_unsettled"
            )
            self.connection.execute(
                """INSERT INTO evaluations(id, person_id, run_id, forecast_id, as_of, status,
                       rationale, verification_date, temporal_status, deadline_status,
                       condition_status, maturity_status, confidence, model_result_json,
                       model_result_raw, model, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'test result', ?, ?, ?, ?, ?, 0.9, '{}', '{}', 'test', ?)""",
                (
                    f"evaluation-{n}", self.run["person_id"], self.run["id"], forecast_id,
                    self.run["as_of"], status, self.run["as_of"], temporal,
                    deadline_status, condition_status, maturity, now,
                ),
            )
        self.connection.commit()
        return forecast_id

    def _populate(self):
        self._claim(status="fulfilled")
        self._claim(status="not_fulfilled", deadline="2000")
        self._claim(status="partially_fulfilled", deadline="2000")
        self._claim(status="not_fulfilled", temporal="unverified", deadline="2000")
        self._claim(status=None, deadline="2000", technical_error=True, statement_date=None, date_confidence=0)
        self._claim(status="pending", deadline="2020", statement_date=None, date_confidence=0)
        self._claim(status="condition_not_met", deadline="2000", condition="if condition C", condition_status="not_met", statement_date=None, date_confidence=0)
        self._claim(status=None, statement_date=None, date_confidence=0)

    def test_wilson_interval_has_defined_edges_and_validates_counts(self):
        self.assertIsNone(wilson_score_interval(0, 0))
        lower, upper = wilson_score_interval(1, 1)
        self.assertAlmostEqual(lower, 0.20654931437723745)
        self.assertEqual(upper, 1.0)
        lower, upper = wilson_score_interval(0, 1)
        self.assertEqual(lower, 0.0)
        self.assertAlmostEqual(upper, 0.7934506856227625)
        with self.assertRaises(ValueError):
            wilson_score_interval(2, 1)

    def test_metrics_separate_extraction_maturity_verification_and_coefficients(self):
        self._populate()
        metrics = metrics_for_run(self.connection, self.run["id"])
        self.assertEqual(metrics["total_extracted_forecast_mentions"], 8)
        self.assertEqual(metrics["atomic_forecasts"], 8)
        self.assertEqual(metrics["unique_forecasts"], 8)
        self.assertEqual(metrics["mature_forecast_count"], 5)
        self.assertEqual(metrics["verified_outcome_count"], 3)
        self.assertEqual(metrics["expired_unresolved_outcome_count"], 1)
        self.assertEqual(metrics["technical_verification_error_count"], 1)
        self.assertEqual(metrics["temporal_unverified"], 1)
        self.assertEqual(metrics["statement_date_unverified_count"], 4)
        self.assertEqual(metrics["strict_success_numerator"], 1)
        self.assertEqual(metrics["strict_success_denominator"], 2)
        self.assertEqual(metrics["strict_sample_size"], 2)
        self.assertEqual(metrics["weighted_numerator"], 1.5)
        self.assertEqual(metrics["weighted_denominator"], 3)
        self.assertEqual(metrics["weighted_sample_size"], 3)
        self.assertAlmostEqual(metrics["strict_coverage"], 2 / 8)
        self.assertAlmostEqual(metrics["weighted_coverage"], 3 / 8)
        self.assertAlmostEqual(metrics["mature_coverage"], 3 / 5)
        warning_codes = {warning["code"] for warning in metrics["metric_warnings"]}
        self.assertIn("insufficient_strict_sample", warning_codes)
        self.assertIn("insufficient_weighted_sample", warning_codes)
        self.assertIn("selection_bias_risk", warning_codes)
        self.assertIn("temporal_precedence_gaps", warning_codes)
        self.connection.execute("UPDATE score_tasks SET verification_status='complete' WHERE verification_status='technical_error'")
        self.connection.commit()
        self.assertEqual(metrics_for_run(self.connection, self.run["id"])["technical_verification_error_count"], 0)

    def test_report_shows_denominators_interval_and_uncertainty_warnings(self):
        self._populate()
        forecasts = _run_forecasts(self.connection, self.run["id"])
        report = _render(self.connection, self.run, forecasts)
        self.assertIn("95% Wilson", report)
        self.assertIn("Охват строгой оценкой", report)
        self.assertIn("Охват взвешенной оценкой", report)
        self.assertIn("Проверка среди зрелых прогнозов", report)
        self.assertIn("insufficient_strict_sample", report)
        self.assertIn("selection_bias_risk", report)
        self.assertNotIn("????", report)
        self.assertNotIn(chr(0xFFFD), report)
        self.assertIn("technical_error", report)

    def test_offline_discovery_to_report_pipeline_keeps_metric_denominators(self):
        statement = "The Civic Party will win the election by 2003."
        statement_text = "In an interview recorded in 2001, the expert predicted: " + statement
        outcome_quote = "The Civic Party won the election in 2003."

        class Adapter:
            provider = "offline-test"

            def search_with_provider(self, query: str):
                if "election" in query.casefold():
                    return [SearchResult(
                        url="https://facts.example/election",
                        title="Official election result",
                        snippet=outcome_quote,
                        published_at="2003-12-15",
                        published_precision="day",
                        provider=self.provider,
                    )], self.provider
                return [SearchResult(
                    url="https://archive.example/interview",
                    title="Contemporaneous interview transcript",
                    author="Archive staff",
                    published_at="2001-05-01",
                    published_precision="day",
                    source_genre="interview",
                    source_role="primary",
                    authorship_status="confirmed",
                    attribution="self",
                    attribution_confidence=0.95,
                    provider=self.provider,
                )], self.provider

        class Client:
            configured = True
            model = "offline-test-model"
            settings: dict[str, object] = {}

            def __init__(self):
                self.requests = []

            def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
                payload = json.loads(request_text)
                self.requests.append(payload)
                if "source_fragment" in payload:
                    item = {
                        "parent_statement_id": "interview-2001",
                        "parent_quote": statement,
                        "parent_context": "In an interview recorded in 2001, the expert predicted: " + statement,
                        "atomic_id": "election-result",
                        "component_index": 1,
                        "summary": statement,
                        "quote": statement,
                        "subject": "The Civic Party",
                        "expected_outcome": "win the election by 2003",
                        "condition": "",
                        "deadline": "2003",
                        "horizon": "by 2003",
                        "statement_date": "2001",
                        "date_evidence": "interview recorded in 2001",
                        "forecast_type": "forecast",
                        "speech_act": "prediction",
                        "attribution": "self",
                        "topic": "politics",
                    }
                    value = {"forecasts": [item], "excluded_statements": []}
                else:
                    evidence = payload["evidence"][0]
                    value = {
                        "status": "fulfilled",
                        "rationale": "The historical record confirms that the predicted result occurred.",
                        "confidence": 0.9,
                        "intrinsically_not_verifiable": False,
                        "condition_status": "not_applicable",
                        "outcome_date": "2003",
                        "outcome_date_evidence_id": evidence["evidence_id"],
                        "outcome_date_evidence": outcome_quote,
                        "evidence_uses": [{"evidence_id": evidence["evidence_id"], "quote": outcome_quote}],
                    }
                if validator:
                    validator(value)
                return LLMResponse(value=value, raw=json.dumps(value, ensure_ascii=False), model=self.model)

        class SourceTriageClient:
            configured = True
            model = "offline-source-triage-test"

            def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
                candidates = json.loads(request_text)["candidates"]
                value = {"decisions": [
                    {"index": candidate["index"], "decision": "download", "reason": "Relevant offline fixture."}
                    for candidate in candidates
                ]}
                if validator:
                    validator(value)
                return LLMResponse(value=value, raw=json.dumps(value), model=self.model)

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config = AppConfig(values={
                "paths": {
                    "reports": str(temp_path / "reports"),
                    "sources": str(temp_path / "sources"),
                    "imports": str(temp_path / "imports"),
                },
                "pipeline": {
                    "maxSearchQueries": 5,
                    "includeCompletenessAudit": False,
                    "discoveryWorkers": 1,
                    "ingestWorkers": 1,
                    "scoreSearchWorkers": 1,
                    "scoreFetchWorkers": 1,
                    "scoreLlmWorkers": 1,
                    "maxQueuedIoTasks": 2,
                    "chunkChars": 18_000,
                    "chunkOverlap": 100,
                    "scoreProgressSeconds": 60,
                },
            })
            connection = sqlite3.connect(":memory:")
            connection.row_factory = sqlite3.Row
            initialize(connection)
            person = ensure_person(connection, "Metric E2E Expert")
            run, _ = create_or_resume_run(connection, person, 5, "2005-12-31", "metric-e2e")
            adapter = Adapter()
            client = Client()

            self.assertEqual(len(make_discovery_query_plans(
                person["full_name"], [], run["period_start"], run["period_end"], 1,
            )), 3)  # one period/genre plan plus the direct forecast and interview queries
            with (
                patch("predictor.pipeline.OpenAICompatibleClient", return_value=SourceTriageClient()),
                patch("predictor.pipeline.search_youtube_videos", return_value=([], {}, {})),
            ):
                discover_stage(connection, get_run(connection, run["id"]), config, adapter)

            def fetch_source(url, _config):
                text = statement_text if url.endswith("interview") else outcome_quote
                publication = "2001-05-01" if url.endswith("interview") else "2003-12-15"
                return FetchResult(
                    text=text,
                    title="Interview" if url.endswith("interview") else "Election record",
                    author="Archive staff",
                    published_at=publication,
                    published_precision="day",
                    language="en",
                    source_type="web",
                    transcript_source=None,
                    text_hash=sha256_text(text),
                    final_url=url,
                    extractor="offline-test",
                )

            with patch("predictor.pipeline.fetch_url", side_effect=fetch_source):
                self.assertEqual(ingest_stage(connection, get_run(connection, run["id"]), config), (1, 0))
            self.assertEqual(extract_stage(connection, get_run(connection, run["id"]), config, client), (1, 0))
            self.assertEqual(deduplicate_stage(connection, get_run(connection, run["id"]), client), (1, 0))

            def fetch_outcome(url, _config):
                text = outcome_quote
                return FetchResult(
                    text=text,
                    title="Official election result",
                    author="Election authority",
                    published_at="2003-12-15",
                    published_precision="day",
                    language="en",
                    source_type="web",
                    transcript_source=None,
                    text_hash=sha256_text(text),
                    final_url=url,
                    extractor="offline-test",
                )

            with patch("predictor.scoring.fetch_url", side_effect=fetch_outcome), redirect_stdout(StringIO()):
                score_stage(connection, get_run(connection, run["id"]), config, adapter, client)
            report_path = write_report(connection, run["id"], config)
            report = report_path.read_text(encoding="utf-8")
            metrics = metrics_for_run(connection, run["id"])
            self.assertEqual(metrics["mentions"], 1)
            self.assertEqual(metrics["atomic_forecasts"], 1)
            self.assertEqual(metrics["unique_forecasts"], 1)
            self.assertEqual(metrics["strict_success_rate"], 1.0)
            self.assertEqual(metrics["strict_sample_size"], 1)
            self.assertAlmostEqual(metrics["strict_coverage"], 1.0)
            self.assertEqual(metrics["verified_outcome_count"], 1)
            self.assertIn("95% Wilson", report)
            self.assertIn("insufficient_strict_sample", report)
            self.assertIn("1 / 1 (100.0%)", report)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM search_log WHERE run_id=?", (run["id"],)).fetchone()[0] > 0, True)
            connection.close()


if __name__ == "__main__":
    unittest.main()
