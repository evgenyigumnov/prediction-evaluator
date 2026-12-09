from __future__ import annotations

import json
import sqlite3
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from predictor.config import AppConfig
from predictor.db import create_or_resume_run, ensure_person, get_run, initialize, mark_stage, save_source, utc_now
from predictor.discovery import AutomaticWebSearchAdapter, SearchResult
from predictor.fetch import FetchResult
from predictor.llm import LLMResponse
from predictor.normalize import sha256_text
from predictor.report import _run_forecasts
from predictor.scoring import _evaluation_queries, metrics_for_run, score_stage


class FakeAdapter:
    provider = "fake"

    def __init__(self, *, results: list[SearchResult] | None = None, error: Exception | None = None):
        self.results = results or []
        self.error = error
        self.queries: list[str] = []

    def search_with_provider(self, query: str):
        self.queries.append(query)
        if self.error:
            raise self.error
        return list(self.results), self.provider


class FakeClient:
    configured = True
    model = "fake-model"
    settings: dict[str, object] = {}

    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls: list[str] = []

    def ask_json(self, prompt: str, request: str, validator=None, **kwargs):
        self.calls.append(request)
        if self.fail:
            raise RuntimeError("simulated LLM outage")
        payload = json.loads(request)
        evidence = payload["evidence"]
        value = {
            "status": "unclear",
            "rationale": "The supplied sources give conflicting accounts.",
            "confidence": 0.5,
            "intrinsically_not_verifiable": False,
            "confirmed_parts": [],
            "unconfirmed_parts": [],
            "evidence_uses": [
                {"evidence_id": row["evidence_id"], "quote": row["quote"]}
                for row in evidence
            ],
        }
        if validator:
            validator(value)
        raw = json.dumps(value, ensure_ascii=False)
        return LLMResponse(value=value, raw=raw, model=self.model)


class ConditionalNotMetClient(FakeClient):
    def ask_json(self, prompt: str, request: str, validator=None, **kwargs):
        self.calls.append(request)
        payload = json.loads(request)
        evidence = payload["evidence"][0]
        quote = evidence["quote"]
        value = {
            "status": "not_fulfilled",
            "rationale": "The required condition did not occur.",
            "confidence": 0.9,
            "intrinsically_not_verifiable": False,
            "condition_status": "not_met",
            "condition_evidence_id": evidence["evidence_id"],
            "condition_evidence": quote,
            "evidence_uses": [{"evidence_id": evidence["evidence_id"], "quote": quote}],
        }
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class EarlyPreclusionClient(FakeClient):
    def __init__(self, *, exact_preclusion_quote: bool = True):
        super().__init__()
        self.exact_preclusion_quote = exact_preclusion_quote

    def ask_json(self, prompt: str, request: str, validator=None, **kwargs):
        self.calls.append(request)
        evidence = json.loads(request)["evidence"][0]
        quote = evidence["quote"] if self.exact_preclusion_quote else "Vladimir Zhirinovsky died in 2022."
        value = {
            "status": "not_fulfilled",
            "rationale": "The named candidate died before the scheduled election.",
            "confidence": 0.95,
            "intrinsically_not_verifiable": False,
            "outcome_precluded": True,
            "condition_status": "not_applicable",
            "outcome_date": "2022",
            "outcome_date_evidence_id": evidence["evidence_id"],
            "outcome_date_evidence": quote,
            "evidence_uses": [{"evidence_id": evidence["evidence_id"], "quote": evidence["quote"]}],
        }
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


def make_forecast(*, old_not_verifiable: bool = False):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    initialize(connection)
    person = ensure_person(connection, "Example Expert")
    run, _ = create_or_resume_run(connection, person, 20, "2026-12-07", "test")
    source = save_source(connection, person["id"], "https://archive.example/statement")
    mention_id = "mention-1"
    forecast_id = "forecast-1"
    now = utc_now()
    connection.execute(
        """INSERT INTO forecast_mentions(
             id, person_id, run_id, source_id, raw_fragment, summary, quote, forecast_date,
             date_precision, subject, expected_outcome, condition, deadline, forecast_type,
             attribution, extraction_status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            mention_id, person["id"], run["id"], source["id"],
            "The candidate will win the election by 2020.",
            "The candidate will win the election by 2020.",
            "The candidate will win the election by 2020.",
            "2018-01-01", "day", "the candidate", "win the election", "", "2020",
            "forecast", "self", "accepted", now,
        ),
    )
    connection.execute(
        """INSERT INTO forecasts(id, person_id, dedup_key, canonical_id, canonical_summary,
             subject, topic, expected_outcome, condition, deadline, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (forecast_id, person["id"], "signature", forecast_id,
         "The candidate will win the election by 2020.", "the candidate", "politics",
         "win the election", "", "2020", now),
    )
    connection.execute(
        """INSERT INTO forecast_members(forecast_id, mention_id, dedup_basis,
             first_mention_date, date_precision, rationale, added_at)
           VALUES (?, ?, 'test', '2018-01-01', 'day', 'test fixture', ?)""",
        (forecast_id, mention_id, now),
    )
    if old_not_verifiable:
        connection.execute(
            """INSERT INTO evaluations(id, person_id, run_id, forecast_id, as_of, status,
                 rationale, confidence, model_result_json, model_result_raw, model, created_at)
               VALUES ('old-eval', ?, ?, ?, '2026-12-07', 'not_verifiable', 'Old empty-evidence fallback',
                 0.5, '{}', '{}', 'old-model', ?)""",
            (person["id"], run["id"], forecast_id, now),
        )
    connection.commit()
    return connection, get_run(connection, run["id"]), forecast_id


def config() -> AppConfig:
    return AppConfig(values={
        "pipeline": {
            "scoreSearchWorkers": 2,
            "scoreFetchWorkers": 2,
            "scoreLlmWorkers": 1,
            "maxEvidencePagesPerForecast": 12,
            "scoreProgressSeconds": 3600,
            "maxQueuedIoTasks": 8,
            "maxConcurrentRequestsPerDomain": 1,
        },
        "search": {},
        "llm": {},
    })


def fetched_page(text: str, url: str) -> FetchResult:
    return FetchResult(
        text=text, title="Outcome source", author=None, published_at="2019-01-01",
        published_precision="day", language="en", source_type="web", transcript_source=None,
        text_hash=sha256_text(text), final_url=url, extractor="test",
    )


class ScoringVerificationTests(unittest.TestCase):
    def test_search_queries_include_confirmation_and_contradiction(self):
        forecast = {
            "subject": "the candidate",
            "expected_outcome": "win the election",
            "canonical_summary": "The candidate will win the election.",
            "deadline": "2020",
        }
        queries = _evaluation_queries("Example Expert", forecast)
        self.assertTrue(any("confirmed result" in query for query in queries))
        self.assertTrue(any("did not happen failed" in query for query in queries))
        self.assertEqual(len(queries), len(set(queries)))
        forecast["expected_outcome"] = "claim " * 200
        long_queries = _evaluation_queries("Example Expert", forecast)
        self.assertTrue(any("confirmed result" in query for query in long_queries))
        self.assertTrue(any("did not happen failed" in query for query in long_queries))
        self.assertTrue(all(len(query) <= 400 for query in long_queries))

    def test_successful_empty_search_is_insufficient_evidence_without_llm(self):
        connection, run, forecast_id = make_forecast()
        adapter = FakeAdapter()
        client = FakeClient()
        self.addCleanup(connection.close)
        with redirect_stdout(StringIO()):
            created, errors = score_stage(connection, run, config(), adapter, client)
        evaluation = connection.execute(
            "SELECT status, rationale, deadline_status, maturity_status FROM evaluations WHERE run_id=? AND forecast_id=? ORDER BY created_at DESC LIMIT 1",
            (run["id"], forecast_id),
        ).fetchone()
        task = connection.execute("SELECT * FROM score_tasks WHERE run_id=? AND forecast_id=?", (run["id"], forecast_id)).fetchone()
        self.assertEqual((created, errors), (1, 0))
        self.assertEqual(evaluation["status"], "insufficient_evidence")
        self.assertIn("not a finding", evaluation["rationale"])
        self.assertEqual(client.calls, [])
        self.assertEqual(task["verification_status"], "insufficient_evidence")
        self.assertTrue(all(row[0] == "complete" for row in connection.execute("SELECT status FROM score_searches")))
        self.assertEqual(evaluation["deadline_status"], "deadline_passed")
        self.assertEqual(evaluation["maturity_status"], "outcome_unsettled")

    def test_future_deadline_stays_pending_with_no_outcome_evidence(self):
        connection, run, forecast_id = make_forecast()
        self.addCleanup(connection.close)
        connection.execute("UPDATE forecasts SET deadline='by 2040', deadline_date='2040' WHERE id=?", (forecast_id,))
        connection.commit()
        with redirect_stdout(StringIO()):
            score_stage(connection, run, config(), FakeAdapter(), FakeClient())
        evaluation = connection.execute(
            "SELECT status, deadline_status, maturity_status FROM evaluations WHERE run_id=? AND forecast_id=?",
            (run["id"], forecast_id),
        ).fetchone()
        self.assertEqual(tuple(evaluation), ("pending", "deadline_not_reached", "deadline_not_reached"))

    def test_irreversible_preclusion_can_settle_a_future_deadline(self):
        connection, run, forecast_id = make_forecast()
        self.addCleanup(connection.close)
        connection.execute(
            """UPDATE forecasts SET subject=?, expected_outcome=?, canonical_summary=?,
               deadline='2030', deadline_date='2030' WHERE id=?""",
            (
                "Vladimir Zhirinovsky",
                "personally run as a candidate in the 2030 election",
                "Vladimir Zhirinovsky will personally run as a candidate in the 2030 election.",
                forecast_id,
            ),
        )
        connection.commit()
        result = SearchResult(
            url="https://facts.example/zhirinovsky-death",
            title="Biography",
            snippet="Vladimir Zhirinovsky died on 6 April 2022.",
            published_at="2022-04-07",
        )
        client = EarlyPreclusionClient()
        page = fetched_page("Vladimir Zhirinovsky died on 6 April 2022.", result.url)
        page.published_at = "2022-04-07"
        with patch("predictor.scoring.fetch_url", return_value=page):
            with redirect_stdout(StringIO()):
                score_stage(connection, run, config(), FakeAdapter(results=[result]), client)
        evaluation = connection.execute(
            """SELECT status, deadline_status, maturity_status, model_result_json
               FROM evaluations WHERE run_id=? AND forecast_id=?""",
            (run["id"], forecast_id),
        ).fetchone()
        result_json = json.loads(evaluation["model_result_json"])
        self.assertEqual(
            (evaluation["status"], evaluation["deadline_status"], evaluation["maturity_status"]),
            ("not_fulfilled", "deadline_not_reached", "outcome_settled"),
        )
        self.assertTrue(result_json["outcome_precluded"])

    def test_unquoted_preclusion_does_not_override_a_future_deadline(self):
        connection, run, forecast_id = make_forecast()
        self.addCleanup(connection.close)
        connection.execute(
            "UPDATE forecasts SET deadline='2030', deadline_date='2030' WHERE id=?",
            (forecast_id,),
        )
        connection.commit()
        result = SearchResult(
            url="https://facts.example/zhirinovsky-death",
            title="Biography",
            snippet="Vladimir Zhirinovsky died on 6 April 2022.",
            published_at="2022-04-07",
        )
        page = fetched_page("Vladimir Zhirinovsky died on 6 April 2022.", result.url)
        page.published_at = "2022-04-07"
        with patch("predictor.scoring.fetch_url", return_value=page):
            with redirect_stdout(StringIO()):
                score_stage(
                    connection, run, config(), FakeAdapter(results=[result]),
                    EarlyPreclusionClient(exact_preclusion_quote=False),
                )
        evaluation = connection.execute(
            """SELECT status, deadline_status, model_result_json
               FROM evaluations WHERE run_id=? AND forecast_id=?""",
            (run["id"], forecast_id),
        ).fetchone()
        result_json = json.loads(evaluation["model_result_json"])
        self.assertEqual((evaluation["status"], evaluation["deadline_status"]), ("pending", "deadline_not_reached"))
        self.assertFalse(result_json["outcome_precluded"])

    def test_conditional_forecast_with_proven_unmet_condition_is_not_failed(self):
        connection, run, forecast_id = make_forecast()
        self.addCleanup(connection.close)
        condition = "if the proposed law passes"
        connection.execute("UPDATE forecasts SET condition=? WHERE id=?", (condition, forecast_id))
        connection.execute("UPDATE forecast_mentions SET condition=? WHERE run_id=?", (condition, run["id"]))
        connection.commit()
        result = SearchResult(
            url="https://facts.example/condition", title="Legislative record",
            snippet="The proposed law was never passed.", published_at="2019-01-02",
        )
        client = ConditionalNotMetClient()
        with patch(
            "predictor.scoring.fetch_url",
            return_value=fetched_page("The proposed law was never passed.", result.url),
        ):
            with redirect_stdout(StringIO()):
                score_stage(connection, run, config(), FakeAdapter(results=[result]), client)
        evaluation = connection.execute(
            "SELECT status, deadline_status, condition_status, maturity_status FROM evaluations WHERE run_id=? AND forecast_id=?",
            (run["id"], forecast_id),
        ).fetchone()
        self.assertEqual(tuple(evaluation), ("condition_not_met", "deadline_passed", "not_met", "condition_not_met"))
        self.assertEqual(metrics_for_run(connection, run["id"])["mature_n"], 0)
        forecast = _run_forecasts(connection, run["id"])[0]
        self.assertEqual(forecast["status"], "condition_not_met")
        self.assertEqual(forecast["maturity_status"], "condition_not_met")

    def test_search_failure_is_technical_and_hides_stale_not_verifiable(self):
        connection, run, forecast_id = make_forecast(old_not_verifiable=True)
        self.addCleanup(connection.close)
        adapter = FakeAdapter(error=RuntimeError("search API unavailable"))
        client = FakeClient()
        with redirect_stdout(StringIO()):
            created, errors = score_stage(connection, run, config(), adapter, client)
        task = connection.execute("SELECT * FROM score_tasks WHERE run_id=? AND forecast_id=?", (run["id"], forecast_id)).fetchone()
        metrics = metrics_for_run(connection, run["id"])
        forecast = _run_forecasts(connection, run["id"])[0]
        self.assertEqual(created, 0)
        self.assertGreater(errors, 0)
        self.assertEqual(task["verification_status"], "technical_error")
        self.assertEqual(task["llm_status"], "skipped")
        self.assertIsNone(forecast["evaluation"])
        self.assertEqual(forecast["status"], "unscored")
        self.assertEqual(metrics["status_counts"]["not_verifiable"], 0)
        self.assertEqual(metrics["evaluated"], 0)
        self.assertEqual(client.calls, [])

    def test_both_sides_of_evidence_are_stored_and_sent_to_llm(self):
        connection, run, forecast_id = make_forecast()
        self.addCleanup(connection.close)
        positive = "The candidate won the election in 2020."
        negative = "The candidate did not win the election in 2020."
        results = [
            SearchResult(url="https://facts.example/positive", title="Positive", snippet="lead", published_at="2020-01-02"),
            SearchResult(url="https://facts.example/negative", title="Negative", snippet="lead", published_at="2020-01-03"),
        ]
        adapter = FakeAdapter(results=results)
        client = FakeClient()
        pages = {
            results[0].url: positive,
            results[1].url: negative,
        }
        with patch("predictor.scoring.fetch_url", side_effect=lambda url, _config: fetched_page(pages[url], url)):
            with redirect_stdout(StringIO()):
                score_stage(connection, run, config(), adapter, client)
        self.assertTrue(any("confirmed result" in query for query in adapter.queries))
        self.assertTrue(any("did not happen failed" in query for query in adapter.queries))
        payload = json.loads(client.calls[0])
        stored_quotes = {row[0] for row in connection.execute(
            "SELECT quote FROM evidence WHERE run_id=? AND forecast_id=? AND source_kind='fetched_source'",
            (run["id"], forecast_id),
        )}
        self.assertEqual(stored_quotes, {positive, negative})
        self.assertEqual({row["quote"] for row in payload["evidence"]}, stored_quotes)

    def test_fetch_and_llm_errors_do_not_become_unverifiable(self):
        connection, run, forecast_id = make_forecast()
        self.addCleanup(connection.close)
        result = SearchResult(url="https://facts.example/page", snippet="search lead", published_at="2020-01-02")
        adapter = FakeAdapter(results=[result])
        client = FakeClient()
        with patch("predictor.scoring.fetch_url", side_effect=RuntimeError("page blocked")):
            with redirect_stdout(StringIO()):
                score_stage(connection, run, config(), adapter, client)
        task = connection.execute("SELECT * FROM score_tasks WHERE run_id=? AND forecast_id=?", (run["id"], forecast_id)).fetchone()
        self.assertEqual(task["verification_status"], "technical_error")
        self.assertEqual(client.calls, [])
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0], 0)

        connection2, run2, forecast_id2 = make_forecast()
        self.addCleanup(connection2.close)
        result2 = SearchResult(url="https://facts.example/page", snippet="search lead", published_at="2020-01-02")
        client2 = FakeClient(fail=True)
        with patch("predictor.scoring.fetch_url", return_value=fetched_page("The candidate won the election in 2020.", result2.url)):
            with redirect_stdout(StringIO()):
                score_stage(connection2, run2, config(), FakeAdapter(results=[result2]), client2)
        task2 = connection2.execute("SELECT * FROM score_tasks WHERE run_id=? AND forecast_id=?", (run2["id"], forecast_id2)).fetchone()
        self.assertEqual(task2["verification_status"], "technical_error")
        self.assertEqual(connection2.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0], 0)

    def test_provider_error_does_not_permanently_disable_provider(self):
        adapter = AutomaticWebSearchAdapter(AppConfig(values={
            "search": {"providerFailureCooldownSeconds": 0, "maxConcurrentRequests": 1},
            "pipeline": {"providerFailureCooldownSeconds": 0},
        }))
        attempts = 0

        def flaky(_query: str, _timeout: float):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("temporary failure")
            return [SearchResult(url="https://facts.example/result")]

        adapter._providers = (("parallel", flaky),)
        adapter._provider_semaphores = {"parallel": threading.BoundedSemaphore(1)}
        with self.assertRaisesRegex(RuntimeError, "All available search providers"):
            adapter.search_with_provider("first query")
        results, provider = adapter.search_with_provider("second query")
        self.assertEqual(provider, "parallel")
        self.assertEqual(len(results), 1)
        self.assertEqual(attempts, 2)

    def test_database_migration_adds_verification_status_to_existing_schema(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        self.addCleanup(connection.close)
        connection.execute(
            """CREATE TABLE score_tasks (
               run_id TEXT NOT NULL, forecast_id TEXT NOT NULL,
               search_status TEXT NOT NULL DEFAULT 'pending', fetch_status TEXT NOT NULL DEFAULT 'pending',
               llm_status TEXT NOT NULL DEFAULT 'pending', selected_urls_json TEXT NOT NULL DEFAULT '[]',
               search_seconds REAL NOT NULL DEFAULT 0, fetch_seconds REAL NOT NULL DEFAULT 0,
               llm_seconds REAL NOT NULL DEFAULT 0, llm_queue_wait_seconds REAL NOT NULL DEFAULT 0,
               error TEXT, ready_at TEXT, updated_at TEXT NOT NULL, PRIMARY KEY(run_id,forecast_id))"""
        )
        connection.execute(
            """CREATE TABLE forecast_mentions (
               id TEXT PRIMARY KEY, run_id TEXT NOT NULL, source_id TEXT NOT NULL,
               forecast_date TEXT, date_precision TEXT NOT NULL DEFAULT 'unknown')"""
        )
        initialize(connection)
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(score_tasks)")}
        self.assertIn("verification_status", columns)
        self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 9)
        mention_columns = {row["name"] for row in connection.execute("PRAGMA table_info(forecast_mentions)")}
        self.assertIn("statement_date", mention_columns)
        self.assertIn("group_id", mention_columns)
        self.assertIn("atomic_index", mention_columns)
        self.assertIn("dependencies_json", mention_columns)
        self.assertTrue(connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forecast_groups'"
        ).fetchone())
        evaluation_columns = {row["name"] for row in connection.execute("PRAGMA table_info(evaluations)")}
        self.assertIn("outcome_date", evaluation_columns)


if __name__ == "__main__":
    unittest.main()
