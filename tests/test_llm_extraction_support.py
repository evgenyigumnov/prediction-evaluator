from __future__ import annotations

import json
import sqlite3
import unittest
from unittest.mock import patch

from predictor.db import create_or_resume_run, ensure_person, get_run, initialize, save_source
from predictor.dedup import deduplicate_stage
from predictor.discovery import SearchResult
from predictor.llm import LLMError, LLMResponse
from predictor.pipeline import _persist_extraction_result, _repair_unmatched_extraction_quotes, _triage_search_results
from predictor.report import _render, _run_forecasts


class SupportConfig:
    def section(self, name: str) -> dict[str, int]:
        return {"sourceTriageBatchSize": 20} if name == "pipeline" else {}


class SemanticSupportClient:
    configured = True
    model = "semantic-support-test"
    settings: dict[str, object] = {}

    def __init__(self, support: str = "supported"):
        self.support = support
        self.requests: list[dict] = []

    def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
        request = json.loads(request_text)
        self.requests.append(request)
        value = {
            "forecasts": [{
                "index": 0,
                "support": self.support,
                "reason": "The source conveys the same future outcome and uncertainty.",
                "evidence_kind": "paraphrase",
                "evidence_text": "The speaker expects prices to rise soon.",
                "parent_text": "The speaker expects prices to rise soon.",
                "parent_context": "",
            }],
            "excluded_statements": [],
        }
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class TriageClient:
    configured = True
    model = "source-triage-test"

    def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
        request = json.loads(request_text)
        value = {"decisions": [
            {"index": item["index"],
             "decision": "skip" if "irrelevant" in item["title"] else "download",
             "reason": "The title is clearly irrelevant." if "irrelevant" in item["title"]
             else "This result may contain a relevant statement."}
            for item in request["candidates"]
        ]}
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class FailingTriageClient:
    configured = True
    model = "source-triage-test"

    def ask_json(self, *_args, **_kwargs):
        raise LLMError("temporary triage failure")


class LlmExtractionSupportTests(unittest.TestCase):
    def setUp(self):
        self.fragment = "In the interview, the speaker says prices may climb sharply next year."
        self.value = {
            "forecasts": [{
                "summary": "Prices are expected to rise sharply next year.",
                "subject": "prices",
                "expected_outcome": "rise sharply",
                "condition": "",
                "deadline": "next year",
                "speech_act": "prediction",
                "attribution": "self",
                "quote": "Prices will jump a lot in the following year.",
                "parent_statement_id": "p1",
                "parent_quote": "Prices will jump a lot in the following year.",
                "parent_context": "",
            }],
            "excluded_statements": [],
        }

    def test_exact_cpu_match_skips_llm(self):
        client = SemanticSupportClient()
        value = {
            "forecasts": [{**self.value["forecasts"][0],
                            "quote": "prices may climb sharply next year",
                            "parent_quote": "prices may climb sharply next year"}],
            "excluded_statements": [],
        }
        result = _repair_unmatched_extraction_quotes(value, self.fragment, "Example Expert", client)
        self.assertIs(result["value"], value)
        self.assertEqual(client.requests, [])

    def test_cpu_miss_uses_llm_semantic_support_without_cpu_recheck(self):
        client = SemanticSupportClient()
        with patch("predictor.pipeline.exact_quote_in_text", return_value=False) as exact_check:
            result = _repair_unmatched_extraction_quotes(
                self.value, self.fragment, "Example Expert", client,
            )

        self.assertEqual(len(client.requests), 1)
        self.assertEqual(client.requests[0]["forecasts"][0]["summary"], self.value["forecasts"][0]["summary"])
        self.assertEqual(exact_check.call_count, 1)
        forecast = result["value"]["forecasts"][0]
        self.assertEqual(forecast["summary"], self.value["forecasts"][0]["summary"])
        self.assertEqual(forecast["quote_type"], "llm_paraphrase")
        self.assertEqual(forecast["source_support_verification"]["status"], "supported")

    def test_persistence_trusts_llm_support_without_another_cpu_quote_check(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        initialize(connection)
        person = ensure_person(connection, "Example Expert")
        run, _ = create_or_resume_run(connection, person, 40, "2026-12-08", "semantic-persistence-test")
        source = dict(save_source(
            connection, person["id"], "https://example.test/transcript", {"title": "Interview transcript"},
        ))
        source.update({"text_content": self.fragment, "extractor": "html"})
        client = SemanticSupportClient()

        with patch("predictor.pipeline.exact_quote_in_text", return_value=False) as exact_check:
            checked = _repair_unmatched_extraction_quotes(
                self.value, self.fragment, "Example Expert", client,
            )
            result = _persist_extraction_result(
                connection,
                run,
                source,
                "extract-prompt",
                object(),
                {"outside_period": False, "error": None, "chunks": [{
                    "chunk_start": 0,
                    "chunk_end": len(self.fragment),
                    "fragment": self.fragment,
                    "user": "{}",
                    "value": checked["value"],
                    "raw": "{}",
                    "model": "semantic-support-test",
                }]},
            )

        self.assertEqual(result, (1, 0))
        self.assertEqual(exact_check.call_count, 1)
        saved = connection.execute(
            "SELECT quote,extraction_json FROM forecast_mentions WHERE run_id=?", (run["id"],),
        ).fetchone()
        self.assertEqual(saved["quote"], "The speaker expects prices to rise soon.")
        self.assertEqual(json.loads(saved["extraction_json"])["quote_type"], "llm_paraphrase")
        deduplicate_stage(connection, run, object())
        forecasts = _run_forecasts(connection, run["id"])
        self.assertEqual(forecasts[0]["mentions"][0]["quote_type"], "llm_paraphrase")
        report = _render(connection, get_run(connection, run["id"]), forecasts)
        self.assertIn("LLM-verified paraphrase (not a verbatim quote)", report)
        self.assertNotIn("Source quote: The speaker expects prices to rise soon.", report)
        connection.close()

    def test_cpu_miss_and_llm_rejection_drops_forecast(self):
        client = SemanticSupportClient(support="unsupported")
        result = _repair_unmatched_extraction_quotes(
            self.value, self.fragment, "Example Expert", client,
        )
        self.assertEqual(result["value"]["forecasts"], [])

    def test_source_triage_skips_irrelevant_results_before_source_save(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        initialize(connection)
        person = ensure_person(connection, "Example Expert")
        run, _ = create_or_resume_run(connection, person, 40, "2026-12-08", "triage-test")
        results = [
            SearchResult(url="https://example.test/irrelevant", title="Clearly irrelevant listicle"),
            SearchResult(url="https://example.test/interview", title="Example Expert interview"),
        ]
        with patch("predictor.pipeline.OpenAICompatibleClient", return_value=TriageClient()):
            kept, errors = _triage_search_results(
                connection,
                run,
                "Example Expert",
                results,
                SupportConfig(),
            )

        self.assertEqual([result.url for result in kept], ["https://example.test/interview"])
        self.assertEqual(errors, [])
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 0)
        self.assertEqual(
            connection.execute("SELECT operation FROM prompt_runs").fetchone()[0],
            "source_triage",
        )
        connection.close()

    def test_failed_source_triage_does_not_pass_unreviewed_results_to_ingestion(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        initialize(connection)
        person = ensure_person(connection, "Example Expert")
        run, _ = create_or_resume_run(connection, person, 40, "2026-12-08", "triage-failure-test")
        results = [SearchResult(url="https://example.test/interview", title="Example Expert interview")]
        with patch("predictor.pipeline.OpenAICompatibleClient", return_value=FailingTriageClient()):
            kept, errors = _triage_search_results(
                connection,
                run,
                "Example Expert",
                results,
                SupportConfig(),
            )

        self.assertEqual(kept, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("dropped 1 unreviewed candidate", errors[0])
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 0)
        connection.close()


if __name__ == "__main__":
    unittest.main()
