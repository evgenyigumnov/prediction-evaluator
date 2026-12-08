from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from predictor.config import AppConfig
from predictor.db import create_or_resume_run, ensure_person, initialize, save_source, utc_now
from predictor.dedup import deduplicate_stage
from predictor.discovery import SearchResult
from predictor.fetch import FetchResult
from predictor.llm import LLMResponse
from predictor.normalize import sha256_text
from predictor.pipeline import _extract_source_worker, _persist_extraction_result, _validate_extraction
from predictor.report import _run_forecasts
from predictor.scoring import _evaluation_queries, metrics_for_run, score_stage


class CompareDifferentClient:
    configured = True
    model = "atomic-dedup-test"

    def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
        value = {
            "relationship": "different",
            "rationale": "The atomic components describe distinct outcomes.",
            "changed_dimensions": [],
        }
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class PerAtomSearchAdapter:
    provider = "atomic-test"

    def __init__(self):
        self.queries: list[str] = []

    @staticmethod
    def _kind(query: str) -> str:
        folded = query.casefold()
        if "oil" in folded:
            return "oil"
        if "china" in folded:
            return "china"
        if "european union" in folded:
            return "eu"
        return "strike"

    def search_with_provider(self, query: str):
        self.queries.append(query)
        kind = self._kind(query)
        quotes = {
            "strike": "The United States struck Iran in 2024.",
            "oil": "Oil did not reach $200 per barrel by the forecast deadline.",
            "china": "China's economy collapsed in 2025.",
            "eu": "The European Union's economy did not collapse by the forecast deadline.",
        }
        result = SearchResult(
            url=f"https://facts.example/{kind}",
            title=f"Historical record: {kind}",
            snippet=quotes[kind],
            published_at="2025-01-01",
            published_precision="day",
        )
        return [result], self.provider


class PerAtomEvaluationClient:
    configured = True
    model = "atomic-evaluation-test"
    settings: dict[str, object] = {}

    statuses = {
        "The United States": "fulfilled",
        "oil": "not_fulfilled",
        "China's economy": "partially_fulfilled",
        "European Union's economy": "unclear",
    }

    def __init__(self):
        self.requests: list[dict] = []

    def ask_json(self, _prompt, request_text, validator=None, **_kwargs):
        payload = json.loads(request_text)
        self.requests.append(payload)
        forecast = payload["forecast"]
        outcome = forecast["expected_outcome"]
        status = next((value for marker, value in self.statuses.items() if marker in forecast["subject"]), "unclear")
        evidence = payload["evidence"][0]
        value = {
            "status": status,
            "rationale": f"Independent assessment for {outcome}.",
            "confidence": 0.8,
            "intrinsically_not_verifiable": False,
            "condition_status": "met" if forecast["condition"] else "not_applicable",
            "condition_evidence_id": evidence["evidence_id"] if forecast["condition"] else "",
            "condition_evidence": evidence["quote"] if forecast["condition"] else "",
            "evidence_uses": [{"evidence_id": evidence["evidence_id"], "quote": evidence["quote"]}],
        }
        if validator:
            validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class MalformedExtractionClient:
    settings: dict[str, object] = {}

    def ask_json(self, _prompt, _request, validator=None, **_kwargs):
        malformed = {"forecasts": [{"summary": "A compound prediction", "quote": "The whole quote"}], "excluded_statements": []}
        if validator:
            validator(malformed)
        return LLMResponse(value=malformed, raw=json.dumps(malformed), model="malformed-test")


def test_config() -> AppConfig:
    return AppConfig(values={
        "pipeline": {
            "scoreSearchWorkers": 2,
            "scoreFetchWorkers": 2,
            "scoreLlmWorkers": 1,
            "maxEvidencePagesPerForecast": 4,
            "scoreProgressSeconds": 3600,
            "maxQueuedIoTasks": 8,
            "maxConcurrentRequestsPerDomain": 1,
        },
        "search": {},
        "llm": {},
    })


class AtomicExtractionTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        self.person = ensure_person(self.connection, "Example Expert")
        self.run, _ = create_or_resume_run(self.connection, self.person, 40, "2026-12-07", "atomic-test")
        self.parent_quote = (
            "The United States will strike Iran; if it does, oil will reach $200 per barrel; "
            "China's economy will collapse; and the European Union's economy will collapse."
        )
        source_text = f"Interview transcript. He said: {self.parent_quote} He then changed topic."
        source = save_source(
            self.connection, self.person["id"], "https://archive.example/atomic-statement",
            {"title": "Interview transcript", "published_at": "2020-01-01", "published_precision": "day"},
        )
        self.source = dict(source)
        self.source.update({"text_content": source_text, "extractor": "html"})
        self.parent_context = "He said:"
        self.items = [
            self._item(
                "a1", 1, "The United States", "strike Iran", "The United States will strike Iran",
            ),
            self._item(
                "a2", 2, "oil", "reach $200 per barrel", "oil will reach $200 per barrel",
                condition="if the United States strikes Iran",
                dependencies=[{"component_id": "a1", "relation": "conditional_on"}],
            ),
            self._item(
                "a3", 3, "China's economy", "collapse", "China's economy will collapse",
            ),
            self._item(
                "a4", 4, "European Union's economy", "collapse",
                "the European Union's economy will collapse",
            ),
        ]
        self.extraction_value = {"forecasts": self.items, "excluded_statements": []}
        self.addCleanup(self.connection.close)

    def _item(self, atomic_id, index, subject, outcome, quote, **extra):
        return {
            "parent_statement_id": "p-iran",
            "parent_quote": self.parent_quote,
            "parent_context": self.parent_context,
            "atomic_id": atomic_id,
            "component_index": index,
            "dependencies": [],
            "summary": f"{subject} is forecast to {outcome}.",
            "quote": quote,
            "locator": "unknown",
            "statement_date": "",
            "date_evidence": "",
            "date_confidence": 0,
            "subject": subject,
            "topic": "international_relations" if atomic_id == "a1" else "economy",
            "expected_outcome": outcome,
            "geography": "Iran" if atomic_id == "a1" else "",
            "quantitative_parameters": "$200 per barrel" if atomic_id == "a2" else "",
            "condition": "",
            "deadline": "",
            "horizon": "",
            "forecast_type": "forecast",
            "speech_act": "conditional_prediction" if extra.get("condition") else "prediction",
            "specificity": "high",
            "verifiability": "verifiable",
            "verifiability_reason": "Observable historical event or economic outcome.",
            "attribution": "self",
            **extra,
        }

    def _persist(self):
        result = {
            "outside_period": False,
            "error": None,
            "chunks": [{
                "chunk_start": 0,
                "chunk_end": len(self.source["text_content"]),
                "fragment": self.source["text_content"],
                "user": "{}",
                "value": self.extraction_value,
                "raw": json.dumps(self.extraction_value),
                "model": "atomic-extraction-test",
            }],
        }
        accepted, errors = _persist_extraction_result(
            self.connection, self.run, self.source, "atomic-prompt", object(), result
        )
        self.assertEqual((accepted, errors), (4, 0))

    def test_validator_rejects_missing_parent_metadata_duplicate_atoms_and_bad_dependencies(self):
        missing = {"forecasts": [{"summary": "x", "quote": "x"}], "excluded_statements": []}
        with self.assertRaisesRegex(ValueError, "parent_statement_id"):
            _validate_extraction(missing)
        duplicate = {"forecasts": [dict(item) for item in self.items], "excluded_statements": []}
        duplicate["forecasts"][1]["atomic_id"] = "a1"
        with self.assertRaisesRegex(ValueError, "duplicate atomic_id"):
            _validate_extraction(duplicate)
        bad_dependency = {"forecasts": [dict(item) for item in self.items], "excluded_statements": []}
        bad_dependency["forecasts"][1]["dependencies"] = [
            {"component_id": "missing", "relation": "conditional_on"}
        ]
        with self.assertRaisesRegex(ValueError, "unknown atomic_id"):
            _validate_extraction(bad_dependency)
        parent_as_child = {"forecasts": [dict(item) for item in self.items], "excluded_statements": []}
        duplicate_parent = dict(self.items[0])
        duplicate_parent.update({
            "atomic_id": "whole-parent", "component_index": 5,
            "summary": self.parent_quote, "expected_outcome": self.parent_quote,
            "quote": self.parent_quote,
        })
        parent_as_child["forecasts"].append(duplicate_parent)
        with self.assertRaisesRegex(ValueError, "parent utterance was also returned"):
            _validate_extraction(parent_as_child)

    def test_malformed_llm_response_is_a_recorded_extraction_error(self):
        result = _extract_source_worker(
            self.source, "Example Expert", "2019-01-01", "2021-12-31", "atomic prompt",
            10_000, 0, MalformedExtractionClient(),
        )
        self.assertIn("parent_statement_id", result["error"])
        self.assertEqual(result["chunks"], [])

    def test_compound_utterance_persists_only_atomic_children_and_parent_provenance(self):
        _validate_extraction(self.extraction_value)
        self._persist()
        groups = self.connection.execute("SELECT * FROM forecast_groups").fetchall()
        mentions = self.connection.execute("SELECT * FROM forecast_mentions ORDER BY atomic_index").fetchall()
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(mentions), 4)
        self.assertEqual(groups[0]["parent_quote"], self.parent_quote)
        self.assertEqual(groups[0]["parent_context"], self.parent_context)
        self.assertEqual([row["atomic_id"] for row in mentions], ["a1", "a2", "a3", "a4"])
        self.assertEqual(mentions[1]["condition"], "if the United States strikes Iran")
        self.assertEqual(json.loads(mentions[1]["dependencies_json"]), [
            {"component_id": "a1", "relation": "conditional_on"}
        ])
        self.assertTrue(all(row["group_id"] == groups[0]["id"] for row in mentions))
        self.assertEqual([row["quote"] for row in mentions], [item["quote"] for item in self.items])

    def test_each_atom_is_searched_and_evaluated_separately_parent_is_excluded_from_metrics(self):
        self._persist()
        deduplicate_stage(self.connection, self.run, CompareDifferentClient())
        forecast_rows = self.connection.execute(
            "SELECT f.* FROM forecasts f JOIN forecast_members fm ON fm.forecast_id=f.id "
            "JOIN forecast_mentions m ON m.id=fm.mention_id WHERE m.run_id=? AND f.id=f.canonical_id ORDER BY f.subject",
            (self.run["id"],),
        ).fetchall()
        self.assertEqual(len(forecast_rows), 4)
        self.assertEqual({row["expected_outcome"] for row in forecast_rows}, {
            "strike Iran", "reach $200 per barrel", "collapse"
        })
        self.assertEqual(
            len({tuple(_evaluation_queries("Example Expert", row)) for row in forecast_rows}), 4
        )
        adapter = PerAtomSearchAdapter()
        client = PerAtomEvaluationClient()

        def fetch(url, _config):
            kind = url.rsplit("/", 1)[-1]
            quotes = {
                "strike": "The United States struck Iran in 2024.",
                "oil": "Oil did not reach $200 per barrel by the forecast deadline.",
                "china": "China's economy collapsed in 2025.",
                "eu": "The European Union's economy did not collapse by the forecast deadline.",
            }
            text = quotes[kind]
            return FetchResult(
                text=text, title=f"Record {kind}", author=None, published_at="2025-02-01",
                published_precision="day", language="en", source_type="web", transcript_source=None,
                text_hash=sha256_text(text), final_url=url, extractor="atomic-test",
            )

        with patch("predictor.scoring.fetch_url", side_effect=fetch), redirect_stdout(StringIO()):
            score_stage(self.connection, self.run, test_config(), adapter, client)
        evaluations = self.connection.execute(
            "SELECT e.status FROM evaluations e WHERE e.run_id=?", (self.run["id"],)
        ).fetchall()
        self.assertCountEqual([row["status"] for row in evaluations], [
            "fulfilled", "not_fulfilled", "partially_fulfilled", "unclear"
        ])
        self.assertEqual(self.connection.execute(
            "SELECT COUNT(DISTINCT forecast_id) FROM score_searches WHERE run_id=?", (self.run["id"],)
        ).fetchone()[0], 4)
        self.assertEqual(len(client.requests), 4)
        self.assertTrue(all(len(request["forecast"].get("source_contexts") or []) == 1 for request in client.requests))
        oil_request = next(request for request in client.requests if "reach $200" in request["forecast"]["expected_outcome"])
        oil_context = oil_request["forecast"]["source_contexts"][0]
        oil_id = next(
            row["id"] for row in forecast_rows if row["subject"] == "oil"
        )
        oil_queries = [query for query in adapter.queries if any(
            row["query"] == query for row in self.connection.execute(
                "SELECT query FROM score_searches WHERE run_id=? AND forecast_id=?",
                (self.run["id"], oil_id),
            )
        )]
        self.assertTrue(oil_queries)
        self.assertTrue(any("United States strikes Iran" in query for query in oil_queries))
        self.assertEqual(oil_context["parent_quote"], self.parent_quote)
        self.assertEqual(oil_context["dependencies"], [{"component_id": "a1", "relation": "conditional_on"}])

        metrics = metrics_for_run(self.connection, self.run["id"])
        self.assertEqual(metrics["mentions"], 4)
        self.assertEqual(metrics["unique_forecasts"], 4)
        self.assertEqual(self.connection.execute(
            "SELECT COUNT(*) FROM forecasts WHERE canonical_summary=?", (self.parent_quote,)
        ).fetchone()[0], 0)
        report_forecasts = _run_forecasts(self.connection, self.run["id"])
        self.assertEqual(len(report_forecasts), 4)
        self.assertTrue(all(item["mentions"][0]["parent_quote"] == self.parent_quote for item in report_forecasts))


if __name__ == "__main__":
    unittest.main()
