from __future__ import annotations

import json
import sqlite3
import unittest

from predictor.db import create_or_resume_run, ensure_person, initialize, save_source
from predictor.pipeline import _persist_extraction_result, _validate_extraction
from predictor.report import _render
from predictor.scoring import metrics_for_run


class DummyClient:
    model = "speech-act-test"


def forecast_item(parent_id: str, quote: str, *, speech_act="conditional_prediction", condition="") -> dict:
    return {
        "parent_statement_id": parent_id,
        "parent_quote": quote,
        "parent_context": "",
        "atomic_id": f"atom-{parent_id}",
        "component_index": 1,
        "dependencies": [],
        "summary": "Oil is predicted to reach $200 per barrel under the stated condition.",
        "quote": quote,
        "locator": "unknown",
        "statement_date": "",
        "date_evidence": "",
        "date_confidence": 0,
        "forecast_date": "",
        "subject": "oil",
        "topic": "economy",
        "expected_outcome": "reach $200 per barrel",
        "geography": "global",
        "quantitative_parameters": "$200 per barrel",
        "condition": condition,
        "deadline": "",
        "horizon": "",
        "forecast_type": "conditional_scenario",
        "speech_act": speech_act,
        "specificity": "high",
        "verifiability": "verifiable",
        "verifiability_reason": "The quoted price can be checked against market data.",
        "attribution": "self",
    }


class SpeechActTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        self.person = ensure_person(self.connection, "Example Expert")
        self.run, _ = create_or_resume_run(self.connection, self.person, 40, "2026-12-07", "speech-act-test")
        self.addCleanup(self.connection.close)

    def persist(self, quotes: list[str], forecasts: list[dict], excluded: list[dict]):
        source_text = "\n".join(quotes)
        source = save_source(
            self.connection,
            self.person["id"],
            f"https://sources.example/speech-act-{len(quotes)}-{len(source_text)}",
            {"title": "Speech-act test source", "published_at": "2020-01-01", "published_precision": "day"},
        )
        source_data = dict(source)
        source_data.update({"text_content": source_text, "extractor": "html"})
        value = {"forecasts": forecasts, "excluded_statements": excluded}
        result = {
            "outside_period": False,
            "error": None,
            "chunks": [{
                "chunk_start": 0,
                "chunk_end": len(source_text),
                "fragment": source_text,
                "user": "{}",
                "value": value,
                "raw": json.dumps(value, ensure_ascii=False),
                "model": "speech-act-test",
            }],
        }
        _persist_extraction_result(self.connection, self.run, source_data, "speech-act-prompt", DummyClient(), result)
        return source_text

    def test_classifier_requires_nonpredictive_acts_outside_forecasts_array(self):
        item = forecast_item("conditional-oil", "If the United States strikes Iran, oil will reach $200 per barrel.", condition="if the United States strikes Iran")
        _validate_extraction({"forecasts": [item], "excluded_statements": []})

        threat = dict(item, speech_act="threat")
        with self.assertRaisesRegex(ValueError, "non-predictive speech_act"):
            _validate_extraction({"forecasts": [threat], "excluded_statements": []})
        legacy_wish = dict(item, forecast_type="wish")
        with self.assertRaisesRegex(ValueError, "unsupported forecast_type"):
            _validate_extraction({"forecasts": [legacy_wish], "excluded_statements": []})

    def test_promises_calls_threats_rhetoric_present_past_and_judgments_are_audited_but_not_scored(self):
        examples = [
            ("I want to become president.", "wish", "The speaker expresses a wish."),
            ("I will raise pensions next year.", "promise", "This is the speaker's pledge, not an independent prediction."),
            ("Vote for me and support this program.", "call_to_action", "This is an appeal to the audience."),
            ("If you reject our demands, you will feel it at 4 a.m. on February 22.", "threat", "This threatens an action controlled by the speaker."),
            ("This is the final battle for our country!", "rhetorical", "This is rhetorical emphasis without an asserted outcome."),
            ("The economy is currently in recession.", "current_or_past", "This describes the present."),
            ("The government fell in 1991.", "current_or_past", "This describes a past event."),
            ("This policy is foolish and dangerous.", "evaluation", "This is an assessment, not a predicted event."),
            ("If I were president, I would rebuild the country.", "hypothetical", "This is a counterfactual intention."),
        ]
        excluded = [{
            "parent_statement_id": f"p{index}",
            "parent_quote": quote,
            "parent_context": "",
            "quote": quote,
            "locator": "unknown",
            "speech_act": act,
            "exclusion_reason": reason,
            "attribution": "self",
        } for index, (quote, act, reason) in enumerate(examples, 1)]
        value = {"forecasts": [], "excluded_statements": excluded}
        _validate_extraction(value)
        source_text = self.persist([quote for quote, _, _ in examples], [], excluded)

        rows = self.connection.execute("SELECT * FROM excluded_statements ORDER BY speech_act, quote").fetchall()
        self.assertEqual(len(rows), len(examples))
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM forecast_mentions").fetchone()[0], 0)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0], 0)
        self.assertEqual(metrics_for_run(self.connection, self.run["id"])["unique_forecasts"], 0)
        self.assertTrue(all(row["quote"] in source_text for row in rows))
        self.assertTrue(all(row["exclusion_reason"] for row in rows))

        report = _render(self.connection, self.run, [])
        self.assertIn("Исключённые речевые акты", report)
        self.assertIn("you will feel it at 4 a.m.", report)

    def test_objective_conditional_scenario_is_retained_as_a_forecast_with_condition(self):
        quote = "If the United States strikes Iran, oil will reach $200 per barrel."
        item = forecast_item("oil-if-strike", quote, condition="If the United States strikes Iran")
        _validate_extraction({"forecasts": [item], "excluded_statements": []})
        self.persist([quote], [item], [])
        mention = self.connection.execute("SELECT * FROM forecast_mentions").fetchone()
        self.assertIsNotNone(mention)
        self.assertEqual(mention["speech_act"], "conditional_prediction")
        self.assertEqual(mention["condition"], "If the United States strikes Iran")
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM excluded_statements").fetchone()[0], 0)

    def test_warning_or_trend_with_an_asserted_outcome_remains_eligible(self):
        warning_quote = "I warn you that the coastal road will flood next spring."
        trend_quote = "Oil prices will likely continue rising over the next year."
        warning = forecast_item("warning-flood", warning_quote, speech_act="warning_prediction", condition="")
        warning["forecast_type"] = "warning"
        warning["subject"] = "coastal road"
        warning["expected_outcome"] = "flood next spring"
        trend = forecast_item("trend-oil", trend_quote, speech_act="trend_prediction", condition="")
        trend["forecast_type"] = "trend"
        trend["subject"] = "oil prices"
        trend["expected_outcome"] = "continue rising"
        _validate_extraction({"forecasts": [warning, trend], "excluded_statements": []})
        self.persist([warning_quote, trend_quote], [warning, trend], [])
        rows = self.connection.execute("SELECT speech_act FROM forecast_mentions ORDER BY speech_act").fetchall()
        self.assertEqual([row["speech_act"] for row in rows], ["trend_prediction", "warning_prediction"])

    def test_legacy_wish_or_opinion_rows_are_preserved_as_exclusions_instead_of_silently_dropped(self):
        quote = "I hope our country becomes the strongest in the world."
        item = forecast_item("legacy-wish", quote, speech_act="wish")
        item["forecast_type"] = "wish"
        self.persist([quote], [item], [])
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM forecast_mentions").fetchone()[0], 0)
        row = self.connection.execute("SELECT speech_act, quote FROM excluded_statements").fetchone()
        self.assertEqual(row["speech_act"], "wish")
        self.assertEqual(row["quote"], quote)

    def test_ambiguous_threat_like_claim_can_be_retained_as_uncertain_not_as_forecast(self):
        quote = "Something terrible will happen if you do not listen."
        item = {
            "parent_statement_id": "uncertain-threat",
            "parent_quote": quote,
            "parent_context": "",
            "quote": quote,
            "locator": "unknown",
            "speech_act": "uncertain",
            "exclusion_reason": "The utterance may be a threat or rhetorical flourish; the future event is not specified.",
            "attribution": "self",
        }
        _validate_extraction({"forecasts": [], "excluded_statements": [item]})
        self.persist([quote], [], [item])
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM forecast_mentions").fetchone()[0], 0)
        self.assertEqual(self.connection.execute("SELECT speech_act FROM excluded_statements").fetchone()[0], "uncertain")


if __name__ == "__main__":
    unittest.main()
