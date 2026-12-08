from __future__ import annotations

import json
import sqlite3
import unittest
import uuid

from predictor.db import create_or_resume_run, ensure_person, initialize, save_source, utc_now
from predictor.dedup import _candidate_pairs, deduplicate_stage
from predictor.llm import LLMResponse
from predictor.report import _run_forecasts
from predictor.scoring import latest_evaluation_groups, metrics_for_run


class FakeCompareClient:
    configured = True
    model = "dedup-test-model"

    def __init__(self, relation):
        self.relation = relation
        self.requests = []

    def ask_json(self, _prompt, request_text, validator):
        request = json.loads(request_text)
        self.requests.append(request)
        relation = self.relation(request) if callable(self.relation) else self.relation
        dimensions = [
            key for key in (
                "subject", "expected_outcome", "geography", "quantitative_parameters",
                "condition", "deadline", "deadline_date", "horizon",
            )
            if request["forecast_a"].get(key) != request["forecast_b"].get(key)
        ]
        value = {
            "relationship": relation,
            "rationale": f"Test comparison classified as {relation}.",
            "changed_dimensions": dimensions,
        }
        validator(value)
        return LLMResponse(value=value, raw=json.dumps(value), model=self.model)


class SemanticDedupTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        self.person = ensure_person(self.connection, "Example Expert")
        self.run, _ = create_or_resume_run(
            self.connection, self.person, 40, "2026-12-07", "dedup-test"
        )
        self.addCleanup(self.connection.close)

    @staticmethod
    def _row(identifier, subject, outcome, **fields):
        return {
            "id": identifier,
            "canonical_id": identifier,
            "subject": subject,
            "expected_outcome": outcome,
            "topic": fields.get("topic"),
            "geography": fields.get("geography"),
            "condition": fields.get("condition"),
            "quantitative_parameters": fields.get("quantitative_parameters"),
            "deadline": fields.get("deadline"),
            "deadline_date": fields.get("deadline_date"),
            "horizon": fields.get("horizon"),
            "forecast_type": "forecast",
            "summary": fields.get("summary", outcome),
        }

    def _add_mention(self, *, summary, quote, subject, outcome, statement_date,
                     condition=None, deadline=None, deadline_date=None,
                     geography=None, quantitative_parameters=None, horizon=None):
        source = save_source(
            self.connection,
            self.person["id"],
            f"https://source.example/{uuid.uuid4().hex}",
            {"title": f"Source for {summary}", "published_at": "2020-01-01", "published_precision": "day"},
        )
        mention_id = uuid.uuid4().hex
        self.connection.execute(
            """INSERT INTO forecast_mentions(
               id, person_id, run_id, source_id, raw_fragment, summary, quote, statement_date,
               statement_date_precision, date_confidence, date_evidence, subject, expected_outcome,
               condition, geography, quantitative_parameters, topic, deadline, deadline_date,
               horizon, forecast_type, attribution, extraction_status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'day', 0.95, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       'forecast', 'self', 'accepted', ?)""",
            (
                mention_id, self.person["id"], self.run["id"], source["id"], quote,
                summary, quote, statement_date, "date corroborated by original transcript",
                subject, outcome, condition, geography, quantitative_parameters,
                "politics", deadline, deadline_date, horizon, utc_now(),
            ),
        )
        self.connection.commit()
        return mention_id, source["id"]

    def _deduplicate(self, client):
        self.last_client = client
        return deduplicate_stage(
            self.connection,
            self.connection.execute("SELECT * FROM runs WHERE id=?", (self.run["id"],)).fetchone(),
            client,
        )

    def test_user_report_examples_reach_semantic_candidate_comparison(self):
        event_pairs = [
            ("NATO", "will disintegrate", "North Atlantic Alliance", "will cease to exist"),
            ("United States, Canada and Mexico", "unite into one country", "North American Union", "forms"),
            ("Russia, Turkey, Iran, Syria and Iraq", "create a regional alliance", "Russian Federation, Turkey, Iran, Syria and Iraq", "form a coalition"),
            ("United States strikes Iran", "oil rises to 200 dollars per barrel", "attack against Iran by America", "crude oil reaches 200 dollars per barrel"),
            ("Russian forces in Ukraine", "military action begins in February 2022", "Ukraine", "the war starts in February 2022"),
            ("Russia", "becomes a superpower by 2040", "Russian Federation", "achieves superpower status"),
            ("world order", "new world order forms by 2050", "global world order", "a multipolar world order takes shape by 2050"),
            ("coastal cities", "will be flooded in 20 to 30 years", "coastal towns", "will be submerged in 20 to 30 years"),
        ]
        for index, (subject_a, outcome_a, subject_b, outcome_b) in enumerate(event_pairs):
            with self.subTest(event=index):
                rows = [
                    self._row(f"{index}a", subject_a, outcome_a),
                    self._row(f"{index}b", subject_b, outcome_b),
                ]
                pairs = _candidate_pairs(rows, {row["id"] for row in rows})
                self.assertEqual(len(pairs), 1)

    def test_alias_only_nato_pair_is_not_blocked_before_llm(self):
        rows = [
            self._row("nato", "NATO", "will disintegrate"),
            self._row("alliance", "North Atlantic Alliance", "will cease to exist"),
        ]
        pairs = _candidate_pairs(rows, {"nato", "alliance"})
        self.assertEqual([(left["id"], right["id"]) for left, right in pairs], [("alliance", "nato")])

    def test_russian_semantic_aliases_are_normalized(self):
        rows = [
            self._row("ru-nato", "\u041d\u0410\u0422\u041e", "\u0440\u0430\u0441\u043f\u0430\u0434\u0451\u0442"),
            self._row(
                "ru-alliance", "\u0421\u0435\u0432\u0435\u0440\u043e\u0430\u0442\u043b\u0430\u043d\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0439 \u0430\u043b\u044c\u044f\u043d\u0441",
                "\u043f\u0440\u0435\u043a\u0440\u0430\u0442\u0438\u0442 \u0441\u0443\u0449\u0435\u0441\u0442\u0432\u043e\u0432\u0430\u043d\u0438\u0435",
            ),
        ]
        pairs = _candidate_pairs(rows, {row["id"] for row in rows})
        self.assertEqual(len(pairs), 1)

    def test_shared_general_topic_does_not_merge_different_events(self):
        original = self._add_mention(
            summary="France leaves NATO", quote="France will leave NATO", subject="France",
            outcome="leaves NATO", statement_date="2000-01-01",
        )
        version = self._add_mention(
            summary="China invades Taiwan", quote="China will invade Taiwan", subject="China",
            outcome="invades Taiwan", statement_date="2000-01-02",
        )
        self._deduplicate(FakeCompareClient("different"))
        self.assertEqual(
            self.connection.execute("SELECT COUNT(DISTINCT canonical_id) FROM forecasts").fetchone()[0], 2
        )

    def test_empty_structured_fields_use_distinct_summary_fallbacks(self):
        self._add_mention(
            summary="France will leave NATO", quote="France will leave the NATO alliance",
            subject=None, outcome=None, statement_date="1998-01-01",
        )
        self._add_mention(
            summary="China will build a lunar base", quote="China will establish a base on the Moon",
            subject=None, outcome=None, statement_date="1999-01-01",
        )
        unique, merges = self._deduplicate(FakeCompareClient("duplicate"))
        self.assertEqual((unique, merges), (2, 0))
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0], 2)
        self.assertEqual(self.last_client.requests, [])

    def test_alias_duplicate_keeps_all_source_mentions_and_ids(self):
        first = self._add_mention(
            summary="NATO disintegrates", quote="NATO will disintegrate", subject="NATO",
            outcome="will disintegrate", statement_date="1998-01-01",
        )
        second = self._add_mention(
            summary="Atlantic Alliance ceases to exist", quote="The North Atlantic Alliance will cease to exist",
            subject="North Atlantic Alliance", outcome="will cease to exist", statement_date="1999-01-01",
        )
        unique, merges = self._deduplicate(FakeCompareClient("duplicate"))
        self.assertEqual((unique, merges), (1, 1))
        members = self.connection.execute(
            "SELECT mention_id FROM forecast_members ORDER BY mention_id"
        ).fetchall()
        self.assertEqual({row["mention_id"] for row in members}, {first[0], second[0]})
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 2)
        source_urls = {
            row["url"] for row in self.connection.execute("SELECT url FROM sources").fetchall()
        }
        request_sources = {
            mention["url"]
            for request in self.last_client.requests
            for key in ("forecast_a_source_mentions", "forecast_b_source_mentions")
            for mention in request[key]
        }
        self.assertTrue(source_urls <= request_sources)

    def test_changed_deadline_and_condition_are_linked_variants(self):
        original_mention = self._add_mention(
            summary="Oil rises after strike by 2025", quote="If Iran is struck, oil will reach $200 by 2025",
            subject="Iran", outcome="oil reaches 200 dollars per barrel", condition="after a military strike",
            deadline="2025", deadline_date="2025-12-31", statement_date="2010-01-01",
        )
        version_mention = self._add_mention(
            summary="Oil rises after strike by 2030", quote="If Iran is attacked, oil will reach $200 by 2030",
            subject="Iran", outcome="crude oil reaches 200 dollars per barrel", condition="if Iran is attacked",
            deadline="2030", deadline_date="2030-12-31", statement_date="2012-01-01",
        )
        unique, merges = self._deduplicate(FakeCompareClient("variant"))
        self.assertEqual((unique, merges), (2, 0))
        relation = self.connection.execute("SELECT * FROM forecast_relations").fetchone()
        self.assertIsNotNone(relation)
        variant = self.connection.execute("SELECT deadline FROM forecasts WHERE id=?", (relation["forecast_id"],)).fetchone()[0]
        original = self.connection.execute("SELECT deadline FROM forecasts WHERE id=?", (relation["related_forecast_id"],)).fetchone()[0]
        self.assertEqual((variant, original), ("2030", "2025"))
        dimensions = set(json.loads(relation["evidence_json"])["dimensions"])
        self.assertTrue({"deadline", "deadline_date", "condition"} <= dimensions)
        source_mentions = {
            row["mention_id"] for row in self.connection.execute("SELECT mention_id FROM forecast_members")
        }
        self.assertEqual(source_mentions, {original_mention[0], version_mention[0]})

    def test_changed_geography_and_quantity_are_retained_as_variant(self):
        original_mention = self._add_mention(
            summary="Oil reaches 200 in the Persian Gulf", quote="Oil will reach $200 in the Persian Gulf",
            subject="Iran", outcome="oil reaches 200 dollars per barrel", geography="Persian Gulf",
            quantitative_parameters="200 USD per barrel", statement_date="2010-01-01",
        )
        version_mention = self._add_mention(
            summary="Oil reaches 250 worldwide", quote="Oil will reach $250 worldwide",
            subject="Iran", outcome="crude oil reaches 250 dollars per barrel", geography="worldwide",
            quantitative_parameters="250 USD per barrel", statement_date="2012-01-01",
        )
        unique, merges = self._deduplicate(FakeCompareClient("variant"))
        self.assertEqual((unique, merges), (2, 0))
        relation = self.connection.execute("SELECT evidence_json FROM forecast_relations").fetchone()
        dimensions = set(json.loads(relation["evidence_json"])["dimensions"])
        self.assertIn("geography", dimensions)
        self.assertIn("quantitative_parameters", dimensions)
        source_mentions = {
            row["mention_id"] for row in self.connection.execute("SELECT mention_id FROM forecast_members")
        }
        self.assertEqual(source_mentions, {original_mention[0], version_mention[0]})

    def test_conflicting_duplicate_evaluations_surface_as_unclear(self):
        self._add_mention(
            summary="NATO disintegrates", quote="NATO will disintegrate", subject="NATO",
            outcome="will disintegrate", statement_date="1998-01-01",
        )
        self._add_mention(
            summary="Atlantic Alliance ceases to exist", quote="The North Atlantic Alliance will cease to exist",
            subject="North Atlantic Alliance", outcome="will cease to exist", statement_date="1999-01-01",
        )
        self._deduplicate(FakeCompareClient("duplicate"))
        forecasts = self.connection.execute("SELECT * FROM forecasts ORDER BY created_at, id").fetchall()
        statuses = ("fulfilled", "not_fulfilled")
        for index, forecast in enumerate(forecasts):
            self.connection.execute(
                """INSERT INTO evaluations(id, person_id, run_id, forecast_id, as_of, verification_date,
                   temporal_status, status, rationale, confidence, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'verified', ?, ?, 0.9, ?)""",
                (uuid.uuid4().hex, self.person["id"], self.run["id"], forecast["id"],
                 "2026-12-07", "2026-12-07", statuses[index], "Historical evaluation", f"2026-12-0{index + 1}"),
            )
        self.connection.commit()
        groups = latest_evaluation_groups(self.connection, self.run["id"])
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["status_conflict"])
        self.assertEqual(groups[0]["status"], "unclear")
        metrics = metrics_for_run(self.connection, self.run["id"])
        self.assertEqual(metrics["status_counts"]["unclear"], 1)
        self.assertEqual(metrics["mature_n"], 0)
        report_forecast = _run_forecasts(self.connection, self.run["id"])[0]
        self.assertTrue(report_forecast["evaluation_conflict"])
        self.assertEqual(report_forecast["status"], "unclear")


if __name__ == "__main__":
    unittest.main()
