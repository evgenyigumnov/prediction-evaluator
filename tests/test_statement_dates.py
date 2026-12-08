from __future__ import annotations

import json
import sqlite3
import unittest

from predictor.db import create_or_resume_run, ensure_person, initialize, save_source, set_person_death_date, utc_now
from predictor.dedup import _first_confirmed
from predictor.discovery import _serialize_spoken_date_evidence
from predictor.normalize import is_definitely_before, is_not_after
from predictor.pipeline import (
    _contemporaneous_statement_date,
    _date_evidence_matches,
    _persist_extraction_result,
)
from predictor.report import _run_forecasts
from predictor.scoring import _temporal_precedence_verified, metrics_for_run


class FakeClient:
    model = "date-test-model"


class StatementDateTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        self.person = ensure_person(
            self.connection, "Example Expert", death_date="2022-04-06"
        )
        self.run, _ = create_or_resume_run(
            self.connection, self.person, 40, "2026-12-07", "test"
        )
        self.addCleanup(self.connection.close)

    def _persist(
        self,
        text: str,
        item: dict,
        *,
        published_at: str = "2026-04-25",
        source_metadata: dict | None = None,
    ):
        metadata = {
            "title": "Source",
            "published_at": published_at,
            "published_precision": "day",
            **(source_metadata or {}),
        }
        source = save_source(
            self.connection,
            self.person["id"],
            f"https://sources.example/{len(text)}-{len(item)}",
            metadata,
        )
        source_data = dict(source)
        source_data.update({"text_content": text, "extractor": "html"})
        quote = item["quote"]
        result = {
            "outside_period": False,
            "error": None,
            "chunks": [{
                "chunk_start": 0,
                "chunk_end": len(text),
                "fragment": text,
                "user": "{}",
                "value": {"forecasts": [item]},
                "raw": "{}",
                "model": "date-test-model",
            }],
        }
        _persist_extraction_result(
            self.connection, self.run, source_data, "prompt", FakeClient(), result
        )
        return self.connection.execute(
            "SELECT * FROM forecast_mentions WHERE source_id=?", (source["id"],)
        ).fetchone()

    @staticmethod
    def _item(quote: str, **fields) -> dict:
        return {
            "summary": "The expert predicts a future event.",
            "quote": quote,
            "attribution": "self",
            "forecast_type": "forecast",
            "statement_date": "",
            "date_evidence": "",
            **fields,
        }

    def test_archival_posthumous_publication_does_not_become_statement_date(self):
        text = "He said: the event will happen."
        row = self._persist(text, self._item("the event will happen"))
        self.assertIsNone(row["statement_date"])
        self.assertEqual(row["date_confidence"], 0)

    def test_retrospective_source_date_after_outcome_is_not_pre_event_proof(self):
        self.assertFalse(
            _temporal_precedence_verified(
                "2022-07-01", None, 0, ["2026-04-25"], "2022-04-06"
            )
        )
        retrospective_evidence = json.dumps({
            "basis": "source_text_quote",
            "quote": "Interview dated 1998-06-09.",
        })
        self.assertFalse(
            _temporal_precedence_verified(
                "2020-01-01", "1998-06-09", 0.95, ["2026-04-25"],
                "2022-04-06", retrospective_evidence,
            )
        )
        self.assertTrue(
            _temporal_precedence_verified(
                "2020-01-01", None, 0, ["2019-12-31"], "2022-04-06"
            )
        )
        self.assertTrue(is_definitely_before("1998-06-09", "2000-03-26"))

    def test_unknown_original_date_remains_unknown_despite_publication_date(self):
        text = "He said: the event will happen."
        row = self._persist(text, self._item("the event will happen"), published_at="2026-04-25")
        self.assertIsNone(row["statement_date"])
        self.assertEqual(row["date_precision"], "unknown")
        self.assertLess(row["date_confidence"], 0.8)

    def test_publication_date_quote_is_not_statement_date(self):
        text = "Published in 2012. The expert predicts an event."
        row = self._persist(
            text,
            self._item(
                "The expert predicts an event.",
                statement_date="2012",
                date_evidence="Published in 2012.",
            ),
            published_at="2012-04-25",
        )
        self.assertIsNone(row["statement_date"])
        self.assertIsNone(row["forecast_date"])
        self.assertLess(row["date_confidence"], 0.8)
        self.assertEqual(json.loads(row["date_evidence"])["status"], "unverified_retrospective_candidate")

    def test_extraction_normalizes_relative_deadline_from_verified_statement_date(self):
        text = "Interview date: 1998-06-09. The situation will worsen in the next two years."
        row = self._persist(
            text,
            self._item(
                "The situation will worsen in the next two years.",
                statement_date="1998-06-09",
                date_evidence="Interview date: 1998-06-09.",
                deadline="",
                horizon="in the next two years",
            ),
            published_at="1998-06-10",
        )
        self.assertEqual(row["statement_date"], "1998-06-09")
        self.assertEqual(row["deadline"], "")
        self.assertEqual(row["horizon"], "in the next two years")
        self.assertEqual(row["deadline_date"], "2000-06-09")

    def test_relative_deadline_is_not_anchored_to_retrospective_publication_date(self):
        row = self._persist(
            "He said: the event will happen within two years.",
            self._item("the event will happen within two years", horizon="within two years"),
            published_at="2026-04-25",
        )
        self.assertIsNone(row["statement_date"])
        self.assertIsNone(row["deadline_date"])

    def test_statement_date_after_death_is_rejected(self):
        text = "Interview date: 2026-04-22. He said: the event will happen."
        row = self._persist(
            text,
            self._item(
                "the event will happen",
                statement_date="2026-04-22",
                date_evidence="Interview date: 2026-04-22.",
            ),
        )
        self.assertIsNone(row["statement_date"])
        self.assertEqual(row["date_confidence"], 0)
        self.assertIn("rejected_after_death", row["date_evidence"])

    def test_setting_death_date_invalidates_existing_later_statement_date(self):
        mention = self._persist(
            "Interview date: 2021-06-01. He said: the event will happen.",
            self._item(
                "the event will happen",
                statement_date="2021-06-01",
                date_evidence="Interview date: 2021-06-01.",
            ),
            published_at="2021-06-02",
        )
        forecast_id = "forecast-death-date-update"
        self.connection.execute(
            """INSERT INTO forecasts(id,person_id,dedup_key,canonical_id,canonical_summary,created_at)
               VALUES(?,?,?,?,?,?)""",
            (forecast_id, self.person["id"], forecast_id, forecast_id, "Claim", utc_now()),
        )
        self.connection.execute(
            """INSERT INTO forecast_members(forecast_id,mention_id,dedup_basis,first_mention_date,
               date_precision,earliest_verified_statement_date,date_confidence,date_evidence,added_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (forecast_id, mention["id"], "test", "2021-06-01", "day", "2021-06-01", 0.95, "{}", utc_now()),
        )
        self.connection.commit()

        set_person_death_date(self.connection, self.person["id"], "2020-12-31")

        invalidated = self.connection.execute(
            "SELECT statement_date,forecast_date,date_confidence,date_evidence FROM forecast_mentions WHERE id=?",
            (mention["id"],),
        ).fetchone()
        member = self.connection.execute(
            "SELECT earliest_verified_statement_date,date_confidence FROM forecast_members WHERE forecast_id=?",
            (forecast_id,),
        ).fetchone()
        self.assertIsNone(invalidated["statement_date"])
        self.assertIsNone(invalidated["forecast_date"])
        self.assertEqual(invalidated["date_confidence"], 0)
        self.assertIsNone(member["earliest_verified_statement_date"])
        self.assertEqual(member["date_confidence"], 0)

    def test_explicit_predeath_date_with_matching_source_evidence_is_accepted(self):
        text = "Interview date: 1998-06-09. He said: the event will happen."
        row = self._persist(
            text,
            self._item(
                "the event will happen",
                statement_date="1998-06-09",
                date_evidence="Interview date: 1998-06-09.",
            ),
            published_at="1998-06-10",
        )
        self.assertEqual(row["statement_date"], "1998-06-09")
        self.assertEqual(row["forecast_date"], "1998-06-09")
        self.assertGreaterEqual(row["date_confidence"], 0.8)

    def test_imported_spoken_date_requires_matching_quote_in_fetched_text(self):
        quote = "Recording date: 1998-06-09."
        row = self._persist(
            f"{quote} He said: the event will happen.",
            self._item("the event will happen"),
            source_metadata={
                "spoken_at": "1998-06-09",
                "spoken_precision": "day",
                "spoken_date_confidence": 0.95,
                "spoken_date_evidence": quote,
            },
            published_at="1998-06-10",
        )
        self.assertEqual(row["statement_date"], "1998-06-09")
        evidence = json.loads(row["date_evidence"])
        self.assertEqual(evidence["basis"], "contemporaneous_source_quote")
        self.assertEqual(evidence["quote"], quote)

    def test_retrospective_claim_stays_unverified_and_cannot_anchor_deadline_or_dedup(self):
        text = "In 2004, he said the economy would collapse within five years."
        row = self._persist(
            text,
            self._item(
                text,
                statement_date="2004",
                date_evidence="In 2004, he said",
                deadline="within five years",
                horizon="within five years",
            ),
            published_at="2026-04-25",
        )
        self.assertIsNone(row["statement_date"])
        self.assertIsNone(row["forecast_date"])
        self.assertLess(row["date_confidence"], 0.8)
        self.assertIsNone(row["deadline_date"])
        evidence = json.loads(row["date_evidence"])
        self.assertEqual(evidence["status"], "unverified_retrospective_candidate")
        self.assertEqual(evidence["candidate_date"], "2004")

        forecast_id = "forecast-retrospective-date"
        self.connection.execute(
            """INSERT INTO forecasts(id,person_id,dedup_key,canonical_id,canonical_summary,created_at)
               VALUES(?,?,?,?,?,?)""",
            (forecast_id, self.person["id"], forecast_id, forecast_id, "Economy collapse", utc_now()),
        )
        self.connection.execute(
            """INSERT INTO forecast_members(forecast_id,mention_id,dedup_basis,first_mention_date,
               date_precision,earliest_verified_statement_date,date_confidence,date_evidence,added_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (forecast_id, row["id"], "test", None, "unknown", None, 0.4, row["date_evidence"], utc_now()),
        )
        self.connection.commit()
        self.assertEqual(_first_confirmed(self.connection, forecast_id), (None, "unknown", 0.0, None))

    def test_authenticated_archival_primary_artifact_can_prove_date_after_publication(self):
        quote = "Recording date: 1998-06-09."
        row = self._persist(
            f"{quote} He said: the event will happen.",
            self._item("the event will happen"),
            published_at="2026-04-25",
            source_metadata={
                "spoken_at": "1998-06-09",
                "spoken_precision": "day",
                "spoken_date_confidence": 0.99,
                "spoken_date_evidence": json.dumps({
                    "basis": "authenticated_primary_artifact",
                    "quote": quote,
                    "provenance": "Archive collection ABC, item 123",
                }),
            },
        )
        self.assertEqual(row["statement_date"], "1998-06-09")
        self.assertTrue(
            _temporal_precedence_verified(
                "2020-01-01", row["statement_date"], row["date_confidence"],
                ["2026-04-25"], "2022-04-06", row["date_evidence"],
            )
        )

    def test_authenticated_archive_proof_survives_conflicting_extraction_candidate(self):
        archive_quote = "Archival recording date: 1998-06-09."
        text = f"{archive_quote} In 2004, he said the event would happen."
        row = self._persist(
            text,
            self._item(
                "the event would happen",
                statement_date="2004",
                date_evidence="In 2004, he said",
            ),
            published_at="2026-04-25",
            source_metadata={
                "spoken_at": "1998-06-09",
                "spoken_precision": "day",
                "spoken_date_confidence": 0.99,
                "spoken_date_evidence": json.dumps({
                    "basis": "authenticated_primary_artifact",
                    "quote": archive_quote,
                    "provenance": "Archive collection ABC, item 123",
                }),
            },
        )
        self.assertEqual(row["statement_date"], "1998-06-09")
        evidence = json.loads(row["date_evidence"])
        self.assertEqual(evidence["basis"], "authenticated_primary_artifact")
        self.assertEqual(evidence["candidate_date"], "2004")
        self.assertEqual(evidence["candidate_status"], "unverified_retrospective_candidate")
        self.assertEqual(
            evidence["verified_source_date_evidence"]["basis"],
            "authenticated_primary_artifact",
        )
        self.assertTrue(
            _temporal_precedence_verified(
                "2020-01-01", row["statement_date"], row["date_confidence"],
                ["2026-04-25"], "2022-04-06", row["date_evidence"],
            )
        )

    def test_imported_structured_primary_provenance_is_preserved(self):
        payload = {
            "basis": "authenticated_primary_artifact",
            "quote": "Recording date: 1998-06-09.",
            "provenance": "Archive collection ABC, item 123",
        }
        self.assertEqual(json.loads(_serialize_spoken_date_evidence(payload)), payload)

    def test_imported_spoken_date_is_rejected_when_evidence_does_not_match_date_or_text(self):
        for index, (evidence, text) in enumerate([
            ("The source says this was recorded in 2001.", "Recorded in 1998. He said the event will happen."),
            ("Recording date: 1998-06-09.", "No date is present. He said the event will happen."),
            (json.dumps({
                "basis": "authenticated_primary_artifact",
                "quote": "Recording date: 1998-06-09.",
            }), "Recording date: 1998-06-09. He said the event will happen."),
        ]):
            row = self._persist(
                f"{text} #{index}",
                self._item("the event will happen"),
                source_metadata={
                    "spoken_at": "1998-06-09",
                    "spoken_precision": "day",
                    "spoken_date_confidence": 0.95,
                    "spoken_date_evidence": evidence,
                },
            )
            self.assertIsNone(row["statement_date"])
            self.assertLess(row["date_confidence"], 0.8)

    def test_legacy_publication_fallback_is_not_reported_as_verified_statement_date(self):
        source = save_source(
            self.connection,
            self.person["id"],
            "https://sources.example/legacy-publication",
            {"title": "Retrospective", "published_at": "2026-04-25", "published_precision": "day"},
        )
        forecast_id, mention_id = "forecast-legacy", "mention-legacy"
        self.connection.execute(
            """INSERT INTO forecasts(id,person_id,dedup_key,canonical_id,canonical_summary,created_at)
               VALUES(?,?,?,?,?,?)""",
            (forecast_id, self.person["id"], "legacy", forecast_id, "Historical claim", utc_now()),
        )
        self.connection.execute(
            """INSERT INTO forecast_mentions(id,person_id,run_id,source_id,raw_fragment,summary,quote,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (mention_id, self.person["id"], self.run["id"], source["id"], "claim", "Historical claim", "claim", utc_now()),
        )
        self.connection.execute(
            """INSERT INTO forecast_members(forecast_id,mention_id,dedup_basis,first_mention_date,
               date_precision,added_at) VALUES(?,?,?,?,?,?)""",
            (forecast_id, mention_id, "legacy", "2026-04-25", "day", utc_now()),
        )
        self.connection.commit()
        report_item = _run_forecasts(self.connection, self.run["id"])[0]
        self.assertIsNone(report_item["first_date"])
        self.assertNotEqual(report_item["first_date_basis"], "дата публикации источника")

    def test_migration_preserves_legacy_candidate_without_marking_it_verified(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.execute(
            """CREATE TABLE forecast_mentions(
               id TEXT PRIMARY KEY, run_id TEXT, source_id TEXT,
               forecast_date TEXT, date_precision TEXT NOT NULL DEFAULT 'unknown')"""
        )
        connection.execute(
            "INSERT INTO forecast_mentions(id,run_id,source_id,forecast_date,date_precision) VALUES(?,?,?,?,?)",
            ("legacy", "r", "s", "2026-04-25", "day"),
        )
        initialize(connection)
        migrated = connection.execute(
            "SELECT forecast_date,statement_date,date_confidence FROM forecast_mentions WHERE id='legacy'"
        ).fetchone()
        self.assertEqual(migrated["forecast_date"], "2026-04-25")
        self.assertIsNone(migrated["statement_date"])
        self.assertEqual(migrated["date_confidence"], 0)
        connection.close()

    def test_coefficient_denominators_exclude_temporally_unverified_outcomes(self):
        source = save_source(
            self.connection, self.person["id"], "https://sources.example/metrics", {}
        )
        for index, (status, temporal_status) in enumerate(
            [("fulfilled", "unverified"), ("not_fulfilled", "verified")]
        ):
            forecast_id, mention_id = f"forecast-{index}", f"mention-{index}"
            self.connection.execute(
                """INSERT INTO forecasts(id,person_id,dedup_key,canonical_id,canonical_summary,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (forecast_id, self.person["id"], f"key-{index}", forecast_id, "Claim", utc_now()),
            )
            self.connection.execute(
                """INSERT INTO forecast_mentions(id,person_id,run_id,source_id,raw_fragment,summary,quote,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (mention_id, self.person["id"], self.run["id"], source["id"], "claim", "Claim", "claim", utc_now()),
            )
            self.connection.execute(
                "INSERT INTO forecast_members(forecast_id,mention_id,dedup_basis,added_at) VALUES(?,?,?,?)",
                (forecast_id, mention_id, "test", utc_now()),
            )
            self.connection.execute(
                """INSERT INTO evaluations(id,person_id,run_id,forecast_id,as_of,verification_date,
                   outcome_date,temporal_status,status,rationale,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (f"eval-{index}", self.person["id"], self.run["id"], forecast_id,
                 self.run["as_of"], self.run["as_of"], "2020-01-01", temporal_status,
                 status, "test", utc_now()),
            )
        self.connection.commit()
        metrics = metrics_for_run(self.connection, self.run["id"])
        self.assertEqual(metrics["status_counts"]["fulfilled"], 1)
        self.assertEqual(metrics["temporal_unverified"], 1)
        self.assertEqual(metrics["strict_success_numerator"], 0)
        self.assertEqual(metrics["strict_success_denominator"], 1)
        self.assertEqual(metrics["mature_n"], 1)

    def test_date_interval_comparison_requires_strict_precedence(self):
        self.assertFalse(is_definitely_before("2000", "2000-03-26"))
        self.assertTrue(is_not_after("2022-03", "2022-04-06"))
        self.assertFalse(_date_evidence_matches("1998-06-09", "day", "the statement was in 2004"))
        self.assertTrue(_date_evidence_matches("2012-04", "month", "interview in April 2012"))
        self.assertTrue(_date_evidence_matches("2012-04", "month", "интервью в апреле 2012 года"))
        self.assertTrue(_contemporaneous_statement_date("1998-06-09", "day", "1998-06-10"))
        self.assertFalse(_contemporaneous_statement_date("1998-06-09", "day", "1998-06-08"))
        self.assertFalse(_contemporaneous_statement_date("1998-06", "month", "1998-06-30"))
        self.assertTrue(_contemporaneous_statement_date("2004", "year", "2004-06-01"))
        self.assertFalse(_contemporaneous_statement_date("2004", "year", "2005-01-01"))


if __name__ == "__main__":
    unittest.main()
