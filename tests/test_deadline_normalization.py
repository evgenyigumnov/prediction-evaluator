from __future__ import annotations

import unittest

from predictor.normalize import normalize_deadline_date
from predictor.scoring import _deadline_status


class DeadlineNormalizationTests(unittest.TestCase):
    statement_date = "1998-06-09"

    def test_relative_year_phrases_use_verified_original_statement_date(self):
        phrases = [
            "\u0447\u0435\u0440\u0435\u0437 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430",
            "\u0432 \u0442\u0435\u0447\u0435\u043d\u0438\u0435 2 \u043b\u0435\u0442",
            "\u0432 \u0431\u043b\u0438\u0436\u0430\u0439\u0448\u0438\u0435 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430",
            "within two years",
            "in the next 2 years",
        ]
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                self.assertEqual(
                    normalize_deadline_date(self.statement_date, "day", phrase),
                    "2000-06-09",
                )

    def test_month_duration_and_ranges_use_the_upper_bound(self):
        self.assertEqual(
            normalize_deadline_date(self.statement_date, "day", "within five months"),
            "1998-11-09",
        )
        self.assertEqual(
            normalize_deadline_date(self.statement_date, "day", "\u0447\u0435\u0440\u0435\u0437 20\u201330 \u043b\u0435\u0442"),
            "2028-06-09",
        )

    def test_explicit_year_date_and_named_date(self):
        cases = [
            ("by 2040", "2040"),
            ("not later than 2012", "2012"),
            ("\u043d\u0435 \u043f\u043e\u0437\u0434\u043d\u0435\u0435 2012 \u0433\u043e\u0434\u0430", "2012"),
            ("\u0434\u043e 19 \u0441\u0435\u043d\u0442\u044f\u0431\u0440\u044f 2023", "2023-09-19"),
        ]
        for phrase, expected in cases:
            with self.subTest(phrase=phrase):
                self.assertEqual(normalize_deadline_date(None, "unknown", phrase), expected)

    def test_next_spring_and_end_of_decade(self):
        self.assertEqual(
            normalize_deadline_date(self.statement_date, "day", "\u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0435\u0439 \u0432\u0435\u0441\u043d\u043e\u0439"),
            "1999-05-31",
        )
        self.assertEqual(
            normalize_deadline_date(self.statement_date, "day", "\u0434\u043e \u043a\u043e\u043d\u0446\u0430 \u0434\u0435\u0441\u044f\u0442\u0438\u043b\u0435\u0442\u0438\u044f"),
            "1999",
        )

    def test_relative_deadline_requires_verified_statement_date(self):
        self.assertIsNone(normalize_deadline_date(None, "unknown", "\u0432 \u0431\u043b\u0438\u0436\u0430\u0439\u0448\u0438\u0435 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430"))
        self.assertIsNone(normalize_deadline_date("1998", "year", "\u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0435\u0439 \u0432\u0435\u0441\u043d\u043e\u0439"))

    def test_statement_relative_two_year_forecast_is_mature_after_2000(self):
        deadline = normalize_deadline_date(self.statement_date, "day", "\u0432 \u0431\u043b\u0438\u0436\u0430\u0439\u0448\u0438\u0435 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430")
        forecast = {"deadline_date": deadline, "deadline": "\u0432 \u0431\u043b\u0438\u0436\u0430\u0439\u0448\u0438\u0435 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430"}
        self.assertEqual(deadline, "2000-06-09")
        self.assertEqual(_deadline_status(forecast, "2000-06-09"), "deadline_not_reached")
        self.assertEqual(_deadline_status(forecast, "2000-06-10"), "deadline_passed")

    def test_reduced_deadlines_remain_open_through_their_last_day(self):
        self.assertEqual(_deadline_status({"deadline_date": "2000", "deadline": None}, "2000-12-31"), "deadline_not_reached")
        self.assertEqual(_deadline_status({"deadline_date": "2000", "deadline": None}, "2001-01-01"), "deadline_passed")
        self.assertEqual(_deadline_status({"deadline_date": "2000-06", "deadline": None}, "2000-06-30"), "deadline_not_reached")
        self.assertEqual(_deadline_status({"deadline_date": "2000-06", "deadline": None}, "2000-07-01"), "deadline_passed")

    def test_unknown_and_future_deadline_states_are_distinct(self):
        self.assertEqual(_deadline_status({"deadline_date": None, "deadline": None}, "2026-12-07"), "deadline_unknown")
        self.assertEqual(_deadline_status({"deadline_date": "2040", "deadline": "by 2040"}, "2026-12-07"), "deadline_not_reached")


if __name__ == "__main__":
    unittest.main()
