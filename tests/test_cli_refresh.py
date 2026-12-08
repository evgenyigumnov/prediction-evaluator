from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from predictor.cli import _parser, _resolve_run, main
from predictor.config import AppConfig
from predictor.db import connect, initialize, mark_stage


class CliRefreshTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize(self.connection)
        self.addCleanup(self.connection.close)

    @staticmethod
    def _args(*extra: str):
        return _parser().parse_args([
            "evaluate",
            "--person", "Example Expert",
            "--years", "40",
            "--as-of", "2026-12-07",
            *extra,
        ])

    def test_refresh_creates_a_new_matching_run_while_default_resumes(self):
        first = _resolve_run(self._args(), self.connection)
        resumed = _resolve_run(self._args(), self.connection)

        self.assertEqual(first["id"], resumed["id"])

        refreshed = _resolve_run(self._args("--refresh"), self.connection)

        self.assertNotEqual(first["id"], refreshed["id"])
        self.assertEqual(first["person_id"], refreshed["person_id"])
        self.assertEqual(first["years"], refreshed["years"])
        self.assertEqual(first["as_of"], refreshed["as_of"])
        run_count = self.connection.execute(
            "SELECT COUNT(*) FROM runs WHERE person_id=? AND years=? AND as_of=?",
            (first["person_id"], first["years"], first["as_of"]),
        ).fetchone()[0]
        self.assertEqual(run_count, 2)

    def test_evaluate_refresh_creates_one_run_and_all_stages_use_its_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            database_path = temp_path / "cli.sqlite"
            config = AppConfig(values={
                "paths": {
                    "database": str(database_path),
                    "sources": str(temp_path / "sources"),
                    "imports": str(temp_path / "imports"),
                    "reports": str(temp_path / "reports"),
                },
                "pipeline": {},
            })
            processed: list[tuple[str, str]] = []

            class Client:
                configured = False

                def __init__(self, _config):
                    pass

            def stage_stub(stage_name: str, result):
                def run_stage(connection, run, *_args, **_kwargs):
                    processed.append((stage_name, run["id"]))
                    mark_stage(connection, run["id"], stage_name, "complete")
                    return result
                return run_stage

            with (
                patch("predictor.cli.load_config", return_value=config),
                patch("predictor.cli.build_adapter", return_value=object()),
                patch("predictor.cli.OpenAICompatibleClient", Client),
                patch("predictor.cli.discover_stage", stage_stub("discover", 0)),
                patch("predictor.cli.ingest_stage", stage_stub("ingest", (0, 0))),
                patch("predictor.cli.extract_stage", stage_stub("extract", (0, 0))),
                patch("predictor.cli.deduplicate_stage", stage_stub("deduplicate", (0, 0))),
                patch("predictor.cli.score_stage", stage_stub("score", (0, 0))),
                redirect_stdout(StringIO()),
            ):
                result = main([
                    "evaluate",
                    "--person", "Refresh E2E Expert",
                    "--years", "40",
                    "--as-of", "2026-12-07",
                    "--refresh",
                ])

            self.assertEqual(result, 0)
            self.assertEqual([name for name, _run_id in processed], [
                "discover", "ingest", "extract", "deduplicate", "score",
            ])
            processed_ids = {run_id for _name, run_id in processed}
            self.assertEqual(len(processed_ids), 1)

            persisted = connect(database_path)
            try:
                runs = persisted.execute(
                    "SELECT id FROM runs WHERE years=40 AND as_of='2026-12-07'"
                ).fetchall()
                self.assertEqual(len(runs), 1)
                self.assertEqual({row["id"] for row in runs}, processed_ids)
                self.assertEqual(
                    persisted.execute("SELECT status FROM runs WHERE id=?", (runs[0]["id"],)).fetchone()[0],
                    "complete",
                )
            finally:
                persisted.close()


if __name__ == "__main__":
    unittest.main()
