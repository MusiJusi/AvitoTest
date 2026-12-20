import contextlib
import io
import subprocess
import unittest
from unittest.mock import patch

from price import reproduce


class ReproductionTests(unittest.TestCase):
    def test_preview_needs_no_data_or_gpu(self):
        output = io.StringIO()
        with patch("sys.argv", ["reproduce", "all", "--dry-run"]), \
                patch("subprocess.run") as run, contextlib.redirect_stdout(output):
            reproduce.main()
        run.assert_not_called()
        plan = output.getvalue()
        self.assertIn("price.refine --split val", plan)
        self.assertIn("price.refine --split test", plan)
        self.assertTrue(plan.strip().endswith(
            "price.metric test.csv artifacts/stage7/test/final/answer.csv --check-only"))

    def test_failed_stage_stops_assembly(self):
        error = subprocess.CalledProcessError(1, "qsubmission")
        with patch("sys.argv", ["reproduce", "assemble"]), \
                patch("pathlib.Path.is_file", return_value=True), \
                patch("subprocess.run", side_effect=error) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                reproduce.main()
        self.assertEqual(run.call_count, 1)
        self.assertTrue(run.call_args.kwargs["check"])
