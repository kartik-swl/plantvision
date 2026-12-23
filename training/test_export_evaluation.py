import csv
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.export_evaluation import main, write_classification_report


class ClassificationReportTests(unittest.TestCase):
    def test_zero_support_writes_zero_weighted_averages(self) -> None:
        per_class = {
            "unseen": {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
            }
        }

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "classification_report.csv"
            write_classification_report(report_path, per_class)

            with report_path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))

        weighted_average = next(row for row in rows if row["class"] == "weighted avg")
        self.assertEqual(weighted_average["precision"], "0.000000")
        self.assertEqual(weighted_average["recall"], "0.000000")
        self.assertEqual(weighted_average["f1-score"], "0.000000")

    def test_empty_class_metrics_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "classification_report.csv"
            with self.assertRaisesRegex(ValueError, "at least one class"):
                write_classification_report(report_path, {})
            self.assertFalse(report_path.exists())

    def test_missing_metrics_explains_how_to_generate_them(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.json"
            stderr = io.StringIO()
            arguments = [
                "export_evaluation.py",
                "--metrics",
                str(missing_path),
            ]
            with patch.object(sys, "argv", arguments):
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        main()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("python training/train_mango.py", stderr.getvalue())
        self.assertIn("--metrics", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
