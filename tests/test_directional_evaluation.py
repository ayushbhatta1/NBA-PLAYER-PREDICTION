import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from predictions import daily_pipeline, eval_metrics as evaluation


class DirectionalEvaluationTest(unittest.TestCase):
    def test_two_class_matrix_and_baselines(self):
        rows = [
            {"direction": direction, "result": result, "stat": "PTS"}
            for direction, result in [
                ("OVER", "HIT"), ("OVER", "MISS"), ("UNDER", "HIT"),
                ("UNDER", "MISS"), ("UNDER", "MISS"), ("UNDER", "MISS"),
                ("UNDER", "DNP"), ("OVER", "PUSH"), ("SKIP", "HIT"),
            ]
        ]
        classification = evaluation.compute_classification_metrics(rows)
        metrics = classification["overall"]
        self.assertEqual(metrics["n"], 6)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.25)
        self.assertEqual(metrics["f1"], 0.3333)
        self.assertEqual(classification["always_under_accuracy"], 0.3333)
        self.assertEqual(classification["always_over_accuracy"], 0.6667)
        cm = evaluation.compute_confusion_matrix(rows)["overall"]
        self.assertEqual(cm["matrix"], [[1, 1], [3, 1]])
        self.assertEqual(cm["labels"], ["UNDER", "OVER"])
        self.assertEqual(evaluation.compute_macro_f1(rows)["macro_f1"], 0.3333)

    def test_single_direction_and_empty_grades(self):
        rows = [{"direction": "UNDER", "result": "HIT"}]
        self.assertEqual(evaluation.compute_macro_f1(rows)["macro_f1"], 1)
        self.assertEqual(evaluation.compute_classification_metrics(rows)["overall"]["recall"], 0)
        self.assertIn("error", evaluation.compute_classification_metrics([]))

    def test_archived_board_report_and_versioned_tracker(self):
        date = "2026-03-29"
        archive = Path(evaluation.PRED_DIR) / date / "v4_graded_775_lines.json"
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / date
            target.mkdir()
            (target / archive.name).write_bytes(archive.read_bytes())
            tracker = Path(tmp) / "logs" / "eval_tracker.json"
            with patch.object(evaluation, "PRED_DIR", tmp), patch.object(
                evaluation, "TRACKER_PATH", str(tracker)
            ), contextlib.redirect_stdout(io.StringIO()):
                evaluation.evaluate_date(date)
                evaluation.print_tracker_summary()

            report = json.loads((target / "eval_metrics.json").read_text())
            self.assertEqual(report["n_graded"], 775)
            self.assertEqual(report["confusion_matrix"]["overall"]["matrix"], [[430, 26], [301, 18]])
            self.assertEqual(report["classification"]["overall"]["recall"], 0.0564)
            self.assertEqual(report["classification"]["always_under_accuracy"], 0.5884)
            self.assertEqual(json.loads(tracker.read_text())[date]["classification_version"], 2)

    def test_pipeline_preserves_board_path_with_spaces(self):
        board = "sample boards/today.json"
        with patch.object(daily_pipeline.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            daily_pipeline.run_board("2026-03-29", board)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIsInstance(call.args[0], list)
            self.assertEqual(call.args[0][-1], board)
            self.assertFalse(call.kwargs.get("shell", False))
