import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from predictions.backtesting import board_experiment as e
from predictions.config import Settings


def prop(player, line, prob=0.7):
    return {"player": player, "stat": "pts", "line": line, "direction": "OVER", "season_avg": 17, "ensemble_prob": prob}


def boxes(points):
    return [{"id": "game", "starts_at": "2026-03-31T23:00:00Z",
             "players": [{"name": name, "team": "BOS", "stats": {"pts": value} if value is not None else None}
                         for name, value in points.items()]}]


class BoardExperimentTest(unittest.TestCase):
    def test_reference_holdout_coverage(self):
        result = e.run()
        self.assertEqual(result["training_n"], 1354)
        metrics = result["pooled_holdout"]
        self.assertEqual(metrics["ridge_logistic"]["n"], 485)
        self.assertEqual(metrics["archived_picks"]["actual_over"], 226)
        self.assertIsNone(metrics["market"])
        self.assertLess(metrics["ridge_logistic"]["accuracy"], metrics["always_under"]["accuracy"])

    def test_grade_ignores_future_fields_and_does_not_guess(self):
        row = prop("Example A.", 10)
        row.update(result="HIT", actual=99, projection_error=42)
        board = [row, prop("Example B", 10), prop("Unknown", 2), prop("Example D", 3)]
        games = boxes({"Example A": 6, "Example B": 10, "Example D": None})
        rows, counts = e.join_day(board, games)
        self.assertEqual(rows[0][0], 0)
        self.assertEqual(counts, {"included": 1, "push": 1, "unmatched_or_ambiguous": 1, "dnp": 1})
        with self.assertRaises(ValueError):
            e.join_day([row, row], games)
        self.assertEqual(e.join_day([row], games + games)[1], {"unmatched_or_ambiguous": 1})

    def test_market_prices_have_matching_line_and_earlier_time(self):
        player = prop("Example A", 5)
        quote = {**player, "over_decimal": 1.8, "under_decimal": 2.2, "observed_at": "2026-03-31T22:00Z"}
        games = boxes({"Example A": 8})
        rows, _ = e.join_day([player], games, [quote])
        self.assertAlmostEqual(rows[0][4], 0.55)
        for patch in ({"observed_at": games[0]["starts_at"]}, {"observed_at": "invalid"}, {"line": 6}, {"over_decimal": 1}):
            self.assertIsNone(e.join_day([player], games, [{**quote, **patch}])[0][0][4])

    def test_holdout_label_changes_never_change_fit(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            dev, test = "2026-03-29", "2026-03-31"
            config = json.loads((e.BUNDLE / "protocol.json").read_text())
            config.update(development=[dev], holdout=[test])
            (bundle / "protocol.json").write_text(json.dumps(config))
            for date in (dev, test):
                directory = bundle / date
                directory.mkdir()
                (directory / f"{date}_full_board.json").write_text(json.dumps([prop("A", 10), prop("B", 15)]))
            results = []
            for value in (14, 1):
                (bundle / "final-boxes.json").write_text(json.dumps({dev: boxes({"A": 14, "B": 11}),
                                                                    test: boxes({"A": value, "B": 12})}))
                results.append(e.run(bundle, bundle))
            np.testing.assert_equal(results[0]["coefficients_intercept_first"], results[1]["coefficients_intercept_first"])
            self.assertNotEqual(results[0]["pooled_holdout"]["archived_picks"], results[1]["pooled_holdout"]["archived_picks"])
            (bundle / "protocol.json").write_text(json.dumps({**config, "holdout": [dev]}))
            with self.assertRaises(ValueError):
                e.run(bundle, bundle)

    def test_placeholder_disables_api_credentials(self):
        self.assertIsNone(Settings.from_env({"SGO_API_KEY": " API_ key "}, []).sgo_api_key)
