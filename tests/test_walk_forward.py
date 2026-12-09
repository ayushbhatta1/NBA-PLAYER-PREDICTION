import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from predictions import evaluate, sim_model, xgb_model
from predictions.walk_forward import inner_validation_split, snapshot_is_as_of, walk_forward_splits


def _toy_dates():
    dates = (["2025-01-0%d" % d for d in range(1, 4) for _ in range(30)]  # historical
             + ["2026-03-0%d" % d for d in range(1, 6) for _ in range(20)])  # graded
    sources = ["historical"] * 90 + ["graded"] * 100
    # backfill rows on and after graded days must only ever train later folds
    dates += ["2026-03-02"] * 10 + ["2026-03-05"] * 10
    sources += ["backfill"] * 20
    return np.array(dates), np.array(sources)


class WalkForwardSplitTest(unittest.TestCase):
    def test_training_rows_strictly_precede_test_day(self):
        dates, sources = _toy_dates()
        folds = list(walk_forward_splits(dates, sources, min_train=1, min_test=1))
        self.assertEqual([d for d, _, _ in folds], ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"])
        for test_date, train, test in folds:
            self.assertTrue((dates[train] < test_date).all())
            self.assertTrue((dates[test] == test_date).all())
            self.assertTrue((sources[test] == "graded").all())
            self.assertFalse((train & test).any())

    def test_inner_validation_uses_latest_training_dates(self):
        dates, sources = _toy_dates()
        _, train, _ = list(walk_forward_splits(dates, sources, min_train=1, min_test=1))[-1]
        fit, val = inner_validation_split(train, dates, frac=0.1)
        self.assertTrue(val.any() and fit.any())
        self.assertFalse((fit & val).any())
        self.assertEqual((fit | val).sum(), train.sum())
        self.assertLess(max(dates[fit]), min(dates[val]))

    def test_single_date_window_has_no_validation(self):
        train = np.array([True, True, False])
        fit, val = inner_validation_split(train, ["2026-01-01"] * 3)
        self.assertIsNone(val)
        self.assertTrue((fit == train).all())

    def test_season_snapshot_only_used_for_later_games(self):
        self.assertFalse(snapshot_is_as_of("2026-03-10", "2026-03-20"))
        self.assertFalse(snapshot_is_as_of("2026-03-20", "2026-03-20"))
        self.assertTrue(snapshot_is_as_of("2026-03-21", "2026-03-20"))
        self.assertFalse(snapshot_is_as_of("2026-03-21", None))


class NoFutureFeaturesTest(unittest.TestCase):
    def test_rolling_features_ignore_games_on_or_after_date(self):
        games = [{"pts": float(i), "home": i % 2, "numMinutes": 30.0 + i} for i in range(20)]
        idx = 15
        before = xgb_model._compute_rolling(games, "pts", idx, 10.5)
        future = [dict(g) for g in games]
        for g in future[idx:]:
            g.update(pts=999.0, home=1 - g["home"], numMinutes=0.0)
        self.assertEqual(before, xgb_model._compute_rolling(future, "pts", idx, 10.5))

    def test_cv_never_shows_test_day_to_the_model(self):
        dates, sources = _toy_dates()
        rng = np.random.default_rng(0)
        X = rng.normal(size=(len(dates), len(xgb_model.FEATURE_COLS)))
        y = (X[:, 0] + rng.normal(scale=0.5, size=len(dates)) > 0).astype(int)
        seen = []
        real = xgb_model.XGBClassifier

        class Recording(real):
            def fit(self, X_fit, y_fit, **kw):
                seen.append([X_fit] + [e[0] for e in kw.get("eval_set", [])])
                return super().fit(X_fit, y_fit, **kw)

        with patch.object(xgb_model, "XGBClassifier", Recording), contextlib.redirect_stdout(io.StringIO()):
            folds = xgb_model.walk_forward_cv(X, y, list(dates), sources=list(sources))
        self.assertEqual(len(folds), 4)
        for fold, arrays in zip(folds, seen):
            test_rows = {r.tobytes() for r in X[dates == fold["test_date"]]}
            for arr in arrays:
                self.assertTrue(test_rows.isdisjoint(r.tobytes() for r in arr))


class ReproducibilityTest(unittest.TestCase):
    def test_simulation_is_deterministic(self):
        logs = [12, 18, 25, 9, 30, 22, 17, 14, 28, 20, 16]
        a = sim_model._draw_samples(np.array(logs, dtype=float), 500)
        np.random.seed(123)  # global RNG state must not matter
        b = sim_model._draw_samples(np.array(logs, dtype=float), 500)
        self.assertTrue(np.array_equal(a, b))


class EvaluateCommandTest(unittest.TestCase):
    def test_bundled_board_report(self):
        report = evaluate.evaluate()
        self.assertEqual(report["dates"], ["2026-03-29"])
        day = report["days"]["2026-03-29"]
        self.assertEqual(day["n"], 775)
        self.assertAlmostEqual(day["pick_accuracy"], 448 / 775)
        self.assertAlmostEqual(day["baselines"]["always_under_accuracy"], 0.5884, places=4)
        self.assertAlmostEqual(day["probabilities"]["constant_0.5"]["brier"], 0.25)
        self.assertNotIn("prior_days_hit_rate", day["probabilities"])

    def test_prior_rate_baseline_uses_earlier_days_only(self):
        rows = {
            "2026-01-01": [{"direction": "UNDER", "result": "HIT"}] * 3 + [{"direction": "OVER", "result": "MISS"}],
            "2026-01-02": [{"direction": "OVER", "result": "HIT"}, {"direction": "OVER", "result": "MISS"}],
        }
        with patch.object(evaluate, "load_graded", return_value=rows):
            report = evaluate.evaluate()
        prior = report["days"]["2026-01-02"]["probabilities"]["prior_days_hit_rate"]
        self.assertAlmostEqual(prior["mean_prob"], 0.75)
        self.assertAlmostEqual(report["days"]["2026-01-02"]["baselines"]["always_over_accuracy"], 0.5)
        self.assertIn("All graded days", evaluate.format_report(report))


if __name__ == "__main__":
    unittest.main()
