"""Synthetic-fixture regressions for the points measurement slice. No real data, no network."""

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from predictions.points_slice import evaluate as ev
from predictions.points_slice import explain, forecast_log
from predictions.points_slice.__main__ import main
from predictions.points_slice.contract import (
    Availability, Event, Feature, MarketRules, MarketSnapshot, Outcome, Quote, validate,
)
from predictions.points_slice.dataset import settle_snapshot

TIP = "2030-01-10T00:00:00Z"
BEFORE = "2030-01-09T18:00:00Z"
AFTER = "2030-01-10T01:00:00Z"
PROTOCOL = {"holdout_dates": [], "min_test_n_per_fold": 200, "bootstrap": {"replicates": 200, "seed": 1},
            "fee": {"rate": 0.07}}


def snap(player="playera", line=20.5, game="g1", date="2030-01-09", tip=TIP, at=BEFORE, snapshot="s1",
         status=None, minutes=30.0, quote=None, outcome=None, p=0.55, season=21.0, l10=20.0):
    feats = (Feature("season_avg", season, at, "board.json"), Feature("l10_avg", l10, at, "board.json"),
             Feature("archived_p_over", p, at, "board.json"))
    return MarketSnapshot(
        market_id=f"nba-pts:{game}:{player}", snapshot_id=snapshot, date=date, event=Event(game, tip, "test"),
        player=player, player_display=player, line=line, rules=MarketRules("test venue", "test box"),
        available_at=at, availability_source="test", availability_verified=True, source_file="board.json",
        availability=Availability(status, minutes, at, "injuries.json"), features=feats, quote=quote,
        outcome=outcome)


def game(points, gid="g1"):
    return [{"id": gid, "starts_at": TIP, "players": [
        {"name": n, "team": "AAA", "stats": None if v is None else {"pts": v}} for n, v in points.items()]}]


class ContractTest(unittest.TestCase):
    def test_rejects_feature_and_quote_at_or_after_tip(self):
        late_feature = snap(at=TIP)
        late_quote = snap(player="b", quote=Quote(0.4, 0.44, 0.55, 0.6, AFTER, "kalshi-general-v1"))
        result = validate([late_feature, late_quote, snap(player="c")])
        reasons = sorted(r["reason"] for r in result.rejected)
        self.assertEqual(reasons, ["feature_not_available_before_tip", "quote_observed_after_tip"])
        self.assertEqual([s.player for s in result.accepted], ["c"])

    def test_rejects_outcome_present_at_forecast_time(self):
        result = validate([snap(outcome=Outcome("OVER", 25, "final", "box"))])
        self.assertEqual(result.rejected[0]["reason"], "outcome_present_at_forecast")

    def test_duplicate_rejected_and_revision_keeps_first_seen(self):
        first = snap(line=20.5)
        result = validate([first, snap(line=20.5), snap(line=21.5), snap(line=21.5, snapshot="s2")])
        self.assertEqual(result.counts()["rejected_duplicate_snapshot"], 1)
        self.assertEqual(result.revisions, [{"market_id": first.market_id, "snapshot_id": "s1",
                                             "kept_line": 20.5, "rejected_line": 21.5}])
        self.assertEqual([(s.snapshot_id, s.line) for s in result.accepted], [("s1", 20.5), ("s2", 21.5)])


class SettlementTest(unittest.TestCase):
    def test_over_under_push_and_voids(self):
        box = game({"playera": 21, "playerb": 20, "playerc": None, "playerd": 10})
        self.assertEqual(settle_snapshot(snap(line=20.5), box).result, "OVER")
        self.assertEqual(settle_snapshot(snap(player="playerd", line=20.5), box).result, "UNDER")
        push = settle_snapshot(snap(player="playerb", line=20.0), box)
        self.assertEqual((push.result, push.actual_points), ("PUSH", 20.0))
        self.assertEqual(settle_snapshot(snap(player="playerc"), box).reason, "dnp")
        self.assertEqual(settle_snapshot(snap(player="nobody"), box).reason, "not_in_final_box")
        self.assertEqual(settle_snapshot(snap(game="postponed"), box).reason, "postponed_or_missing_game")


class ForecastLogTest(unittest.TestCase):
    def test_freeze_future_slate_and_detect_tamper(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            now = datetime(2030, 1, 9, 20, tzinfo=timezone.utc)
            forecast_log.freeze(log, snap(), 0.55, "m1", now=now)
            forecast_log.freeze(log, snap(player="b"), 0.40, "m1", now=now)
            records = forecast_log.read(log)
            self.assertIsNone(forecast_log.verify_chain(records))
            forecast_log.check_for_settlement(records)
            lines = log.read_text().splitlines()
            tampered = json.loads(lines[0])
            tampered["p_over"] = 0.9
            log.write_text(json.dumps(tampered) + "\n" + lines[1] + "\n")
            self.assertIn("content hash mismatch", forecast_log.verify_chain(forecast_log.read(log)))
            with self.assertRaises(ValueError):
                forecast_log.check_for_settlement(forecast_log.read(log))
            with self.assertRaises(ValueError):
                forecast_log.freeze(log, snap(player="c"), 0.5, "m1", now=now)

    def test_refuses_late_forecast(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            with self.assertRaises(ValueError):
                forecast_log.freeze(log, snap(), 0.55, "m1", now=datetime(2030, 1, 10, 1, tzinfo=timezone.utc))
            # A late record written by hand must still be refused at settlement.
            body = {"seq": 0, "market_id": "m", "snapshot_id": "s", "tip_utc": TIP, "inputs": {},
                    "inputs_hash": forecast_log.digest({}), "model_version": "m1", "p_over": 0.5,
                    "created_at": AFTER, "prev_hash": forecast_log.GENESIS}
            log.write_text(json.dumps({**body, "hash": forecast_log.digest(body)}) + "\n")
            with self.assertRaisesRegex(ValueError, "at or after tip"):
                forecast_log.check_for_settlement(forecast_log.read(log))

    def test_cli_settle_refuses_broken_log(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            forecast_log.freeze(log, snap(), 0.55, "m1", now=datetime(2030, 1, 9, tzinfo=timezone.utc))
            log.write_text(log.read_text().replace('"p_over":0.55', '"p_over":0.65'))
            self.assertEqual(main(["settle", "--log", str(log), "--out", str(Path(tmp) / "x.json")]), 2)


def slate(date, game_ids, n_per_game, over_every=2):
    rows = []
    for gi, gid in enumerate(game_ids):
        for i in range(n_per_game):
            over = (i + gi) % over_every == 0
            rows.append(snap(player=f"p{gid}{i}", game=gid, date=date, line=20.5, season=22.0 if over else 19.0,
                             outcome=Outcome("OVER" if over else "UNDER", 25 if over else 15, "final", "box")))
    return rows


class EvaluationTest(unittest.TestCase):
    def test_walk_forward_never_mixes_a_game(self):
        rows, _ = ev.cohort(slate("2030-01-01", ["a", "b"], 3) + slate("2030-01-02", ["c"], 3))
        for _, train, test in ev.walk_forward_folds(rows):
            self.assertFalse({r["game"] for r in train} & {r["game"] for r in test})
        rows.append({**rows[0], "date": "2030-01-02"})
        with self.assertRaisesRegex(ValueError, "more than one date"):
            ev.walk_forward_folds(rows)

    def test_fee_and_fill_on_synthetic_book(self):
        book = Quote(over_bid=0.40, over_ask=0.44, under_bid=0.56, under_ask=0.60, observed_at=BEFORE,
                     fee_model_id="kalshi-general-v1")
        self.assertEqual(ev.fee(0.44), 0.02)  # 0.07 * 0.44 * 0.56 = 0.017248 -> 0.02
        self.assertEqual(ev.fee(0.50, contracts=10), 0.18)  # 0.175 -> 0.18
        trade = ev.paper_trade(0.55, book, "OVER")
        self.assertEqual((trade["side"], trade["fill_price"], trade["fee"]), ("OVER", 0.44, 0.02))
        self.assertAlmostEqual(trade["pnl"], 1 - 0.44 - 0.02)
        self.assertAlmostEqual(ev.paper_trade(0.55, book, "UNDER")["pnl"], -0.46)
        self.assertIsNone(ev.paper_trade(0.45, book, "OVER"))  # edge below ask + fee on both sides

    def test_market_baseline_uses_ask_not_mid(self):
        book = Quote(0.40, 0.44, 0.50, 0.60, BEFORE, "kalshi-general-v1")
        self.assertAlmostEqual(ev.market_p_over(book), 0.44 / 1.04)
        mid = ((0.40 + 0.44) / 2) / ((0.40 + 0.44) / 2 + (0.50 + 0.60) / 2)
        self.assertNotAlmostEqual(ev.market_p_over(book), mid)
        self.assertIsNone(ev.market_p_over(Quote(0.4, 0.44, None, None, BEFORE, "x")))

    def test_small_folds_give_no_reliable_signal_and_no_pnl(self):
        snaps = slate("2030-01-01", ["a", "b", "c"], 10) + slate("2030-01-02", ["d", "e", "f"], 10)
        report = ev.run(snaps, PROTOCOL)
        self.assertEqual(report["label"], ev.DIAGNOSTIC_LABEL)
        self.assertEqual(report["paper_pnl"], ev.NO_PNL)
        self.assertEqual(report["folds"][1]["market_ask_devig"], ev.NO_MARKET)
        for comp in report["pooled_comparisons_vs_base_rate"].values():
            self.assertTrue(comp["verdict"].startswith(ev.NO_SIGNAL))
        self.assertTrue(ev.verdict([250, 300], [-0.01, 0.002], 200).startswith(ev.NO_SIGNAL))
        self.assertFalse(ev.verdict([250, 300], [-0.01, -0.002], 200).startswith(ev.NO_SIGNAL))

    def test_push_void_and_unverified_are_counted_not_dropped(self):
        snaps = slate("2030-01-01", ["a"], 4)
        snaps.append(replace(snap(player="push", game="a", date="2030-01-01"),
                             outcome=Outcome("PUSH", 20.5, "final", "box")))
        snaps.append(replace(snap(player="dnp", game="a", date="2030-01-01"),
                             outcome=Outcome("VOID", None, "dnp", "box")))
        snaps.append(replace(snap(player="late", game="a", date="2030-01-01"), availability_verified=False))
        _, counts = ev.cohort(snaps)
        self.assertEqual(counts["2030-01-01"], {"included": 4, "push": 1, "void_dnp": 1,
                                                "excluded_availability_unverified": 1})

    def test_holdout_refused_without_pre_tip_frozen_forecasts(self):
        snaps = slate("2030-01-01", ["a", "b"], 5) + slate("2030-01-09", ["c"], 5)
        protocol = {**PROTOCOL, "holdout_dates": ["2030-01-09"]}
        with self.assertRaises(ev.HoldoutRefused):
            ev.run(snaps, protocol)
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            now = datetime(2030, 1, 9, 12, tzinfo=timezone.utc)
            for s in snaps[10:]:
                forecast_log.freeze(log, replace(s, outcome=None), 0.5, "m1", now=now)
            report = ev.run(snaps, protocol, forecast_log.read(log))
            self.assertEqual(report["folds"][1]["label"], "holdout")
            self.assertIn("frozen_log_p_over", report["folds"][1]["models"])


class ExplainTest(unittest.TestCase):
    def test_lists_changes_with_sources_and_flags_conflict(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            now = datetime(2030, 1, 9, 12, tzinfo=timezone.utc)
            forecast_log.freeze(log, snap(status=None, minutes=30.0), 0.55, "m1", now=now)
            forecast_log.freeze(log, snap(status="Out", minutes=28.0, snapshot="s2"), 0.52, "m1", now=now)
            out = explain.explain(forecast_log.read(log), snap().market_id)
            changed = {c["input"]: c for c in out["changes"]}
            self.assertEqual(set(changed), {"availability.injury_status", "availability.expected_minutes"})
            self.assertEqual(changed["availability.injury_status"]["source_after"], "injuries.json")
            self.assertEqual(out["conflicts"][0]["conflict"], "injury status OUT but expected_minutes > 0")
            numbers = {0.55, 0.52, 30.0, 28.0}
            for c in out["changes"]:
                self.assertTrue(c["before"] in numbers | {None} and c["after"] in numbers | {"Out"})


if __name__ == "__main__":
    unittest.main()
