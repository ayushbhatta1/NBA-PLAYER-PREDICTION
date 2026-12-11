"""Offline tests for EV math, board parsing, grading, SGO extraction and Kelly sizing."""
import json
import math
import sys
import types

import pytest

from predictions import ev_optimizer as ev
from predictions import grade_results, parse_board
from predictions.parlay_engine import _kelly_fraction
from predictions.sgo_client import SGOClient


# ---------------------------------------------------------------- ev_optimizer
def test_parlay_ev_empty_legs_is_zero():
    out = ev.compute_parlay_ev([])
    assert out['parlay_ev'] == 0.0 and out['leg_count'] == 0 and out['parlay_odds'] == 1.0


def test_parlay_ev_multiplies_probs_and_odds():
    legs = [{'prob': 0.6, 'odds': 1.9}, {'prob': 0.55, 'odds': 2.0}]
    out = ev.compute_parlay_ev(legs)
    p, o = 0.6 * 0.55, 1.9 * 2.0
    assert out['parlay_prob'] == pytest.approx(p)
    assert out['parlay_odds'] == pytest.approx(o)
    assert out['parlay_ev'] == pytest.approx(p * o - 1, abs=1e-4)
    assert out['leg_count'] == 2
    assert out['is_positive_ev'] == (p * o > 1)


def test_parlay_ev_correlation_adjustment_clamped():
    legs = [{'prob': 0.5, 'odds': 2.0}]
    assert ev.compute_parlay_ev(legs, 0.1)['parlay_prob'] == ev.compute_parlay_ev(legs, 0.5)['parlay_prob']
    assert ev.compute_parlay_ev(legs, 9.0)['parlay_prob'] == ev.compute_parlay_ev(legs, 1.5)['parlay_prob']
    assert ev.compute_parlay_ev(legs, 1.2)['parlay_prob'] == pytest.approx(0.6)


def test_parlay_prob_capped_at_099():
    out = ev.compute_parlay_ev([{'prob': 0.95, 'odds': 1.5}], corr_adjustment=1.5)
    assert out['parlay_prob'] == 0.99


def test_implied_prob():
    assert ev.compute_implied_prob(2.0) == 0.5
    assert ev.compute_implied_prob(1.0) == 1.0
    assert ev.compute_implied_prob(0.5) == 1.0


@pytest.mark.parametrize("over,under", [(1.91, 1.91), (1.5, 2.8), (2.4, 1.6)])
def test_fair_prob_two_sided_sums_to_one(over, under):
    total = ev.compute_fair_prob(over, under) + ev.compute_fair_prob(under, over)
    assert total == pytest.approx(1.0)


def test_fair_prob_even_market_is_half_and_one_sided_removes_vig():
    assert ev.compute_fair_prob(1.91, 1.91) == pytest.approx(0.5)
    one = ev.compute_fair_prob(1.91)
    assert one == pytest.approx((1 / 1.91) / (1 + ev.STANDARD_VIG))
    assert one < ev.compute_implied_prob(1.91)
    assert ev.compute_fair_prob(1.01) <= 0.99


def test_find_book_edge():
    out = ev.find_book_edge(0.62, 1.91)
    fair = (1 / 1.91) / (1 + ev.STANDARD_VIG / 2)
    assert out['edge_pct'] == pytest.approx((0.62 - fair) * 100, abs=0.01)
    assert out['beats_vig'] is True and out['is_value_bet'] is True
    low = ev.find_book_edge(0.45, 1.91)
    assert low['edge_pct'] < 0 and low['beats_vig'] is False and low['is_value_bet'] is False


# ---------------------------------------------------------------- parse_board
TSV = (
    "LeBron James\tLAL @ BOS\tpts\t25.5\tHigher 1.5x\tLower 1.9x\n"
    "LeBron James\tLAL @ BOS\tfantasy\t40.5\tHigher 1.8x\n"
    "Jayson Tatum\tBOS vs LAL\treb\tabc\tHigher 1.8x\n"
    "short\tline\n"
    "Jayson Tatum\tBOS vs LAL\tast\t5.5\tHigher 1.8x\tLower 2.1x\n"
)


def test_tsv_skips_bad_stats_and_non_numeric_lines():
    props = parse_board.parse_board_tsv(TSV)
    assert [(p['player'], p['stat']) for p in props] == [('LeBron James', 'pts'), ('Jayson Tatum', 'ast')]
    lebron, tatum = props
    assert lebron['multiplier'] == 1.9 and tatum['multiplier'] == 1.8
    assert lebron['game'] == 'LAL@BOS' and lebron['team'] == 'LAL'
    assert tatum['game'] == 'LAL@BOS' and tatum['team'] == 'BOS'


def test_parse_board_detects_tsv_and_drops_zero_lines():
    raw = TSV + "Zero Guy\tLAL @ BOS\tpts\t0\tHigher 1.8x\n"
    props = parse_board.parse_board(raw)
    assert props == parse_board.parse_board_tsv(TSV)


def test_parse_board_detects_web_format():
    raw = ("header\nathlete or team avatar\nLeBron James\nLAL @ BOS\n25.5\nPoints\n"
           "Higher\n1.5x\nLower\n1.9x\n")
    props = parse_board.parse_board(raw)
    assert props == [{'player': 'LeBron James', 'team': 'LAL', 'game': 'LAL@BOS',
                      'stat': 'pts', 'line': 25.5, 'multiplier': 1.9}]


def test_parse_board_falls_back_to_multiline_format():
    raw = "Jayson Tatum\nSF - BOS\nBOS @ NYK\nPoints\n27.5 Points\n1.87x\n2.1x\n"
    props = parse_board.parse_board(raw)
    assert props == [{'player': 'Jayson Tatum', 'team': 'BOS', 'game': 'BOS@NYK',
                      'stat': 'pts', 'line': 27.5, 'multiplier': 1.87}]


def test_deduplicate_keeps_multiplier_closest_to_187():
    base = {'player': 'A', 'stat': 'pts'}
    props = [{**base, 'line': 20.5, 'multiplier': 1.5},
             {**base, 'line': 22.5, 'multiplier': 1.85},
             {**base, 'line': 24.5, 'multiplier': 2.3},
             {'player': 'B', 'stat': 'reb', 'line': 7.5, 'multiplier': None}]
    out = parse_board.deduplicate_props(props)
    assert len(out) == 2
    assert next(p for p in out if p['player'] == 'A')['line'] == 22.5


def test_deduplicate_without_multipliers_picks_middle_line():
    props = [{'player': 'A', 'stat': 'pts', 'line': v, 'multiplier': None} for v in (24.5, 20.5, 22.5)]
    assert parse_board.deduplicate_props(props)[0]['line'] == 22.5


# ---------------------------------------------------------------- grade_results
def test_grade_date_skip_dnp_push_and_strict_hits(tmp_path, monkeypatch):
    actuals = {('Over Hit', 'pts'): 30, ('Over Miss', 'pts'): 20, ('Under Hit', 'reb'): 4,
               ('Pusher', 'pts'): 25, ('Under Miss', 'reb'): 9}
    preds = [
        {'player': 'Over Hit', 'stat': 'pts', 'line': 25.5, 'direction': 'OVER', 'tier': 'A', 'projection': 28},
        {'player': 'Over Miss', 'stat': 'pts', 'line': 25.5, 'direction': 'OVER', 'tier': 'A', 'projection': 26},
        {'player': 'Under Hit', 'stat': 'reb', 'line': 6.5, 'direction': 'UNDER', 'tier': 'B', 'projection': 5},
        {'player': 'Under Miss', 'stat': 'reb', 'line': 6.5, 'direction': 'UNDER', 'tier': 'B', 'projection': 5},
        {'player': 'Pusher', 'stat': 'pts', 'line': 25, 'direction': 'OVER', 'tier': 'A', 'projection': 99},
        {'player': 'Skipped', 'stat': 'pts', 'line': 10, 'direction': 'SKIP', 'tier': 'A'},
        {'player': 'Errored', 'stat': 'pts', 'line': 10, 'direction': 'OVER', 'tier': 'A', 'error': 'x'},
        {'player': 'Benched', 'stat': 'pts', 'line': 10, 'direction': 'OVER', 'tier': 'A', 'projection': 12},
    ]
    pfile = tmp_path / 'preds.json'
    pfile.write_text(json.dumps(preds))

    fetcher = types.SimpleNamespace(get_box_scores=lambda d: {'non-empty': True})
    monkeypatch.setitem(sys.modules, 'analyze_v3', types.SimpleNamespace(get_fetcher=lambda: fetcher))
    monkeypatch.setitem(sys.modules, 'eval_metrics', types.SimpleNamespace())  # import of evaluate_date fails
    monkeypatch.setattr(grade_results, '__file__', str(tmp_path / 'grade_results.py'))
    monkeypatch.setattr(grade_results, '_update_accuracy_log', lambda *a: None)
    monkeypatch.setattr(grade_results, '_find_actual',
                        lambda player, stat, acts, team=None: actuals.get((player, stat)))

    out = grade_results.grade_date('2026-01-01', predictions_file=str(pfile))
    by_player = {r['player']: r['result'] for r in out['results']}
    assert by_player == {'Over Hit': 'HIT', 'Over Miss': 'MISS', 'Under Hit': 'HIT', 'Under Miss': 'MISS',
                         'Pusher': 'PUSH', 'Skipped': 'SKIP', 'Errored': 'SKIP', 'Benched': 'DNP'}
    s = out['summary']
    assert (s['graded'], s['hits'], s['misses']) == (4, 2, 2)
    # Push excluded from tier/stat counts and from MAE (its projection error of 74 would dominate).
    assert s['by_tier']['A']['total'] == 2
    assert s['mae'] == pytest.approx((2 + 6 + 1 + 4) / 4, abs=0.05)
    assert (tmp_path / '2026-01-01' / 'v4_graded_4_lines.json').exists()


def test_grade_exact_integer_line_is_push_not_hit_or_miss(tmp_path, monkeypatch):
    preds = [{'player': 'P', 'stat': 'pts', 'line': 20, 'direction': 'UNDER', 'tier': 'A', 'projection': 18}]
    pfile = tmp_path / 'p.json'
    pfile.write_text(json.dumps(preds))
    fetcher = types.SimpleNamespace(get_box_scores=lambda d: {'x': 1})
    monkeypatch.setitem(sys.modules, 'analyze_v3', types.SimpleNamespace(get_fetcher=lambda: fetcher))
    monkeypatch.setitem(sys.modules, 'eval_metrics', types.SimpleNamespace())
    monkeypatch.setattr(grade_results, '__file__', str(tmp_path / 'g.py'))
    monkeypatch.setattr(grade_results, '_update_accuracy_log', lambda *a: None)
    monkeypatch.setattr(grade_results, '_find_actual', lambda *a, **k: 20)
    s = grade_results.grade_date('2026-01-02', predictions_file=str(pfile))['summary']
    assert (s['graded'], s['hits'], s['misses'], s['under_accuracy']) == (0, 0, 0, 0)


# ---------------------------------------------------------------- sgo_client
def _event(odds):
    return {'eventID': 'E1', 'teams': {'home': {'names': {'short': 'BOS'}}, 'away': {'names': {'short': 'LAL'}}},
            'status': {'startsAt': '2026-01-01T00:00:00Z'}, 'odds': odds}


@pytest.fixture
def sgo():
    return SGOClient(api_key='k')


def test_extract_player_props_fallback_and_skips(sgo):
    odds = {
        'points-A_1_NBA-game-ou-over': {'playerID': 'A_1_NBA', 'statID': 'points', 'fairOverUnder': '25.5'},
        'rebounds-B_1_NBA-game-ou-over': {'playerID': 'B_1_NBA', 'statID': 'rebounds', 'bookOverUnder': '7.5',
                                          'byBookmaker': {'fd': {'overUnder': '8'}, 'dk': {}}},
        'points-all-game-ou-over': {'statID': 'points', 'fairOverUnder': '220.5'},
        'turnovers-C_1_NBA-game-ou-over': {'playerID': 'C_1_NBA', 'statID': 'turnovers', 'fairOverUnder': '2.5'},
        'points-D_1_NBA-game-ou-under': {'playerID': 'D_1_NBA', 'statID': 'points', 'fairOverUnder': '9.5'},
        'points-E_1_NBA-game-ou-over': {'playerID': 'E_1_NBA', 'statID': 'points'},
    }
    props = sgo.extract_player_props([_event(odds)])
    assert {p['player_id']: (p['stat'], p['line']) for p in props} == {
        'A_1_NBA': ('pts', 25.5), 'B_1_NBA': ('reb', 7.5)}
    b = next(p for p in props if p['player_id'] == 'B_1_NBA')
    assert b['book_lines'] == {'fd': 8.0} and b['game'] == 'LAL@BOS'


def test_extract_player_props_keeps_numeric_zero_line(sgo):
    # Regression: a numeric 0 fair line was falsy and the prop was dropped / fell back to the book line.
    odds = {'blocks-A_1_NBA-game-ou-over': {'playerID': 'A_1_NBA', 'statID': 'blocks',
                                            'fairOverUnder': 0, 'bookOverUnder': 0.5},
            'steals-B_1_NBA-game-ou-over': {'playerID': 'B_1_NBA', 'statID': 'steals', 'bookOverUnder': 0}}
    props = sgo.extract_player_props([_event(odds)])
    assert sorted((p['stat'], p['line']) for p in props) == [('blk', 0.0), ('stl', 0.0)]


def test_extract_team_odds_moneyline_and_bad_spread(sgo):
    odds = {
        'points-home-game-sp-home': {'fairSpread': 'n/a'},
        'points-all-game-ou-over': {'bookOverUnder': '221.5'},
        'points-home-game-ml-home': {'fairOdds': '+150'},
        'points-away-game-ml-away': {'bookOdds': '-170'},
    }
    [row] = sgo.extract_team_odds([_event(odds)])
    assert row['spread'] is None
    assert row['game_total'] == 221.5
    assert (row['home_ml'], row['away_ml']) == (150.0, -170.0)
    assert row['date'] == '2026-01-01' and row['game'] == 'LAL@BOS'



def test_extract_team_odds_pickem_spread_zero_kept(sgo):
    odds = {'points-home-game-sp-home': {'fairSpread': 0, 'bookSpread': -1.5}}
    [row] = sgo.extract_team_odds([_event(odds)])
    assert row['spread'] == 0.0


def test_extract_team_odds_missing_fair_spread_uses_book(sgo):
    odds = {'points-home-game-sp-home': {'bookSpread': '-3.5'}}
    [row] = sgo.extract_team_odds([_event(odds)])
    assert row['spread'] == -3.5

# ---------------------------------------------------------------- parlay_engine
def test_kelly_zero_for_empty_and_negative_edge():
    assert _kelly_fraction([]) == 0.0
    assert _kelly_fraction([{'xgb_prob': 0.3}, {'xgb_prob': 0.3}]) == 0.0


def test_kelly_is_fifth_kelly_below_cap():
    p = 0.56  # 1.87 * 0.56 = 1.047 -> small positive edge, well under the cap
    b = 1.87 - 1
    full = (b * p - (1 - p)) / b
    assert _kelly_fraction([{'xgb_prob': p}]) == pytest.approx(round(full * 0.2, 4))


def test_kelly_capped_at_three_percent_and_prob_precedence():
    assert _kelly_fraction([{'xgb_prob_calibrated': 0.9}] * 3) == 0.03
    # calibrated prob takes precedence over raw xgb_prob
    assert _kelly_fraction([{'xgb_prob_calibrated': 0.3, 'xgb_prob': 0.9}]) == 0.0
    assert math.isclose(_kelly_fraction([{'ensemble_prob': 0.56}]), _kelly_fraction([{'xgb_prob': 0.56}]))
