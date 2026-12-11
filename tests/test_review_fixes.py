"""Offline tests for parlay void handling, SGO moneyline fallback, CSV team abbrs and DNP minutes."""
import json
import sys
import types

import pandas as pd
import pytest

from predictions import grade_primary_parlays as gpp
from predictions import grade_results, grade_shadow_parlays as gsp
from predictions.box_score_match import did_not_play, find_actual
from predictions.sgo_client import _parse_moneyline

DATE = '2026-01-01'
ACTUALS = {
    'Miss Guy': {'pts': 10, 'team': 'BOS', 'played': True},
    'Hit Guy': {'pts': 30, 'team': 'BOS', 'played': True},
    'Push Guy': {'pts': 20, 'team': 'BOS', 'played': True},
}


def _leg(player, direction='OVER', line=20.0):
    return {'player': player, 'stat': 'pts', 'line': line, 'direction': direction, 'team': 'BOS'}


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / DATE).mkdir()
    fetcher = types.SimpleNamespace(get_box_scores=lambda d: ACTUALS)
    monkeypatch.setitem(sys.modules, 'analyze_v3', types.SimpleNamespace(get_fetcher=lambda: fetcher))
    for mod in (gpp, gsp):
        monkeypatch.setattr(mod, 'PREDICTIONS_DIR', str(tmp_path))
        monkeypatch.setattr(mod, 'TRACKER_FILE', str(tmp_path / f'{mod.__name__}.json'))
    return tmp_path


PARLAYS = {
    'miss_dnp': [_leg('Miss Guy'), _leg('Ghost Guy')],
    'hit_dnp': [_leg('Hit Guy'), _leg('Ghost Guy')],
    'all_void': [_leg('Push Guy'), _leg('Ghost Guy')],
    'push_under': [_leg('Push Guy', 'UNDER'), _leg('Miss Guy', 'UNDER')],
}
EXPECTED = {
    'miss_dnp': ('MISS', 0, 1), 'hit_dnp': ('HIT', 1, 1),
    'all_void': ('PUSH', 0, 0), 'push_under': ('HIT', 1, 1),
}


@pytest.mark.parametrize('fname,grader', [
    ('primary_parlays.json', gpp.grade_primary_parlays),
    ('engine_parlays.json', gpp.grade_engine_backup),
])
def test_primary_and_engine_void_dnp_and_push_legs(env, fname, grader):
    parlays = {k: {'legs': v} for k, v in PARLAYS.items()}
    (env / DATE / fname).write_text(json.dumps({'parlays': parlays}))
    graded = grader(DATE)
    for k, (res, hit, total) in EXPECTED.items():
        assert (graded[k]['result'], graded[k]['legs_hit'], graded[k]['legs_total']) == (res, hit, total), k


def test_primary_tracker_counts_miss_with_dnp_leg_as_loss(env):
    parlays = {'miss_dnp': {'legs': PARLAYS['miss_dnp']}}
    (env / DATE / 'primary_parlays.json').write_text(json.dumps({'parlays': parlays}))
    gpp.grade_primary_parlays(DATE)
    cum = json.loads(open(gpp.TRACKER_FILE).read())['cumulative']['miss_dnp']
    assert cum['losses'] == 1 and cum['total_legs'] == 1


def test_shadow_void_dnp_and_push_legs(env):
    pad = [_leg('Hit Guy', line=5.0)]  # shadow needs >= 3 legs
    sps = [{'strategy_name': k, 'legs': v + pad} for k, v in PARLAYS.items()]
    (env / DATE / 'shadow_parlays.json').write_text(json.dumps({'shadow_parlays': sps}))
    graded = {g['strategy_name']: g for g in gsp.grade_shadow_parlays(DATE)}
    assert graded['miss_dnp']['result'] == 'MISS' and graded['miss_dnp']['legs_total'] == 2
    assert graded['all_void']['result'] == 'HIT' and graded['all_void']['legs_total'] == 1
    tracker = json.loads(open(gsp.TRACKER_FILE).read())
    assert tracker['strategies']['miss_dnp']['losses'] == 1


@pytest.mark.parametrize('odd,expected', [
    ({'fairOdds': '', 'bookOdds': '-110'}, -110.0),
    ({'fairOdds': 0, 'bookOdds': '+150'}, 150.0),
    ({'fairOdds': 'n/a', 'bookOdds': '-200'}, -200.0),
    ({'fairOdds': '+120', 'bookOdds': '-110'}, 120.0),
    ({'fairOdds': '', 'bookOdds': ''}, None),
])
def test_moneyline_falls_back_to_book_odds(odd, expected):
    assert _parse_moneyline(odd) == expected


def test_csv_fallback_maps_team_names_to_abbreviations(monkeypatch):
    df = pd.DataFrame([{
        'gameDateTimeEst': f'{DATE} 19:30:00', 'firstName': 'Jaylen', 'lastName': 'Brown',
        'playerteamName': 'Celtics', 'numMinutes': 34, 'points': 25, 'assists': 3,
        'reboundsTotal': 6, 'steals': 1, 'blocks': 0, 'threePointersMade': 2,
    }])
    monkeypatch.setattr(pd, 'read_csv', lambda *a, **k: df.copy())
    monkeypatch.setattr(grade_results.os.path, 'exists', lambda p: True)
    actuals = grade_results._fallback_csv_actuals(DATE)
    assert actuals['Jaylen Brown']['team'] == 'BOS'
    assert find_actual('J. Brown', 'pts', actuals, team='BOS') == 25


def test_played_flag_beats_rounded_zero_minutes():
    assert not did_not_play({'played': True, 'min': 0.0})
    assert did_not_play({'played': False, 'min': 12.0})
    assert did_not_play({'min': 0.0})


def test_primary_tracker_counts_push_parlay_as_void(env):
    parlays = {'all_void': {'legs': PARLAYS['all_void']}}
    (env / DATE / 'primary_parlays.json').write_text(json.dumps({'parlays': parlays}))
    gpp.grade_primary_parlays(DATE)
    cum = json.loads(open(gpp.TRACKER_FILE).read())['cumulative']['all_void']
    assert cum['dnp'] == 1 and cum['wins'] == 0 and cum['losses'] == 0
