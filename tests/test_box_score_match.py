import json
import sys
import types
from unittest import mock

from predictions import grade_results
from predictions.box_score_match import find_actual, norm_name
from predictions.nba_fetcher import _parse_minutes


def _row(team, pts, mins=30.0, played=True):
    return {"team": team, "pts": pts, "min": mins, "played": played}


ACTUALS = {
    "Jaylin Williams": _row("OKC", 4),
    "Nikola Jokić": _row("DEN", 31),
    "Jaren Jackson Jr.": _row("MEM", 22),
    "Benched Guy": _row("BOS", 0, mins=0.0, played=False),
}


def test_exact_and_accent_match():
    assert find_actual("Nikola Jokic", "pts", ACTUALS) == 31
    assert find_actual("Jaren Jackson", "PTS", ACTUALS, team="MEM") == 22


def test_missing_player_is_not_graded_off_a_similar_name():
    # Jalen Williams isn't in the box score; Jaylin Williams must not stand in.
    assert find_actual("Jalen Williams", "pts", ACTUALS, team="OKC") is None


def test_single_fuzzy_match_on_other_team_is_rejected():
    assert find_actual("Jalen Williams", "pts", ACTUALS, team="PHI") is None


def test_dnp_player_is_void_not_zero():
    # An UNDER on a scratched player must not grade as a hit.
    assert find_actual("Benched Guy", "pts", ACTUALS) is None


def test_norm_name_strips_suffix_and_punctuation():
    assert norm_name("Jaren Jackson Jr.") == "jaren jackson"
    assert norm_name("De'Aaron Fox") == "deaaron fox"


def test_parse_minutes_formats():
    assert round(_parse_minutes("PT34M12.00S"), 1) == 34.2
    assert round(_parse_minutes("34:12"), 1) == 34.2
    assert _parse_minutes("") == 0.0
    assert _parse_minutes("garbage") is None


def test_grade_date_voids_dnp_and_excludes_it_from_hit_rate(tmp_path):
    preds = [
        {"player": "Benched Guy", "stat": "pts", "line": 10.5, "direction": "UNDER", "tier": "A", "team": "BOS"},
        {"player": "Nikola Jokic", "stat": "pts", "line": 25.5, "direction": "OVER", "tier": "A", "team": "DEN"},
    ]
    pred_file = tmp_path / "board.json"
    pred_file.write_text(json.dumps(preds))
    fetcher = types.SimpleNamespace(get_box_scores=lambda date: ACTUALS)
    fake_analyze = types.ModuleType("analyze_v3")
    fake_analyze.get_fetcher = lambda: fetcher
    fake_eval = types.ModuleType("eval_metrics")
    fake_eval.evaluate_date = lambda *a, **k: None
    with mock.patch.dict(sys.modules, {"analyze_v3": fake_analyze, "eval_metrics": fake_eval}), \
            mock.patch.object(grade_results, "__file__", str(tmp_path / "grade_results.py")), \
            mock.patch.object(grade_results, "_update_accuracy_log"):
        out = grade_results.grade_date("2026-01-01", predictions_file=str(pred_file))

    by_player = {r["player"]: r for r in out["results"]}
    assert by_player["Benched Guy"]["result"] == "DNP"
    assert by_player["Benched Guy"]["actual"] is None
    assert out["summary"]["graded"] == 1
    assert out["summary"]["accuracy"] == 100.0
    assert out["summary"]["under_accuracy"] == 0  # no settled UNDERs


def test_analyze_v3_grade_board_voids_dnp_and_pushes(tmp_path):
    from predictions import analyze_v3

    preds = [
        {"player": "Benched Guy", "stat": "pts", "line": 10.5, "direction": "UNDER", "tier": "A"},
        {"player": "Jaylin Williams", "stat": "pts", "line": 4, "direction": "OVER", "tier": "A"},
        {"player": "Nikola Jokic", "stat": "pts", "line": 25.5, "direction": "OVER", "tier": "A"},
    ]
    pred_file = tmp_path / "board.json"
    pred_file.write_text(json.dumps(preds))
    fetcher = types.SimpleNamespace(get_box_scores=lambda date: ACTUALS)
    with mock.patch.object(analyze_v3, "get_fetcher", lambda: fetcher):
        out = analyze_v3.grade_board(str(pred_file), "2026-01-01")

    assert [r["result"] for r in out["results"]] == ["DNP", "PUSH", "HIT"]
    assert out["summary"]["by_tier"]["A"] == {"total": 1, "hits": 1, "accuracy": 100.0}
