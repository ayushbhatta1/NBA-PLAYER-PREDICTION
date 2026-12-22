"""Build points snapshots from archived boards and settle them against final box scores."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from predictions.backtesting.board_experiment import TINY, finite, name_key
from predictions.points_slice.contract import (
    Availability, Event, Feature, MarketRules, MarketSnapshot, Outcome, parse_utc, utc_iso,
)

ROOT = Path(__file__).resolve().parents[2]
AVAILABILITY_SOURCE = "git_commit_time (not authenticated)"
VENUE = "archived board (ParlayPlay/Underdog lines); no executable quotes"
SETTLEMENT_SOURCE = "ESPN final box score (experiments/march-2026/final-boxes.json)"
FEATURE_COLUMNS = ("season_avg", "l10_avg", "xgb_prob_calibrated")


def first_commit_time(path, repo=ROOT):
    """Commit time of the commit that first added ``path``; None when Git has no record."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "log", "--diff-filter=A", "--follow", "--format=%cI", "--",
                              str(Path(path).resolve().relative_to(Path(repo).resolve()))],
                             capture_output=True, text=True, check=True).stdout.split()
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        return None
    return utc_iso(out[-1]) if out else None


def archived_p_over(row):
    """ensemble_prob is the probability of the archived direction (it blends sim_prob, which is
    direction-oriented); convert it to P(OVER) the same way board_experiment does."""
    p = row.get("ensemble_prob")
    if not finite(p) or not 0 <= p <= 1 or row.get("direction") not in ("OVER", "UNDER"):
        return None
    over = p if row["direction"] == "OVER" else 1 - p
    return min(max(over, TINY), 1 - TINY)


def kalshi_coverage(path):
    """Count stored Kalshi points records and how many could be executable quotes."""
    if not path.exists():
        return {"file": None}
    records = [r for r in json.loads(path.read_text()) if r.get("stat") == "pts"]
    two_sided = [r for r in records if (r.get("yes_bid") or 0) > 0 and (r.get("yes_ask") or 0) > 0]
    stamped = [r for r in two_sided if r.get("observed_at")]
    return {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "points_records": len(records), "two_sided": len(two_sided), "two_sided_with_observed_at": len(stamped)}


def _box_index(games):
    players = defaultdict(list)
    for game in games:
        for athlete in game["players"]:
            players[name_key(athlete["name"])].append((athlete, game))
    return players


def build_day(date, board_path, games, repo=ROOT):
    """Turn one board's points rows into snapshots. Box data is used for the schedule only
    (game id, tip time, roster/team); stats are read later by ``settle``."""
    raw = Path(board_path).read_bytes()
    board, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    rel = str(Path(board_path).resolve().relative_to(Path(repo).resolve()))
    available_at = first_commit_time(board_path, repo)
    tips = [parse_utc(g["starts_at"]) for g in games]
    earliest = min(tips) if tips else None
    verified = bool(available_at and earliest and parse_utc(available_at) < earliest)
    index, counts, snaps, excluded = _box_index(games), Counter(), [], []
    for row in board:
        if row.get("stat") != "pts":
            continue
        counts["board_points_rows"] += 1
        if not row.get("player") or not finite(row.get("line")):
            counts["missing_identity"] += 1
            excluded.append({"player": row.get("player"), "reason": "missing_identity"})
            continue
        key = name_key(row["player"])
        matches = index.get(key, [])
        if row.get("team"):
            matches = [m for m in matches if m[0]["team"] == row["team"]]
        if len(matches) != 1:
            counts["unmatched_or_ambiguous"] += 1
            excluded.append({"player": row["player"], "reason": "unmatched_or_ambiguous"})
            continue
        game = matches[0][1]
        if row.get("prop_odds") is not None:
            counts["posted_odds_ignored_not_executable"] += 1
        feats = [Feature(c, row.get(c) if finite(row.get(c)) else None, available_at, rel) for c in FEATURE_COLUMNS]
        feats.append(Feature("archived_p_over", archived_p_over(row), available_at, rel))
        feats.append(Feature("archived_direction", row.get("direction"), available_at, rel))
        minutes = row.get("expected_minutes")
        snaps.append(MarketSnapshot(
            market_id=f"nba-pts:{game['id']}:{key}", snapshot_id=f"board:{date}:{digest[:12]}", date=date,
            event=Event(str(game["id"]), utc_iso(game["starts_at"]), "final-boxes.json schedule fields"),
            player=key, player_display=row["player"], line=float(row["line"]),
            rules=MarketRules(VENUE, SETTLEMENT_SOURCE), available_at=available_at,
            availability_source=AVAILABILITY_SOURCE, availability_verified=verified, source_file=rel,
            availability=Availability(row.get("player_injury_status"), minutes if finite(minutes) else None,
                                      available_at, rel),
            features=tuple(feats), quote=None))
        counts["snapshots"] += 1
    meta = {"board": rel, "sha256": digest, "available_at": available_at, "availability_source": AVAILABILITY_SOURCE,
            "earliest_tip_utc": utc_iso(earliest.isoformat()) if earliest else None,
            "availability_verified": verified, "counts": dict(counts), "excluded": excluded}
    return snaps, meta


def settle_snapshot(snap, games):
    """OVER iff actual > line, PUSH iff equal, VOID if DNP, missing from box, or game missing."""
    game = next((g for g in games if str(g["id"]) == snap.event.game_id), None)
    if game is None:
        return Outcome("VOID", None, "postponed_or_missing_game", SETTLEMENT_SOURCE)
    athletes = [a for a in game["players"] if name_key(a["name"]) == snap.player]
    if len(athletes) != 1:
        return Outcome("VOID", None, "not_in_final_box", SETTLEMENT_SOURCE)
    stats = athletes[0]["stats"]
    if stats is None or "pts" not in stats:
        return Outcome("VOID", None, "dnp", SETTLEMENT_SOURCE)
    actual = float(stats["pts"])
    result = "OVER" if actual > snap.line else "PUSH" if actual == snap.line else "UNDER"
    return Outcome(result, actual, "final", SETTLEMENT_SOURCE)
