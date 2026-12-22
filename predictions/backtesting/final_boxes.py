"""Rebuild compact final player totals from ESPN's dated NBA scoreboards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
TEAM_NAMES = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
STAT_KEYS = {"pts": "points", "reb": "rebounds", "ast": "assists", "stl": "steals", "blk": "blocks"}


def fetch(url):
    with urlopen(url, timeout=35) as response:
        return json.load(response)


def parse_final(data, event_id, date):
    game = data["header"]["competitions"][0]
    starts = game["date"]
    local_date = datetime.fromisoformat(starts).astimezone(ZoneInfo("America/New_York")).date().isoformat()
    if str(data["header"]["id"]) != event_id or not game["status"]["type"]["completed"] or local_date != date:
        raise ValueError(f"Wrong day, game or incomplete box score for {event_id}")
    teams = data["boxscore"]["players"]
    if len(teams) != 2:
        raise ValueError(f"Missing team box score for {event_id}")
    players = []
    for team in teams:
        abbr = team["team"]["abbreviation"]
        table = next(t for t in team["statistics"] if "points" in t["keys"])
        for athlete in table["athletes"]:
            name = athlete["athlete"]["displayName"]
            stats = None
            if not athlete["didNotPlay"]:
                values = dict(zip(table["keys"], athlete["stats"], strict=True))
                stats = {key: int(values[field]) for key, field in STAT_KEYS.items()}
                stats["3pm"] = int(values["threePointFieldGoalsMade-threePointFieldGoalsAttempted"].split("-")[0])
            players.append({"name": name, "team": TEAM_NAMES.get(abbr, abbr), "stats": stats})
    return {"id": event_id, "starts_at": starts, "players": players}


def fetch_day(date):
    schedule = fetch(f"{BASE}/scoreboard?dates={date.replace('-', '')}")
    ids = sorted(str(e["id"]) for e in schedule["events"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Missing or duplicate games for {date}")

    def fetch_game(event_id):
        return parse_final(fetch(f"{BASE}/summary?event={event_id}"), event_id, date)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch_game, ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text())
    games = {date: fetch_day(date) for date in config["development"] + config["holdout"]}
    # Only replace a published dataset after every day's games have finished loading.
    args.output.write_text(json.dumps(games, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
