import pytest

from predictions import kalshi_client
from predictions.kalshi_client import KalshiClient


@pytest.fixture
def client():
    return KalshiClient()


@pytest.mark.parametrize(
    "title, quotes, expected",
    [
        ("Will LeBron James score 25+ points?", {"yes_bid": 60, "yes_ask": 62},
         {"line": 24.5, "side": "over", "kalshi_implied_over": 0.61, "kalshi_implied_under": 0.39}),
        ("LeBron James Over 24.5 Points", {"yes_bid": 60, "yes_ask": 62},
         {"line": 24.5, "side": "over", "kalshi_implied_over": 0.61, "kalshi_implied_under": 0.39}),
        ("LeBron James Under 24.5 Points", {"yes_bid": 60, "yes_ask": 62},
         {"line": 24.5, "side": "under", "kalshi_implied_over": 0.39, "kalshi_implied_under": 0.61}),
    ],
)
def test_parse_titles(client, title, quotes, expected):
    prop = client._parse_market_title(title, "", {"ticker": "T", **quotes})
    assert prop["player"] == "Lebron James"
    assert prop["stat"] == "pts"
    for key, value in expected.items():
        assert prop[key] == pytest.approx(value)


@pytest.mark.parametrize("title", ["Will LeBron James score 25+ points?",
                                   "LeBron James Over 24.5 Points",
                                   "LeBron James Under 24.5 Points"])
def test_no_quote_market_skipped(client, title):
    assert client._parse_market_title(title, "", {"ticker": "T"}) is None
    assert client.parse_player_props([{"title": title, "ticker": "T"}]) == []


def _fake_fetcher(pages_by_key):
    calls = []

    def fake_get(path, params=None):
        params = params or {}
        calls.append((path, dict(params)))
        key = (path, params.get("event_ticker"))
        pages = pages_by_key[key]
        idx = int(params.get("cursor") or 0)
        page = dict(pages[idx])
        if idx + 1 < len(pages):
            page["cursor"] = str(idx + 1)
        return page

    return fake_get, calls


def test_pagination_follows_cursors(client, monkeypatch):
    nba = {"title": "NBA: Lakers at Celtics", "event_ticker": "E1"}
    nba2 = {"title": "NBA: Knicks at Nets", "event_ticker": "E2"}
    other = {"title": "Election", "event_ticker": "X"}
    fake_get, calls = _fake_fetcher({
        ("/events", None): [{"events": [nba]}, {"events": [other]}, {"events": [nba2]}],
        ("/markets", "E1"): [{"markets": [{"ticker": "M1"}]}, {"markets": [{"ticker": "M2"}]}],
        ("/markets", "E2"): [{"markets": [{"ticker": "M3"}]}],
    })
    monkeypatch.setattr(client, "_get", fake_get)
    markets = client.get_nba_markets()
    assert [m["ticker"] for m in markets] == ["M1", "M2", "M3"]
    assert sum(1 for path, _ in calls if path == "/events") == 3


def test_pagination_safety_cap(client, monkeypatch):
    calls = []

    def endless(path, params=None):
        calls.append(path)
        return {"events": [], "cursor": "again"}

    monkeypatch.setattr(client, "_get", endless)
    assert client.search_nba_events() == []
    assert len(calls) == kalshi_client.MAX_PAGES


def test_urlopen_uses_timeout(client, monkeypatch):
    seen = {}

    class Resp:
        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        seen["timeout"] = timeout
        seen["auth"] = req.get_header("Authorization")
        return Resp()

    monkeypatch.setattr(kalshi_client, "urlopen", fake_urlopen)
    monkeypatch.setattr(kalshi_client.time, "sleep", lambda s: None)
    client._get("/events")
    assert seen == {"timeout": 20, "auth": None}
