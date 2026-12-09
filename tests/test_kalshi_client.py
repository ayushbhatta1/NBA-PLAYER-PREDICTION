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
    with pytest.raises(kalshi_client.KalshiError):
        client.search_nba_events()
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


@pytest.mark.parametrize("quotes", [
    {"yes_bid": 60, "last_price": 61},            # one-sided: no last_price fallback
    {"yes_ask": 62, "last_price": 61},
    {"yes_bid": 0, "yes_ask": 5, "last_price": 3},  # empty bid side
    {"yes_bid": 95, "yes_ask": 100},              # empty ask side
    {"yes_bid": 40, "yes_ask": 51},               # spread 11 > 10 cents
])
def test_unpriceable_quotes_skipped(client, quotes):
    assert client._parse_market_title("LeBron James Over 24.5 Points", "", {"ticker": "T", **quotes}) is None


def test_spread_of_ten_is_priced(client):
    prop = client._parse_market_title("LeBron James Over 24.5 Points", "", {"yes_bid": 40, "yes_ask": 50})
    assert prop["kalshi_implied_over"] == pytest.approx(0.45)


def _prop(line):
    return {"player": "Lebron James", "stat": "pts", "line": line, "kalshi_implied_over": 0.5,
            "kalshi_implied_under": 0.5, "kalshi_volume": 1, "kalshi_ticker": f"T{line}"}


def test_compare_only_matches_exact_line(client):
    model = [{"player": "LeBron James", "stat": "pts", "line": 24.5, "ensemble_prob": 0.7,
              "direction": "OVER"}]
    rows = client.compare_with_model([_prop(19.5), _prop(24.5), _prop(29.5)], model)
    assert [r["line"] for r in rows] == [24.5]
    assert rows[0]["model_line"] == 24.5


def test_compare_skips_model_without_line(client):
    model = [{"player": "LeBron James", "stat": "pts", "ensemble_prob": 0.7, "direction": "OVER"}]
    assert client.compare_with_model([_prop(24.5)], model) == []


def test_pagination_failure_raises(client, monkeypatch):
    pages = iter([{"events": [{"title": "NBA", "event_ticker": "E"}], "cursor": "1"}, None])
    monkeypatch.setattr(client, "_get", lambda path, params=None: next(pages))
    with pytest.raises(kalshi_client.KalshiError):
        client.search_nba_events()


def test_cli_exits_nonzero_on_fetch_failure(monkeypatch, capsys):
    monkeypatch.setattr(KalshiClient, "_get", lambda self, path, params=None: None)
    monkeypatch.setattr("sys.argv", ["kalshi_client.py", "--markets"])
    with pytest.raises(SystemExit) as exc:
        kalshi_client.main()
    assert exc.value.code == 1
    assert "Error:" in capsys.readouterr().err


@pytest.mark.parametrize("title", ["LeBron James Over 2.5 3-pointers", "LeBron James Over 2.5 threes"])
def test_three_pointer_aliases(client, title):
    prop = client._parse_market_title(title, "", {"ticker": "T", "yes_bid": 40, "yes_ask": 42})
    assert prop["stat"] == "3pm"


class _Resp:
    def __init__(self, body=b"", exc=None):
        self.body, self.exc = body, exc

    def read(self):
        if self.exc:
            raise self.exc
        return self.body


@pytest.mark.parametrize("resp", [_Resp(exc=TimeoutError("timed out")), _Resp(body=b"<html>")])
def test_get_wraps_timeout_and_bad_json(client, monkeypatch, resp):
    monkeypatch.setattr(kalshi_client, "urlopen", lambda req, timeout=None: resp)
    monkeypatch.setattr(kalshi_client, "RATE_LIMIT", 0)
    with pytest.raises(kalshi_client.KalshiError):
        client._get("/events")
