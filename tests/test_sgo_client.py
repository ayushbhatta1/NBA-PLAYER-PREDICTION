import logging

import pytest
import requests

from predictions import sgo_client
from predictions.sgo_client import SGOClient

# Synthetic value built at runtime so secret scanners do not read it as a real key.
KEY = "-".join(["synthetic", "sgo", "test", "key"])


def _error_response(status=500):
    resp = requests.Response()
    resp.status_code = status
    resp.url = f"https://api.sportsgameodds.com/v2/events?leagueID=NBA&apiKey={KEY}"
    resp._content = b"{}"
    return resp


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(sgo_client.time, "sleep", lambda s: None)
    return SGOClient(api_key=KEY)


def test_key_sent_as_header_not_query(client, monkeypatch):
    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen["params"] = dict(params or {})
        seen["headers"] = dict(client.session.headers)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b'{"data": []}'
        return resp

    monkeypatch.setattr(client.session, "get", fake_get)
    client._get("events", {"leagueID": "NBA"})
    assert seen["headers"]["X-Api-Key"] == KEY
    assert KEY not in str(seen["params"])


def test_500_error_never_leaks_key(client, monkeypatch, caplog):
    monkeypatch.setattr(client.session, "get", lambda *a, **k: _error_response(500))
    caplog.set_level(logging.WARNING)
    results = client.probe_metadata()
    with pytest.raises(RuntimeError) as exc:
        client.fetch_historical_events("2026-03-01", "2026-03-01")
    text = caplog.text + str(results) + str(exc.value)
    assert "HTTP 500" in caplog.text
    assert KEY not in text
    assert "apiKey" not in text


def _record_batches(client, monkeypatch, fail_on=()):
    batches = []

    def fake_pages(endpoint, params):
        batches.append((params["startsAfter"][:10], params["startsBefore"][:10]))
        if params["startsAfter"][:10] in fail_on:
            raise requests.HTTPError(response=_error_response(500))
        return [{"eventID": params["startsAfter"][:10]}]

    monkeypatch.setattr(client, "_get_all_pages", fake_pages)
    return batches


def test_same_day_range_fetches_that_day(client, monkeypatch):
    batches = _record_batches(client, monkeypatch)
    events = client.fetch_historical_events("2026-03-12", "2026-03-12")
    assert batches == [("2026-03-12", "2026-03-12")]
    assert len(events) == 1


def test_batch_multiple_range_includes_last_day(client, monkeypatch):
    batches = _record_batches(client, monkeypatch)
    client.fetch_historical_events("2026-01-01", "2026-02-01", batch_days=30)
    assert batches[-1][1] == "2026-02-01"
    assert batches == [("2026-01-01", "2026-01-31"), ("2026-02-01", "2026-02-01")]


def test_failed_batch_raises_after_trying_all(client, monkeypatch):
    batches = _record_batches(client, monkeypatch, fail_on={"2026-01-01"})
    with pytest.raises(RuntimeError, match="2026-01-01..2026-01-31"):
        client.fetch_historical_events("2026-01-01", "2026-02-01", batch_days=30)
    assert len(batches) == 2  # second batch still attempted


def test_failed_batch_not_cached(client, monkeypatch, tmp_path):
    client.cache_dir = str(tmp_path)
    _record_batches(client, monkeypatch, fail_on={"2024-02-01"})
    with pytest.raises(RuntimeError):
        client.fetch_all_historical()
    assert not (tmp_path / "historical_events.json").exists()


def test_direct_get_redacts_response_url(client, monkeypatch):
    monkeypatch.setattr(client.session, "get", lambda *a, **k: _error_response(503))
    with pytest.raises(requests.HTTPError, match="HTTP 503") as exc:
        client._get("events")
    assert KEY not in str(exc.value)
    assert exc.value.response.status_code == 503
