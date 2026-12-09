#!/usr/bin/env python3
"""
Kalshi API client for NBA player prop market data.
Pulls exchange odds (implied probabilities) for calibration + CLV tracking.
Only public market-data endpoints are used, so the client is unauthenticated.

Usage:
    python3 kalshi_client.py --markets          # List today's NBA markets
    python3 kalshi_client.py --props            # Pull player prop prices
    python3 kalshi_client.py --compare <board>  # Compare model vs Kalshi odds
"""

import json
import logging
import os
import sys
import time
import re
from datetime import datetime, timedelta
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

try:
    from config import Settings, configure_logging
except ImportError:  # imported as predictions.kalshi_client
    from predictions.config import Settings, configure_logging

log = logging.getLogger(__name__)

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
DEMO_URL = "https://demo-trading-api.kalshi.com/trade-api/v2"

# Rate limit: 10 req/s
RATE_LIMIT = 0.15
TIMEOUT = 20
MAX_PAGES = 50  # safety cap when following cursors

NBA_TERMS = ["NBA", "BASKETBALL", "LAKERS", "CELTICS", "KNICKS",
             "CAVALIERS", "BUCKS", "SUNS", "MAGIC", "NETS",
             "ROCKETS", "MAVERICKS", "CLIPPERS", "BLAZERS",
             "HORNETS", "PISTONS", "RAPTORS"]

MAX_SPREAD = 10  # cents; wider quotes carry too little price information

class KalshiError(RuntimeError):
    """A Kalshi request failed, so the fetched data would be incomplete."""


class KalshiClient:
    """Kalshi exchange API client (public market data, no auth)."""

    def __init__(self, demo=False):
        self.base = DEMO_URL if demo else BASE_URL
        self.last_call = 0
        self.cache_dir = os.path.join(Settings.from_env().cache_dir, "kalshi")
        os.makedirs(self.cache_dir, exist_ok=True)

    def _rate_limit(self):
        elapsed = time.time() - self.last_call
        if elapsed < RATE_LIMIT:
            time.sleep(RATE_LIMIT - elapsed)
        self.last_call = time.time()

    def _get(self, path, params=None):
        """Make a public GET request."""
        self._rate_limit()
        url = f"{self.base}{path}"
        if params:
            url += "?" + urlencode({k: v for k, v in params.items() if v is not None})

        req = Request(url, method="GET")
        req.add_header("Accept", "application/json")

        try:
            resp = urlopen(req, timeout=TIMEOUT)
            return json.loads(resp.read())
        except HTTPError as e:
            body = e.read().decode()
            log.warning("[Kalshi] GET %s failed: %s %s", path, e.code, body[:200])
            return None
        except URLError as e:
            log.warning("[Kalshi] Connection error: %s", e)
            return None
        except TimeoutError as e:
            raise KalshiError(f"{path}: read timed out") from e
        except json.JSONDecodeError as e:
            raise KalshiError(f"{path}: response was not valid JSON") from e

    def get_exchange_status(self):
        """Check if exchange is online."""
        return self._get("/exchange/status")

    def get_events(self, series_ticker=None, status="open", limit=200, cursor=None):
        """List events, optionally filtered by series."""
        params = {"status": status, "limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        return self._get("/events", params)

    def get_markets(self, event_ticker=None, series_ticker=None, status="open",
                    limit=200, cursor=None, ticker=None):
        """List markets with filters."""
        params = {"status": status, "limit": limit}
        if event_ticker:
            params["event_ticker"] = event_ticker
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        if ticker:
            params["ticker"] = ticker
        return self._get("/markets", params)

    def get_market(self, ticker):
        """Get single market details."""
        return self._get(f"/markets/{ticker}")

    def get_orderbook(self, ticker):
        """Get order book for a market."""
        return self._get(f"/markets/{ticker}/orderbook")

    @staticmethod
    def _is_nba_event(evt):
        title = (evt.get("title", "") + " " + evt.get("sub_title", "")).upper()
        ticker = evt.get("event_ticker", "").upper()
        series = evt.get("series_ticker", "").upper()
        cat = evt.get("category", "").upper()
        return any(term in title or term in ticker or term in series or term in cat
                   for term in NBA_TERMS)

    def _paginate(self, path, params, key):
        """Yield items under `key`, following the cursor until exhausted (capped at MAX_PAGES)."""
        cursor = None
        for _ in range(MAX_PAGES):
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            result = self._get(path, page_params)
            if not result or key not in result:
                raise KalshiError(f"{path}: page fetch failed; refusing to return a partial list")
            yield from result[key]
            cursor = result.get("cursor")
            if not cursor:
                return
        raise KalshiError(f"{path}: still paging after {MAX_PAGES} pages; refusing to return a partial list")

    def search_nba_events(self):
        """Find all open NBA-related events across every page of /events."""
        log.info("[Kalshi] Searching for NBA events...")
        nba_events = [evt for evt in self._paginate("/events", {"status": "open", "limit": 200}, "events")
                      if self._is_nba_event(evt)]
        log.info("[Kalshi] Found %d NBA events", len(nba_events))
        return nba_events

    def get_nba_markets(self):
        """Get all NBA player prop markets."""
        events = self.search_nba_events()
        all_markets = []

        for evt in events:
            event_ticker = evt.get("event_ticker", "")
            params = {"event_ticker": event_ticker, "status": "open", "limit": 200}
            for mkt in self._paginate("/markets", params, "markets"):
                mkt["_event"] = evt  # attach parent event
                all_markets.append(mkt)

        log.info("[Kalshi] Found %d NBA markets", len(all_markets))
        return all_markets

    def parse_player_props(self, markets):
        """Parse raw markets into standardized player prop format.
        Returns list of dicts with player, stat, line, kalshi_yes, kalshi_no, implied_prob."""
        props = []

        for mkt in markets:
            title = mkt.get("title", "")
            subtitle = mkt.get("subtitle", "")

            # Try to extract player name, stat, and threshold from title
            # Common formats:
            # "Will LeBron James score 25+ points?"
            # "LeBron James Over 24.5 Points"
            prop = self._parse_market_title(title, subtitle, mkt)
            if prop:
                props.append(prop)

        return props

    def _parse_market_title(self, title, subtitle, mkt):
        """Extract player/stat/line/side from market title.

        Returns None for unrecognised titles and for markets with no price.
        """
        title_lower = title.lower()
        stats_re = r"(points?|rebounds?|assists?|steals?|blocks?|three.?pointers?|3.?pointers?|3pm|threes)"

        # Pattern: "Will [Player] [get/score/record] [X]+ [stat]?"
        m = re.match(
            r"will\s+(.+?)\s+(?:score|get|record|have)\s+(\d+\.?\d*)(\+?)\s+" + stats_re,
            title_lower
        )
        if m:
            player_raw, threshold_raw, plus, stat_raw = m.groups()
            side = "over"
        else:
            # Pattern: "[Player] Over/Under [X] [stat]"
            m = re.match(r"(.+?)\s+(over|under)\s+(\d+\.?\d*)\s+" + stats_re, title_lower)
            if not m:
                return None
            player_raw, side, threshold_raw, stat_raw = m.groups()
            plus = ""

        player_name = player_raw.strip().title()
        threshold = float(threshold_raw)
        # "25+" means >= 25, i.e. over 24.5; "Over 24.5" is already a line.
        line = threshold - 0.5 if plus else threshold

        # Map to our stat keys
        stat_map = {
            'point': 'pts', 'points': 'pts',
            'rebound': 'reb', 'rebounds': 'reb',
            'assist': 'ast', 'assists': 'ast',
            'steal': 'stl', 'steals': 'stl',
            'block': 'blk', 'blocks': 'blk',
            'three pointer': '3pm', 'three pointers': '3pm',
            'three-pointer': '3pm', 'three-pointers': '3pm',
            '3 pointer': '3pm', '3 pointers': '3pm',
            '3-pointer': '3pm', '3-pointers': '3pm',
            'threes': '3pm',
            '3pm': '3pm',
        }
        stat = stat_map.get(stat_raw.lower(), stat_raw.lower())

        # Extract prices
        yes_bid = mkt.get("yes_bid", 0) or 0
        yes_ask = mkt.get("yes_ask", 0) or 0
        no_bid = mkt.get("no_bid", 0) or 0
        no_ask = mkt.get("no_ask", 0) or 0
        last_price = mkt.get("last_price", 0) or 0
        volume = mkt.get("volume", 0) or 0

        # Mid price of YES as implied probability of the title's side.
        # Only two-sided quotes are priced: an empty side (bid 0 / ask 100),
        # a missing quote or a wide spread is skipped, never priced off last_price.
        raw_bid, raw_ask = mkt.get("yes_bid"), mkt.get("yes_ask")
        if raw_bid is None or raw_ask is None or not (raw_bid > 0 and raw_ask < 100):
            return None
        if raw_ask - raw_bid > MAX_SPREAD:
            return None
        implied_yes = (raw_bid + raw_ask) / 200  # cents to probability

        implied_over = implied_yes if side == "over" else 1 - implied_yes

        return {
            "player": player_name,
            "stat": stat,
            "line": line,
            "side": side,
            "kalshi_ticker": mkt.get("ticker", ""),
            "kalshi_yes_bid": yes_bid,
            "kalshi_yes_ask": yes_ask,
            "kalshi_no_bid": no_bid,
            "kalshi_no_ask": no_ask,
            "kalshi_last": last_price,
            "kalshi_volume": volume,
            "kalshi_implied_over": round(implied_over, 4),
            "kalshi_implied_under": round(1 - implied_over, 4),
            "title": title,
        }

    def compare_with_model(self, kalshi_props, model_results):
        """Compare Kalshi implied probs with model predictions.
        Returns list of comparisons with edge calculations."""
        comparisons = []

        # Build lookup from model results, keyed on the line too: a ladder rung
        # (20+, 25+, 30+) is only comparable to the model at that exact line.
        model_lookup = {}
        for r in model_results:
            if r.get("line") is None:
                continue
            key = (r.get("player", "").lower(), r.get("stat", "").lower(), float(r["line"]))
            model_lookup[key] = r

        for kp in kalshi_props:
            key = (kp["player"].lower(), kp["stat"].lower(), float(kp["line"]))
            model = model_lookup.get(key)

            if not model:
                continue

            # Our model's probability
            model_prob = model.get("ensemble_prob") or model.get("xgb_prob") or 0.5
            direction = model.get("direction", "OVER").upper()

            # Compare
            if direction == "OVER":
                model_dir_prob = model_prob
                kalshi_dir_prob = kp["kalshi_implied_over"]
            else:
                model_dir_prob = model_prob
                kalshi_dir_prob = kp["kalshi_implied_under"]

            edge = model_dir_prob - kalshi_dir_prob

            comparisons.append({
                "player": kp["player"],
                "stat": kp["stat"],
                "line": kp["line"],
                "model_line": model.get("line", 0),
                "direction": direction,
                "model_prob": round(model_dir_prob, 4),
                "kalshi_prob": round(kalshi_dir_prob, 4),
                "edge": round(edge, 4),
                "edge_pct": round(edge * 100, 2),
                "kalshi_volume": kp["kalshi_volume"],
                "tier": model.get("tier", "?"),
                "reg_margin": model.get("reg_margin", 0),
                "kalshi_ticker": kp["kalshi_ticker"],
            })

        # Sort by absolute edge
        comparisons.sort(key=lambda x: abs(x["edge"]), reverse=True)
        return comparisons

    def cache_markets(self, date_str=None):
        """Fetch and cache today's NBA markets."""
        if not date_str:
            date_str = datetime.now().strftime("%Y-%m-%d")

        markets = self.get_nba_markets()
        props = self.parse_player_props(markets)

        cache_file = os.path.join(self.cache_dir, f"kalshi_{date_str}.json")
        with open(cache_file, "w") as f:
            json.dump({
                "date": date_str,
                "fetched_at": datetime.now().isoformat(),
                "raw_markets": len(markets),
                "parsed_props": len(props),
                "markets": markets,
                "props": props,
            }, f, indent=2)

        log.info("[Kalshi] Cached %d props to %s", len(props), cache_file)
        return props


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Kalshi NBA market data")
    settings = Settings.from_env()
    configure_logging(settings)
    parser.add_argument("--markets", action="store_true", help="List NBA markets")
    parser.add_argument("--props", action="store_true", help="Pull player props")
    parser.add_argument("--compare", metavar="BOARD", help="Compare model vs Kalshi")
    parser.add_argument("--cache", action="store_true", help="Cache today's markets")
    parser.add_argument("--status", action="store_true", help="Check exchange status")
    parser.add_argument("--demo", action="store_true", help="Use demo API")
    args = parser.parse_args()

    client = KalshiClient(demo=args.demo)
    try:
        _run(client, args)
    except KalshiError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _run(client, args):

    if args.status:
        status = client.get_exchange_status()
        print(json.dumps(status, indent=2))
        return

    if args.markets or args.props or args.cache:
        markets = client.get_nba_markets()

        if args.props or args.cache:
            props = client.parse_player_props(markets)
            print(f"\n  Parsed {len(props)} player props:")
            for p in props[:20]:
                print(f"    {p['player']:22s} {p['stat']:5s} line={p['line']:5.1f}  "
                      f"over={p['kalshi_implied_over']:.1%}  under={p['kalshi_implied_under']:.1%}  "
                      f"vol={p['kalshi_volume']}")

            if args.cache:
                client.cache_markets()
        else:
            print(f"\n  {len(markets)} markets:")
            for m in markets[:30]:
                print(f"    [{m.get('ticker','')}] {m.get('title','')}")
                print(f"      yes={m.get('yes_bid',0)}/{m.get('yes_ask',0)}  "
                      f"last={m.get('last_price',0)}  vol={m.get('volume',0)}")

    if args.compare:
        with open(args.compare) as f:
            data = json.load(f)
        model_results = data if isinstance(data, list) else data.get("results", [])

        props = client.cache_markets()
        comparisons = client.compare_with_model(props, model_results)

        print(f"\n{'='*80}")
        print(f"  MODEL vs KALSHI — {len(comparisons)} matched props")
        print(f"{'='*80}")
        print(f"  {'Player':22s} {'Stat':5s} {'Dir':5s} {'Model':7s} {'Kalshi':7s} {'Edge':7s} {'Vol':6s} {'Tier':4s}")
        print(f"  {'─'*70}")
        for c in comparisons[:30]:
            edge_marker = "+++" if c["edge"] > 0.10 else "++" if c["edge"] > 0.05 else "+" if c["edge"] > 0 else "---"
            print(f"  {c['player']:22s} {c['stat']:5s} {c['direction']:5s} "
                  f"{c['model_prob']:6.1%} {c['kalshi_prob']:6.1%} {c['edge']:+6.1%} "
                  f"{c['kalshi_volume']:6d} {c['tier']:4s} {edge_marker}")


if __name__ == "__main__":
    main()
