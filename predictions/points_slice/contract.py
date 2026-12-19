"""Data contract for one NBA market family: player POINTS over/under.

Every time is a timezone-aware UTC ISO string. A snapshot records only what was
known before tip; ``outcome`` stays None until settlement fills it.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

MARKET_FAMILY = "nba_player_points_over_under"
RESULTS = ("OVER", "UNDER", "PUSH", "VOID")


def parse_utc(value):
    """Parse an ISO time and insist on a timezone so comparisons are never naive."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Time without timezone: {value}")
    return parsed.astimezone(timezone.utc)


def utc_iso(value):
    return parse_utc(value).isoformat().replace("+00:00", "Z") if value else None


@dataclass(frozen=True)
class Event:
    game_id: str
    tip_utc: str
    source: str


@dataclass(frozen=True)
class MarketRules:
    venue: str
    settlement_source: str
    over_rule: str = "OVER iff actual points > line"
    push_rule: str = "PUSH iff actual points == line"
    void_rule: str = "VOID if DNP, player not in final box, or game postponed/missing"


@dataclass(frozen=True)
class Quote:
    """Executable prices in dollars per $1 contract. Any side may be None when not offered."""
    over_bid: float | None
    over_ask: float | None
    under_bid: float | None
    under_ask: float | None
    observed_at: str
    fee_model_id: str


@dataclass(frozen=True)
class Availability:
    injury_status: str | None
    expected_minutes: float | None
    observed_at: str | None
    source: str


@dataclass(frozen=True)
class Feature:
    name: str
    value: float | str | None
    available_at: str | None
    source: str


@dataclass(frozen=True)
class Outcome:
    result: str
    actual_points: float | None
    reason: str
    settled_from: str


@dataclass(frozen=True)
class MarketSnapshot:
    market_id: str
    snapshot_id: str
    date: str
    event: Event
    player: str
    player_display: str
    line: float
    rules: MarketRules
    available_at: str | None
    availability_source: str
    availability_verified: bool
    source_file: str
    availability: Availability
    features: tuple[Feature, ...] = ()
    quote: Quote | None = None
    outcome: Outcome | None = None
    family: str = MARKET_FAMILY

    def feature(self, name):
        for item in self.features:
            if item.name == name:
                return item.value
        return None

    def to_dict(self):
        return asdict(self)


def snapshot_from_dict(data):
    data = dict(data)
    data["event"] = Event(**data["event"])
    data["rules"] = MarketRules(**data["rules"])
    data["availability"] = Availability(**data["availability"])
    data["features"] = tuple(Feature(**f) for f in data.get("features", ()))
    data["quote"] = Quote(**data["quote"]) if data.get("quote") else None
    data["outcome"] = Outcome(**data["outcome"]) if data.get("outcome") else None
    return MarketSnapshot(**data)


@dataclass
class Validation:
    accepted: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    revisions: list = field(default_factory=list)

    def counts(self):
        out = {"accepted": len(self.accepted), "revisions_logged": len(self.revisions)}
        for item in self.rejected:
            out[f"rejected_{item['reason']}"] = out.get(f"rejected_{item['reason']}", 0) + 1
        return out


def _leak_reason(snap, at_forecast):
    tip = parse_utc(snap.event.tip_utc)
    if at_forecast and snap.outcome is not None:
        return "outcome_present_at_forecast"
    for feat in snap.features:
        if feat.available_at is None or parse_utc(feat.available_at) >= tip:
            return "feature_not_available_before_tip"
    if snap.availability.observed_at and parse_utc(snap.availability.observed_at) >= tip:
        return "availability_observed_after_tip"
    if snap.quote is not None and parse_utc(snap.quote.observed_at) >= tip:
        return "quote_observed_after_tip"
    return None


def validate(snapshots, at_forecast=True):
    """Accept snapshots that were knowable before tip; reject the rest with an explicit reason.

    Duplicate (market_id, snapshot_id) records are rejected. A changed line under the same
    snapshot is a revision without a new snapshot: the first-seen record is kept and the
    revision is logged and rejected.
    """
    result, seen = Validation(), {}
    for snap in snapshots:
        key = (snap.market_id, snap.snapshot_id)
        if key in seen:
            first = seen[key]
            if first.line != snap.line:
                result.revisions.append({"market_id": snap.market_id, "snapshot_id": snap.snapshot_id,
                                         "kept_line": first.line, "rejected_line": snap.line})
                result.rejected.append({"market_id": snap.market_id, "reason": "revision_without_new_snapshot"})
            else:
                result.rejected.append({"market_id": snap.market_id, "reason": "duplicate_snapshot"})
            continue
        reason = _leak_reason(snap, at_forecast)
        if reason:
            result.rejected.append({"market_id": snap.market_id, "reason": reason})
            continue
        seen[key] = snap
        result.accepted.append(snap)
    return result
