"""Append-only, hash-chained JSONL log of forecasts frozen before tip."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from predictions.points_slice.contract import parse_utc, utc_iso

GENESIS = "0" * 64


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def snapshot_inputs(snap):
    """Inputs a forecast may depend on, each with its value, time and source file."""
    inputs = {f"feature.{f.name}": {"value": f.value, "available_at": f.available_at, "source": f.source}
              for f in snap.features}
    inputs["line"] = {"value": snap.line, "available_at": snap.available_at, "source": snap.source_file}
    inputs["availability.injury_status"] = {"value": snap.availability.injury_status,
                                            "available_at": snap.availability.observed_at,
                                            "source": snap.availability.source}
    inputs["availability.expected_minutes"] = {"value": snap.availability.expected_minutes,
                                               "available_at": snap.availability.observed_at,
                                               "source": snap.availability.source}
    quote = snap.quote
    inputs["quote"] = {"value": None if quote is None else {k: getattr(quote, k) for k in
                                                            ("over_bid", "over_ask", "under_bid", "under_ask")},
                       "available_at": None if quote is None else quote.observed_at,
                       "source": "none: no executable quote" if quote is None else quote.fee_model_id}
    return inputs


def read(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_chain(records):
    """Return None when intact, else a description of the first broken link."""
    prev = GENESIS
    for i, rec in enumerate(records):
        body = {k: v for k, v in rec.items() if k != "hash"}
        if rec.get("prev_hash") != prev:
            return f"record {i}: prev_hash does not match previous record"
        if digest(body) != rec.get("hash"):
            return f"record {i}: content hash mismatch"
        if digest(rec["inputs"]) != rec.get("inputs_hash"):
            return f"record {i}: inputs hash mismatch"
        prev = rec["hash"]
    return None


def freeze(path, snap, p_over, model_version, now=None):
    """Append one forecast. Refuses when the market has tipped or carries an outcome."""
    now = now or datetime.now(timezone.utc)
    if snap.outcome is not None:
        raise ValueError(f"{snap.market_id}: outcome present at forecast time")
    if now >= parse_utc(snap.event.tip_utc):
        raise ValueError(f"{snap.market_id}: forecast at or after tip is not a forecast")
    if not 0 < p_over < 1:
        raise ValueError("p_over must be strictly between 0 and 1")
    records = read(path)
    broken = verify_chain(records)
    if broken:
        raise ValueError(f"refusing to append to a broken chain: {broken}")
    inputs = snapshot_inputs(snap)
    body = {"seq": len(records), "market_id": snap.market_id, "snapshot_id": snap.snapshot_id,
            "tip_utc": snap.event.tip_utc, "inputs": inputs, "inputs_hash": digest(inputs),
            "model_version": model_version, "p_over": float(p_over), "created_at": utc_iso(now.isoformat()),
            "prev_hash": records[-1]["hash"] if records else GENESIS}
    record = {**body, "hash": digest(body)}
    with Path(path).open("a") as handle:
        handle.write(_canonical(record) + "\n")
    return record


def check_for_settlement(records):
    """Raise unless the chain is intact and every forecast predates its tip."""
    broken = verify_chain(records)
    if broken:
        raise ValueError(f"forecast log chain is broken: {broken}")
    late = [r["market_id"] for r in records if parse_utc(r["created_at"]) >= parse_utc(r["tip_utc"])]
    if late:
        raise ValueError(f"forecasts created at or after tip: {late}")
