"""Deterministic explanation of what changed between two frozen forecasts for one market.

It only restates values already stored in the log: no arithmetic, no model calls, no LLM.
"""

OUT_STATUSES = {"out", "o", "inactive", "suspended"}


def conflicts(inputs):
    flags = []
    status = (inputs.get("availability.injury_status") or {}).get("value")
    minutes = (inputs.get("availability.expected_minutes") or {}).get("value")
    if isinstance(status, str) and status.strip().lower() in OUT_STATUSES and minutes not in (None, 0, 0.0):
        flags.append({"conflict": "injury status OUT but expected_minutes > 0",
                      "injury_status": status, "expected_minutes": minutes,
                      "sources": sorted({inputs["availability.injury_status"]["source"],
                                         inputs["availability.expected_minutes"]["source"]})})
    if (inputs.get("quote") or {}).get("value") is None:
        flags.append({"note": "no executable quote recorded; any market comparison is unavailable"})
    return flags


def explain(records, market_id):
    history = [r for r in records if r["market_id"] == market_id]
    if not history:
        return {"market_id": market_id, "error": "no frozen forecasts for this market"}
    latest = history[-1]
    out = {"market_id": market_id, "forecasts": len(history), "latest": {
        "created_at": latest["created_at"], "model_version": latest["model_version"], "p_over": latest["p_over"],
        "hash": latest["hash"]}, "conflicts": conflicts(latest["inputs"])}
    if len(history) < 2:
        out["changes"] = "only one frozen forecast; nothing to compare"
        return out
    prev = history[-2]
    out["previous"] = {"created_at": prev["created_at"], "model_version": prev["model_version"],
                       "p_over": prev["p_over"], "hash": prev["hash"]}
    changes = []
    for key in sorted(set(prev["inputs"]) | set(latest["inputs"])):
        before, after = prev["inputs"].get(key), latest["inputs"].get(key)
        if (before or {}).get("value") != (after or {}).get("value"):
            changes.append({"input": key, "before": (before or {}).get("value"), "after": (after or {}).get("value"),
                            "source_before": (before or {}).get("source"), "source_after": (after or {}).get("source")})
    out["changes"] = changes
    if prev["model_version"] != latest["model_version"]:
        out["model_version_changed"] = True
    return out
