"""Reproducible evaluation of graded prop boards stored in this repository.

Usage (from the repository root)::

    python -m predictions.evaluate            # table report
    python -m predictions.evaluate --json     # machine-readable report

Every graded day under ``predictions/YYYY-MM-DD/`` is scored in date order.
The report compares pick accuracy with fixed baselines on the same settled
picks and scores each stored probability with Brier score, log loss and
expected calibration error. The only fitted baseline (the prior-days hit rate)
uses graded days strictly before the day it scores. Nothing here is random and
nothing touches the network.
"""

import argparse
import glob
import json
import math
import os
import re
import sys

PRED_DIR = os.path.dirname(os.path.abspath(__file__))
SETTLED = ("HIT", "MISS")
EPS = 1e-6
# Probability that the pick hits, per stored model output.
PROB_COLUMNS = {
    "ensemble_prob": lambda r: r.get("ensemble_prob"),
    "xgb_prob_calibrated": lambda r: r.get("xgb_prob_calibrated"),
    "sim_prob": lambda r: r.get("sim_prob"),
    "reg_pick_prob": lambda r: r.get("reg_over_prob") if r.get("direction") == "OVER" else r.get("reg_under_prob"),
}


def load_graded(pred_dir=PRED_DIR):
    """Return ``{date: [settled rows]}`` for every graded board, oldest first."""
    by_date = {}
    for path in sorted(glob.glob(os.path.join(pred_dir, "*", "*.json"))):
        date = os.path.basename(os.path.dirname(path))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            continue
        settled = [
            r for r in rows
            if isinstance(r, dict) and r.get("result") in SETTLED and r.get("direction") in ("OVER", "UNDER")
        ]
        if settled:
            by_date.setdefault(date, []).extend(settled)
    return dict(sorted(by_date.items()))


def _hit(row):
    return 1 if row["result"] == "HIT" else 0


def _actual_direction(row):
    if row["result"] == "HIT":
        return row["direction"]
    return "UNDER" if row["direction"] == "OVER" else "OVER"


def prob_scores(probs, outcomes, n_bins=10):
    """Brier score, log loss and expected calibration error for paired lists."""
    n = len(probs)
    if n == 0:
        return None
    brier = sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / n
    logloss = -sum(
        y * math.log(min(max(p, EPS), 1 - EPS)) + (1 - y) * math.log(1 - min(max(p, EPS), 1 - EPS))
        for p, y in zip(probs, outcomes)
    ) / n
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if idx:
            mean_p = sum(probs[i] for i in idx) / len(idx)
            rate = sum(outcomes[i] for i in idx) / len(idx)
            bins.append({"low": lo, "high": hi, "n": len(idx), "mean_prob": mean_p, "hit_rate": rate})
    ece = sum(b["n"] * abs(b["mean_prob"] - b["hit_rate"]) for b in bins) / n
    return {
        "n": n,
        "brier": brier,
        "log_loss": logloss,
        "ece": ece,
        "mean_prob": sum(probs) / n,
        "hit_rate": sum(outcomes) / n,
        "bins": bins,
    }


def evaluate_rows(rows, prior_hit_rate=None):
    """Score one set of settled picks against fixed baselines."""
    hits = [_hit(r) for r in rows]
    actual = [_actual_direction(r) for r in rows]
    n = len(rows)
    report = {
        "n": n,
        "pick_accuracy": sum(hits) / n,
        "baselines": {
            "always_under_accuracy": sum(a == "UNDER" for a in actual) / n,
            "always_over_accuracy": sum(a == "OVER" for a in actual) / n,
        },
        "probabilities": {},
    }
    constant_baselines = {"constant_0.5": 0.5}
    if prior_hit_rate is not None:
        constant_baselines["prior_days_hit_rate"] = prior_hit_rate
    for name, value in constant_baselines.items():
        report["probabilities"][name] = prob_scores([value] * n, hits)

    for name, getter in PROB_COLUMNS.items():
        pairs = [(getter(r), h) for r, h in zip(rows, hits)]
        pairs = [(float(p), h) for p, h in pairs if isinstance(p, (int, float)) and 0 <= p <= 1]
        if pairs:
            report["probabilities"][name] = prob_scores([p for p, _ in pairs], [h for _, h in pairs])

    odds = {r.get("prop_odds") for r in rows if r.get("prop_odds") is not None}
    report["market_prices"] = (
        "varied prices present" if len(odds) > 1
        else "none: every stored price is the same default (%s), so no market baseline" % (odds.pop() if odds else "n/a")
    )
    return report


def evaluate(pred_dir=PRED_DIR):
    """Walk-forward report: each day scored with baselines fitted on earlier days only."""
    graded = load_graded(pred_dir)
    days, seen = {}, []
    for date, rows in graded.items():
        prior = sum(_hit(r) for r in seen) / len(seen) if seen else None
        days[date] = evaluate_rows(rows, prior_hit_rate=prior)
        seen.extend(rows)
    pooled = evaluate_rows(seen) if seen else None
    return {"dates": list(days), "days": days, "pooled": pooled}


def _pct(x):
    return "    n/a" if x is None else f"{100 * x:6.1f}%"


def format_report(report):
    if not report["dates"]:
        return "No graded boards found under predictions/YYYY-MM-DD/."
    out = []
    for date in report["dates"]:
        out.append(_format_section(f"Graded day {date}", report["days"][date]))
    if len(report["dates"]) > 1:
        out.append(_format_section("All graded days (pooled)", report["pooled"]))
    out.append(
        "Notes: probabilities are model estimates that a pick hits, not guarantees.\n"
        "Lower Brier / log loss / ECE is better. A model should beat constant_0.5 and,\n"
        "where shown, prior_days_hit_rate before its estimates are trusted."
    )
    return "\n\n".join(out)


def _format_section(title, r):
    b = r["baselines"]
    lines = [
        title,
        "=" * len(title),
        f"Settled picks (HIT/MISS; pushes, DNPs and skips excluded): {r['n']}",
        "",
        f"{'Direction accuracy':<34}{'value':>8}",
        f"{'-' * 34}{'-' * 8}",
        f"{'Model picks':<34}{_pct(r['pick_accuracy']):>8}",
        f"{'Baseline: always UNDER':<34}{_pct(b['always_under_accuracy']):>8}",
        f"{'Baseline: always OVER':<34}{_pct(b['always_over_accuracy']):>8}",
        "",
        f"{'Probability (P pick hits)':<26}{'n':>6}{'mean':>9}{'hit':>9}{'Brier':>8}{'logloss':>9}{'ECE':>7}",
        f"{'-' * 26}{'-' * 48}",
    ]
    for name, s in r["probabilities"].items():
        if s is None:
            continue
        lines.append(
            f"{name:<26}{s['n']:>6}{_pct(s['mean_prob']):>9}{_pct(s['hit_rate']):>9}"
            f"{s['brier']:>8.4f}{s['log_loss']:>9.4f}{s['ece']:>7.3f}"
        )
    if "prior_days_hit_rate" not in r["probabilities"]:
        lines.append("(prior_days_hit_rate needs an earlier graded day; none available)")
    lines.append(f"Market prices: {r['market_prices']}")
    return "\n".join(lines)


def _jsonable(report):
    return json.loads(json.dumps(report, default=float))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate graded prop boards in this repository.")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--pred-dir", default=PRED_DIR, help="folder holding YYYY-MM-DD/ graded boards")
    args = parser.parse_args(argv)
    report = evaluate(args.pred_dir)
    if args.json:
        json.dump(_jsonable(report), sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
