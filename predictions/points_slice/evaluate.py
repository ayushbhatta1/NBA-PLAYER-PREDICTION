"""Chronological walk-forward evaluation of P(OVER) forecasts for player points markets."""

from collections import Counter, defaultdict
from dataclasses import replace
import math

import numpy as np

from predictions.evaluate import prob_scores
from predictions.points_slice.contract import parse_utc, validate

DIAGNOSTIC_LABEL = "development diagnostic, not an untouched holdout"
NO_SIGNAL = "no reliable signal"
NO_MARKET = "not available: no executable quotes in stored data"
NO_PNL = "no priced cohort; paper P&L not computed"
FEE_NOTE = "from Kalshi's published general fee formula; verify the current schedule before use"


class HoldoutRefused(ValueError):
    pass


def fee(price, contracts=1, rate=0.07):
    """Taker fee rounded up to the cent: ceil(rate * C * P * (1 - P))."""
    raw = rate * contracts * price * (1 - price)
    return math.ceil(round(raw * 100, 9)) / 100


def market_p_over(quote):
    """De-vigged ask-side implied P(OVER). Never the midpoint; None without both asks."""
    if quote is None or quote.over_ask is None or quote.under_ask is None:
        return None
    return quote.over_ask / (quote.over_ask + quote.under_ask)


def paper_trade(p_over, quote, outcome, rate=0.07):
    """Buy one contract at the ask on the side with positive expected value after fees."""
    options = []
    for side, prob, ask in (("OVER", p_over, quote.over_ask), ("UNDER", 1 - p_over, quote.under_ask)):
        if ask is not None and 0 < ask < 1:
            cost = fee(ask, 1, rate)
            options.append((prob - ask - cost, side, prob, ask, cost))
    if not options or max(options)[0] <= 0:
        return None
    edge, side, prob, ask, cost = max(options)
    payout = 1.0 if outcome == side else 0.0
    return {"side": side, "forecast_prob": prob, "fill_price": ask, "fee": cost, "expected_edge": edge,
            "pnl": payout - ask - cost}


def _logit(p):
    return math.log(p / (1 - p))


def cohort(snapshots):
    """Explicit accounting of every snapshot; returns rows usable for evaluation."""
    counts, rows = defaultdict(Counter), []
    unverified = [s for s in snapshots if not s.availability_verified]
    for s in unverified:
        counts[s.date]["excluded_availability_unverified"] += 1
    stripped = [replace(s, outcome=None) for s in snapshots if s.availability_verified]
    check = validate(stripped, at_forecast=True)
    by_key = {(s.market_id, s.snapshot_id): s for s in snapshots}
    date_of = {s.market_id: s.date for s in snapshots}
    for item in check.rejected:
        counts[date_of[item["market_id"]]][f"rejected_{item['reason']}"] += 1
    for s in check.accepted:
        snap = by_key[(s.market_id, s.snapshot_id)]
        c = counts[snap.date]
        if snap.outcome is None:
            c["unsettled"] += 1
            continue
        if snap.outcome.result == "PUSH":
            c["push"] += 1
            continue
        if snap.outcome.result == "VOID":
            c[f"void_{snap.outcome.reason}"] += 1
            continue
        vals = {k: snap.feature(k) for k in ("season_avg", "l10_avg", "archived_p_over")}
        if any(v is None for v in vals.values()):
            c["missing_features"] += 1
            continue
        c["included"] += 1
        rows.append({"date": snap.date, "game": snap.event.game_id, "market_id": snap.market_id,
                     "tip": snap.event.tip_utc, "y": int(snap.outcome.result == "OVER"), "line": snap.line,
                     "outcome": snap.outcome.result, "quote": snap.quote, **vals})
    return rows, {d: dict(c) for d, c in sorted(counts.items())}


def walk_forward_folds(rows):
    """Each test date is scored by data from strictly earlier dates. A game never spans dates."""
    dates_of_game = defaultdict(set)
    for r in rows:
        dates_of_game[r["game"]].add(r["date"])
    split = [g for g, ds in dates_of_game.items() if len(ds) > 1]
    if split:
        raise ValueError(f"games appear on more than one date: {split}")
    folds = []
    for d in sorted({r["date"] for r in rows}):
        train = [r for r in rows if r["date"] < d]
        test = [r for r in rows if r["date"] == d]
        assert not {r["game"] for r in train} & {r["game"] for r in test}
        folds.append((d, train, test))
    return folds


def fit(X, y, ridge=1.0):
    """Ridge logistic regression by Newton steps; the intercept (column 0) is unpenalized."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    penalty = np.diag([0.0] + [ridge] * (X.shape[1] - 1))
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        probs = 1 / (1 + np.exp(-(X @ beta)))
        step = np.linalg.solve((X.T * probs * (1 - probs)) @ X + penalty, X.T @ (probs - y) + penalty @ beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            return beta
    raise ValueError("logistic fit did not converge")


def _predict(train, test, vector, ridge=1.0):
    beta = fit([[1, *vector(r)] for r in train], [r["y"] for r in train], ridge)
    return [float(1 / (1 + np.exp(-np.dot([1, *vector(r)], beta)))) for r in test], beta.tolist()


def _metrics(probs, ys):
    scores = prob_scores(probs, ys)
    return {"n": len(ys), "over_rate": sum(ys) / len(ys),
            "accuracy": sum(int(p >= 0.5) == y for p, y in zip(probs, ys)) / len(ys), **scores}


def cluster_bootstrap(diffs, games, replicates=2000, seed=20261219):
    """Game-cluster bootstrap 95% interval for a mean per-row difference."""
    sums = defaultdict(lambda: [0.0, 0])
    for d, g in zip(diffs, games):
        sums[g][0] += d
        sums[g][1] += 1
    if len(sums) < 2:
        return None
    clusters = np.array([sums[g] for g in sorted(sums)])
    rng = np.random.default_rng(seed)
    draws = clusters[rng.integers(0, len(clusters), size=(replicates, len(clusters)))].sum(axis=1)
    return np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist()


def verdict(fold_ns, interval, min_n):
    if not fold_ns or min(fold_ns) < min_n:
        return f"{NO_SIGNAL} (a test fold has n < {min_n})"
    if interval is None or interval[0] <= 0 <= interval[1] or interval[0] > 0:
        return f"{NO_SIGNAL} (95% CI for Brier difference vs base rate does not exclude zero on the better side)"
    return "candidate signal on development data; confirm on an untouched holdout"


def _holdout_gate(test, holdout_dates, log_records):
    held = [r for r in test if r["date"] in holdout_dates]
    if not held:
        return None
    if log_records is None:
        raise HoldoutRefused("holdout dates present but no frozen forecast log was supplied")
    from predictions.points_slice.forecast_log import check_for_settlement
    check_for_settlement(log_records)
    frozen = {}
    for rec in log_records:
        if parse_utc(rec["created_at"]) < parse_utc(rec["tip_utc"]):
            frozen[rec["market_id"]] = rec["p_over"]
    missing = [r["market_id"] for r in held if r["market_id"] not in frozen]
    if missing:
        raise HoldoutRefused(f"holdout rows without a forecast frozen before tip: {len(missing)}")
    return frozen


def run(snapshots, protocol, log_records=None):
    rows, accounting = cohort(snapshots)
    holdout = set(protocol["holdout_dates"])
    min_n, boot = protocol["min_test_n_per_fold"], protocol["bootstrap"]
    rate = protocol["fee"]["rate"]
    models = {
        "base_rate_prior_dates": None,
        "season_avg_vs_line_logistic": lambda r: [r["season_avg"] - r["line"]],
        "archived_ensemble_p_over": None,
        "simple_logistic": lambda r: [r["season_avg"] - r["line"], r["l10_avg"] - r["line"],
                                      _logit(r["archived_p_over"])],
    }
    folds_out, pooled = [], defaultdict(list)
    for date, train, test in walk_forward_folds(rows):
        if not train or len({r["y"] for r in train}) < 2:
            folds_out.append({"test_date": date, "skipped": "no prior-date training data with both outcomes",
                              "test_n": len(test)})
            continue
        frozen = _holdout_gate(test, holdout, log_records)
        ys, base = [r["y"] for r in test], sum(r["y"] for r in train) / len(train)
        probs = {"base_rate_prior_dates": [base] * len(test),
                 "archived_ensemble_p_over": [r["archived_p_over"] for r in test]}
        coefs = {}
        for name, vec in models.items():
            if vec is not None:
                probs[name], coefs[name] = _predict(train, test, vec)
        if frozen is not None:
            probs["frozen_log_p_over"] = [frozen[r["market_id"]] for r in test]
        market = [market_p_over(r["quote"]) for r in test]
        fold = {"test_date": date, "label": "holdout" if date in holdout else DIAGNOSTIC_LABEL,
                "train_dates": sorted({r["date"] for r in train}), "train_n": len(train),
                "train_games": len({r["game"] for r in train}), "test_games": len({r["game"] for r in test}),
                "prior_over_rate": base, "coefficients_intercept_first": coefs,
                "season_rule_accuracy": sum(int(r["season_avg"] > r["line"]) == r["y"] for r in test) / len(test),
                "models": {k: _metrics(v, ys) for k, v in probs.items()}}
        if all(m is not None for m in market):
            fold["models"]["market_ask_devig"] = _metrics(market, ys)
            probs["market_ask_devig"] = market
        else:
            fold["market_ask_devig"] = NO_MARKET
        folds_out.append(fold)
        for k, v in probs.items():
            pooled[k].extend(v)
        pooled["_y"].extend(ys)
        pooled["_game"].extend(r["game"] for r in test)
        pooled["_base"].extend([base] * len(test))
        pooled["_rows"].extend(test)

    scored = [f for f in folds_out if "models" in f]
    fold_ns = [f["models"]["base_rate_prior_dates"]["n"] for f in scored]
    comparisons = {}
    names = [k for k in pooled if not k.startswith("_") and k != "base_rate_prior_dates"]
    for name in [k for k in names if len(pooled[k]) == len(pooled["_y"])]:
        diffs = [(p - y) ** 2 - (b - y) ** 2 for p, y, b in zip(pooled[name], pooled["_y"], pooled["_base"])]
        ci = cluster_bootstrap(diffs, pooled["_game"], boot["replicates"], boot["seed"])
        comparisons[name] = {"brier_minus_base_rate": sum(diffs) / len(diffs), "ci95": ci,
                             "verdict": verdict(fold_ns, ci, min_n)}
    trades = defaultdict(list)
    for name in ("archived_ensemble_p_over", "simple_logistic"):
        for p, r in zip(pooled.get(name, []), pooled["_rows"]):
            if r["quote"] is not None:
                t = paper_trade(p, r["quote"], r["outcome"], rate)
                if t:
                    trades[name].append({"market_id": r["market_id"], **t})
    priced = any(r["quote"] is not None for r in pooled["_rows"])
    pnl = {k: {"trades": len(v), "pnl": sum(t["pnl"] for t in v), "detail": v} for k, v in trades.items()}
    return {"label": DIAGNOSTIC_LABEL if not any(f.get("label") == "holdout" for f in scored) else "includes holdout",
            "accounting": accounting, "folds": folds_out, "pooled_comparisons_vs_base_rate": comparisons,
            "verdict_rule": f"'{NO_SIGNAL}' if any test fold has n < {min_n} or the game-cluster bootstrap "
                            "95% CI of (model Brier - base-rate Brier) does not lie entirely below zero",
            "paper_pnl": pnl if priced else NO_PNL,
            "fill_model": {"rule": "buy 1 contract at the ask of the side with positive EV after fee",
                           "fee": f"ceil_to_cent({rate} * C * P * (1 - P))", "fee_source": FEE_NOTE,
                           "never": "midpoint execution or the archived 1.91 posted odds"}}
