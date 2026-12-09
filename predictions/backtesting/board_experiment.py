"""Evaluate frozen NBA prop boards with a date-disjoint development and holdout split."""

import argparse
from collections import Counter, defaultdict
from datetime import date as calendar_date, datetime
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np

from predictions.evaluate import prob_scores

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "experiments" / "march-2026"
FEATURES = ["ensemble_log_odds_over", "log1p_season_avg_minus_log1p_line"]
COMBOS = {"pa": ["pts", "ast"], "ra": ["reb", "ast"], "pr": ["pts", "reb"], "pra": ["pts", "reb", "ast"]}
TINY = 1e-6


def name_key(value):
    return "".join(c.lower() for c in unicodedata.normalize("NFKD", value) if c.isalnum())


def identity(row):
    return name_key(row["player"]), row["stat"], float(row["line"])


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def features(row):
    """Use only columns from the archived forecast, never postgame fields."""
    p, season, line = row.get("ensemble_prob"), row.get("season_avg"), row.get("line")
    if not finite(p) or not 0 <= p <= 1 or not finite(season) or season < 0 or not finite(line) or line < 0:
        return None
    over = p if row["direction"] == "OVER" else 1 - p
    clipped = min(max(over, TINY), 1 - TINY)
    return over, [math.log(clipped / (1 - clipped)), math.log1p(season) - math.log1p(line)]


def quote_probability(quote, start):
    """Only accept two-sided decimal quotes observed before the matched game's start."""
    if not quote:
        return None
    over, under = quote.get("over_decimal"), quote.get("under_decimal")
    if not all(finite(v) and v > 1 for v in (over, under)):
        return None
    try:
        observed = datetime.fromisoformat(quote["observed_at"])
        if observed >= datetime.fromisoformat(start):
            return None
    except (KeyError, ValueError, TypeError):
        return None
    return (1 / over) / (1 / over + 1 / under)


def join_day(board, games, quotes=()):
    players = defaultdict(list)
    for game in games:
        for athlete in game["players"]:
            players[name_key(athlete["name"])].append((athlete, game["starts_at"], game["id"]))
    quote_index = {}
    for quote in quotes:
        key = identity(quote)
        if key in quote_index:
            raise ValueError(f"Quote identity occurs twice: {key}")
        quote_index[key] = quote

    rows, counts, seen = [], Counter(), set()
    for row in board:
        if row.get("direction") not in ("OVER", "UNDER") or row.get("tier") == "SKIP" or "error" in row:
            counts["no_pick"] += 1
            continue
        if not row.get("player") or not finite(row.get("line")):
            counts["missing_identity"] += 1
            continue
        key = identity(row)
        if key in seen:
            raise ValueError(f"Board identity occurs twice: {key}")
        seen.add(key)
        matches = players.get(key[0], [])
        if row.get("team"):
            matches = [m for m in matches if m[0]["team"] == row["team"]]
        if len(matches) != 1:
            counts["unmatched_or_ambiguous"] += 1
            continue
        athlete, start, game_id = matches[0]
        stats = athlete["stats"]
        if stats is None:
            counts["dnp"] += 1
            continue
        components = COMBOS.get(key[1], [key[1]])
        if not all(s in stats for s in components):
            counts["unsupported_stat"] += 1
            continue
        actual = sum(stats[s] for s in components)
        if actual == key[2]:
            counts["push"] += 1
            continue
        inputs = features(row)
        if inputs is None:
            counts["missing_features"] += 1
            continue
        prob, vector = inputs
        rows.append((int(actual > key[2]), row["direction"] == "OVER", prob,
                     vector, quote_probability(quote_index.get(key), start), game_id))
        counts["included"] += 1
    return rows, dict(counts)


def fit(rows, ridge):
    """Regularized logistic model, intercept unpenalized, all fitting on prior dates."""
    if len({r[0] for r in rows}) != 2:
        raise ValueError("Development data needs settled OVER and UNDER outcomes")
    X = np.array([[1, *r[3]] for r in rows])
    y = np.array([r[0] for r in rows])
    penalty = np.diag([0.0, ridge, ridge])
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        z = X @ beta
        probs = np.exp(-np.logaddexp(0, -z))
        weights = probs * (1 - probs)
        step = np.linalg.solve((X.T * weights) @ X + penalty, X.T @ (probs - y) + penalty @ beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            return beta
    raise ValueError("Logistic fit did not converge")


def metrics(labels, picks, probs=None):
    n = len(labels)
    if not n:
        return None
    hits = sum(y == p for y, p in zip(labels, picks, strict=True))
    true_over = sum(labels)
    recall = sum(y == p == 1 for y, p in zip(labels, picks, strict=True)) / true_over if true_over else None
    result = {"n": n, "accuracy": hits / n, "over_recall": recall, "actual_over": true_over, "predicted_over": sum(picks)}
    if probs is not None:
        result["calibration"] = prob_scores(probs, labels)
    return result


def scores(rows, beta, base_rate, threshold):
    labels = [r[0] for r in rows]
    probs = [float(np.exp(-np.logaddexp(0, -np.dot([1, *r[3]], beta)))) for r in rows]
    matched = [i for i, r in enumerate(rows) if r[4] is not None]
    market = [rows[i][4] for i in matched]
    subset = [labels[i] for i in matched]
    by_game = defaultdict(lambda: [0, 0])
    for row, prob in zip(rows, probs, strict=True):
        y = row[0]
        by_game[row[5]][0] += int((prob >= threshold) == y) - int(y == 0)
        by_game[row[5]][1] += 1
    uncertainty = {"games": len(by_game), "ridge_minus_under_accuracy_interval": None}
    if len(by_game) >= 2:
        clusters = np.array([by_game[game] for game in sorted(by_game)])
        rng = np.random.default_rng(20260331)
        totals = clusters[rng.integers(0, len(clusters), size=(2000, len(clusters)))].sum(axis=1)
        uncertainty["ridge_minus_under_accuracy_interval"] = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()
    return {
        "game_cluster_bootstrap": uncertainty,
        "archived_picks": metrics(labels, [r[1] for r in rows], [r[2] for r in rows]),
        "always_under": metrics(labels, [False] * len(rows)),
        "always_over": metrics(labels, [True] * len(rows)),
        "development_rate": metrics(labels, [base_rate >= threshold] * len(rows), [base_rate] * len(rows)),
        "ridge_logistic": metrics(labels, [p >= threshold for p in probs], probs),
        "market": metrics(subset, [p >= threshold for p in market], market),
        "ridge_on_market_rows": metrics(subset, [probs[i] >= threshold for i in matched], [probs[i] for i in matched]),
    }


def run(bundle=BUNDLE, pred_dir=ROOT / "predictions", protocol=None):
    digests = {}

    def load(path, label):
        raw = path.read_bytes()
        digests[label] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    config = load(protocol or bundle / "protocol.json", "protocol")
    dev, test = config["development"], config["holdout"]
    dates = dev + test
    if not dev or not test or sorted(set(dates)) != dates or any(calendar_date.fromisoformat(d).isoformat() != d for d in dates):
        raise ValueError("Development dates must strictly precede all holdout dates")
    if config["version"] != 1 or config["features"] != FEATURES or config["target"] != "actual > archived line":
        raise ValueError("Unsupported experiment protocol")
    threshold, ridge = config["decision_threshold"], config["ridge"]
    if not finite(ridge) or ridge <= 0 or not finite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid ridge or decision threshold")
    boxes = load(bundle / "final-boxes.json", "final boxes")
    quotes = load(bundle / "opening-quotes.json", "dated opening quotes") if (bundle / "opening-quotes.json").exists() else {}
    coverage, days = {}, {}
    for d in dates:
        board = load(pred_dir / d / f"{d}_full_board.json", f"board {d}")
        days[d], coverage[d] = join_day(board, boxes[d], quotes.get(d, []))

    train = [r for d in dev for r in days[d]]
    beta = fit(train, ridge)
    prior = sum(r[0] for r in train) / len(train)
    reports = {d: scores(days[d], beta, prior, threshold) for d in test}
    return {"protocol": config, "sha256": digests, "coverage": coverage, "training_n": len(train),
            "development_over_rate": prior, "coefficients_intercept_first": beta.tolist(),
            "holdout_days": reports, "pooled_holdout": scores([r for d in test for r in days[d]], beta, prior, threshold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--pred-dir", type=Path, default=ROOT / "predictions")
    parser.add_argument("--protocol", type=Path, help="alternate date split for sensitivity analysis")
    args = parser.parse_args()
    print(json.dumps(run(args.bundle, args.pred_dir, args.protocol), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
