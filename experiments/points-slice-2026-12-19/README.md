# NBA player points over/under: measurement slice (2026-12-19)

**Label: development diagnostic, not an untouched holdout.** March 31 was already inspected in the March experiment.

## Reproduce (offline)

```bash
python -m predictions.points_slice build      # boards -> dataset.json (schedule fields only from the box file)
python -m predictions.points_slice settle     # final-boxes.json -> settled.json (OVER > line, PUSH ==, VOID DNP/missing)
python -m predictions.points_slice evaluate   # walk-forward -> evaluation.json
python -m pytest -q tests/test_points_slice.py
```

`dataset.json` and `settled.json` are regenerated, not committed. `freeze` on the stored boards writes nothing: all 270 snapshots are past tip, so it refuses them. Freezing is shown in the tests on a synthetic future slate.

## Data availability

| Board | First Git commit (UTC, not authenticated) | Earliest tip (UTC) | Verified before tip | Points rows | Unmatched | Snapshots |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 2026-03-29 | 2026-03-30T06:59Z | 2026-03-29T19:30Z | no, excluded | 108 | 13 | 95 |
| 2026-03-30 | 2026-03-30T06:59Z | 2026-03-30T23:00Z | yes | 105 | 10 | 95 |
| 2026-03-31 | 2026-03-31T16:54Z | 2026-03-31T23:00Z | yes | 84 | 4 | 80 |

Settlement: Mar 30 had 92 OVER/UNDER and 3 DNP voids, with 2 rows missing features. Mar 31 had 80 OVER/UNDER, 0 pushes and 0 voids, with 5 rows missing features. The posted 1.91 odds are ignored because they are not executable quotes. The 205 stored Kalshi points records have 0 two-sided books and 0 quote timestamps.

## Results (one fold: train 2026-03-30, test 2026-03-31; 7 test games)

The Mar 30 fold is skipped because no verified earlier date exists.

| Model | n | OVER rate | Accuracy | Brier | Log loss | ECE | Brier − base (95% game-cluster CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| Base rate (prior dates) | 75 | 0.480 | 0.480 | 0.2514 | 0.6959 | 0.0422 | — |
| Archived ensemble → P(OVER) | 75 | 0.480 | 0.480 | 0.2707 | 0.7379 | 0.1329 | +0.0193 [−0.0058, +0.0428] |
| Season avg vs line (logistic) | 75 | 0.480 | 0.560 | 0.2485 | 0.6901 | 0.0484 | −0.0029 [−0.0062, −0.0004] |
| Simple logistic | 75 | 0.480 | 0.427 | 0.2532 | 0.6995 | 0.1163 | +0.0018 [−0.0050, +0.0083] |
| Market (ask-side de-vig) | — | — | — | — | — | — | not available: no executable quotes in stored data |

**Verdict: no reliable signal.** Every test fold has n < 200. The season-average interval sits just below zero, but it rests on 75 rows and 7 game clusters, so it is not evidence of an edge.

**Paper P&L: no priced cohort; paper P&L not computed.** The fill model buys 1 contract at the ask. The fee is `ceil_to_cent(0.07·C·P·(1−P))`, taken from Kalshi's published general fee formula. Verify the current schedule before use. Midpoint fills and the archived 1.91 odds are never used.

## Untouched holdout

`protocol.json` lists the future dates 2027-01-19 to 2027-02-01. `evaluate` refuses to score those dates unless every row has a forecast in the hash-chained log, created before tip.
