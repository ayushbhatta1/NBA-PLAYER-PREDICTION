# Frozen NBA board experiment

Could the archived ensemble and a player's season average jointly beat an always-UNDER rule on a later slate? The protocol fixes the development dates, holdout date, two features, ridge penalty and decision threshold. Forecasts come only from the dated full-board files. Settlements come independently from final box scores. The pipeline never reads results or postgame features from a graded prediction row.

## Reproduce

From the repository root, run:

```bash
python -m predictions.backtesting.board_experiment > /tmp/nba-experiment.json
python -m pytest -q tests/test_board_experiment.py
```

The command is offline and requires NumPy. The report includes the SHA-256 of every input, dates, exclusions, fitted coefficients, calibration bins and per-date metrics. A CPU run in the development workspace took a median of 0.13 seconds across five warm runs, excluding Python process startup. The bundled results record the original run. Minor floating-point differences are possible across platforms.

To refresh final statistics for verification, write to a new file:

```bash
python -m predictions.backtesting.final_boxes experiments/march-2026/protocol.json /tmp/final-boxes.json
```

The downloader reads the ESPN NBA scoreboard for each Eastern calendar date and each final game summary. All 24 game IDs, start times and the six counting stats used for settlement are in the bundle. Each game can be checked at `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event=<id>`. Scores and model probabilities can be compared independently using the board files in Git. For example, see the [March 31 scoreboard](https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=20260331).

## Cohorts

| Date | Role | Games | Board | Included | No pick | Unmatched or ambiguous | DNP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| March 29 | Development | 9 | 828 | 698 | 8 | 76 | 46 |
| March 30 | Development | 8 | 760 | 656 | 28 | 57 | 19 |
| March 31 | Holdout | 7 | 548 | 485 | 35 | 28 | 0 |

Settlement requires an exact normalized player name, a unique match on the game date and an exact team match whenever the board supplies a team. Punctuation and accents are normalized; initials and suffixes are retained. Combo markets add the underlying counts. Ties and missing features are excluded. All 698 March 29 outcome directions that we matched agreed with the archived grading file. These conservative joins reduce coverage and can change the player mix.

## Forecast and holdout results

The model uses log odds for the archived probability of OVER and the difference between log-transformed season average and line. A logistic regression fits those two coefficients and an unpenalized intercept on March 29–30. The experiment freezes that fit throughout March 31. Probabilities and calibration metrics in this report always target OVER. The archived direction can differ from a classification based on its probability alone.

| Method | Accuracy | OVER recall | Brier | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived pick and probability | 49.28% | 23.45% | 0.2652 | 0.7255 | 0.1018 |
| Two-feature model | 50.52% | 27.88% | 0.2503 | 0.6938 | 0.0338 |
| Development OVER rate | 53.40% | 0.00% | 0.2489 | 0.6909 | 0.0045 |
| Always UNDER | 53.40% | 0.00% | — | — | — |
| Always OVER | 46.60% | 100.00% | — | — | — |

The two-feature model recovered 63 of 226 OVERs, compared with 53 for the archived picks. Always UNDER was correct on 259 of 485. The model's accuracy gap versus always UNDER was −2.89 percentage points. A descriptive game-cluster bootstrap (2,000 replicates, seed 20260331) put the 2.5th and 97.5th percentiles at −6.12 and 0.00 points. One date with seven games cannot quantify variation across slates. The simpler probability baseline also had better Brier score.

Git records the March 29 and 30 boards first in commit `243e175` at March 29 23:59 PDT, after the March 29 slate. The March 31 board appears in `e659b00` at 09:54 PDT, before that slate. Git commit timestamps do not authenticate upstream model training or feature capture times.

A post-hoc sensitivity run removes March 29 from training and holds March 31 fixed. Accuracy falls to 47.22%, OVER recall rises to 64.60% and Brier score worsens to 0.2529. This instability across two short training windows warrants additional dates. Reproduce it with `python -m predictions.backtesting.board_experiment --protocol experiments/march-2026/sensitivity-protocol.json`.

Only the new fit has a verified date-disjoint holdout. The upstream boards lack immutable pregame capture timestamps and training-cutoff manifests. The historical files establish what was archived, but cannot prove when each input became available relative to tipoff. This retrospective result does not establish a live trading edge.

## Market comparison

The March 31 archive contains 810 Kalshi prop records, zero with a usable two-sided bid/ask and no quote capture timestamp. Posted book odds on the scored boards are uniformly 1.91 or missing. Consequently there is no priced matched cohort or net ROI estimate.

To supply verifiable quotes for a future run, add `opening-quotes.json` alongside the protocol. The top-level keys are board dates. Each date contains a list of records with `player`, `stat`, `line`, `over_decimal`, `under_decimal`, and timezone-aware `observed_at`. Use a single predetermined sportsbook and decision time. The pipeline matches player, stat and line exactly, rejects duplicate identities, and excludes quotes at or after tipoff. It compares the de-vigged market probability with the model on the exact same rows. For a tradable return experiment also record executable prices, trade side, payout rules and fees.

## Next prospective run

Record timestamped board snapshots, stable player/game IDs, source quote timestamps and upstream model training cutoffs before the first game. Freeze a new protocol before observing results. Keep the March 31 labels out of future holdout claims once they have been inspected.
