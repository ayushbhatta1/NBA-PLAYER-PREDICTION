# NBA Player Prop Prediction Pipeline

A personal research project that analyses NBA player prop lines (points,
rebounds, assists, threes, steals, blocks and combos). It parses a
sportsbook board, pulls player game logs and game context, scores each
line with a rule-based projection plus several ML models, builds parlay
candidates, and grades the picks after the games.

Everything it produces is a **model estimate**. Nothing here is a lock, a
guarantee or betting advice.

## Setup

Python 3.12 or newer (CI runs 3.13).

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # runtime dependencies
pip install -e ".[dev]"                    # optional: pytest + ruff, `nba-evaluate` command
cp .env.example .env                       # only if you use the SGO or Kalshi clients
```

Optional model backends (`catboost`, `lightgbm`, `optuna`) are in the
`extra-models` extra. `mlp_model.py` and `rescore_graded.py` also need
PyTorch, which is not listed in `requirements.txt`.

### Configuration

Settings are read from the environment or a git-ignored `.env`
(`predictions/config.py`):

| Variable | Used by | Notes |
|---|---|---|
| `SGO_API_KEY` | `sgo_client.py`, `collect_daily_props.sh` | Sports Game Odds API key |
| `NBA_CACHE_DIR` | config | Where fetched data (game logs, team rankings, SGO, Kalshi and play-by-play responses) is cached. Relative paths start at the repo root. Default `predictions/cache/`. Trained models and generated training data always stay in `predictions/cache/`. |
| `NBA_LOG_LEVEL` | config | Defaults to `INFO` |

Never commit `.env` or keys.

## Evaluate the bundled graded board (offline)

```bash
python -m predictions.evaluate          # table
python -m predictions.evaluate --json   # machine-readable
```

The evaluator scores every graded board under `predictions/YYYY-MM-DD/`
in date order. For each day it reports pick accuracy next to
always-UNDER and always-OVER baselines on the same settled picks, and
Brier score, log loss and expected calibration error (ECE) for each stored
probability next to a constant 50% baseline. When earlier graded days
exist it adds a prior-days hit-rate baseline fitted only on those days.
It makes no network calls and has no randomness.

### Three-day frozen-board experiment

An independent final-box-score reconstruction covers the March 29–31 boards. A two-feature logistic model trained on March 29–30 recovered 63 of 226 OVERs on March 31. Its 50.52% direction accuracy trailed the always-UNDER baseline of 53.40% on 485 matched props. The report includes calibration, exclusions, game-level uncertainty and market coverage. [Reproduce the experiment](experiments/march-2026/README.md).

### Current results

Run on 2026-12-09 with `python -m predictions.evaluate` against the one
graded board in the repository (`predictions/2026-03-29/v4_graded_775_lines.json`):

| Direction accuracy (775 settled picks) | |
|---|---|
| Model picks | 57.8% |
| Baseline: always UNDER | 58.8% |
| Baseline: always OVER | 41.2% |

| Probability that the pick hits | Mean | Brier | Log loss | ECE |
|---|---|---|---|---|
| Constant 50% baseline | 50.0% | 0.2500 | 0.6931 | 0.078 |
| `ensemble_prob` | 53.7% | 0.2435 | 0.6800 | 0.062 |
| `xgb_prob_calibrated` | 54.7% | 0.2460 | 0.6856 | 0.054 |
| `sim_prob` | 51.4% | 0.2606 | 0.7187 | 0.128 |
| `reg_pick_prob` | 50.6% | 0.2739 | 0.7543 | 0.164 |

Read these with care:

- On this day the model's direction calls were **less accurate than
  always picking UNDER**.
- The ensemble and calibrated XGBoost probabilities scored slightly
  better than a coin flip on Brier score and log loss. The simulation and
  regression probabilities scored worse than a coin flip.
- This is one day of picks. The repository cannot show whether the
  models that produced these probabilities were trained before that day,
  and one day is far too little to establish an edge.
- Every stored price is the same default (decimal 1.91, i.e. -110), so
  there is no closing-line or market-implied baseline and no real ROI
  can be computed.

Performance figures quoted elsewhere in the code, commit history or
`CLAUDE.md` (backtest hit rates, AUCs, ROI) were not reproduced: the
training data they came from lives in the git-ignored `predictions/cache/`
and is not in the repository.

The older per-day evaluator still works:

```bash
python predictions/eval_metrics.py 2026-03-29
```

It writes `eval_metrics.json` beside the graded file and updates
`predictions/logs/eval_tracker.json`.

## Running the pipeline (needs live data)

```bash
# Parse a sportsbook board
python3 predictions/parse_board.py < board.txt > /tmp/board.json

# Train the focused model on today's lines
python3 predictions/train_current_lines.py --board /tmp/board.json

# Train / cross-validate the main XGBoost model (needs cached training data)
python3 predictions/xgb_model.py train
python3 predictions/xgb_model.py eval

# Full run (research + analysis + parlays) and next-day grading
python3 predictions/run_board_v5.py 2026-03-20 /tmp/board.json
python3 predictions/grade_results.py 2026-03-19
```

### How models are validated

- **Walk-forward splits** (`predictions/walk_forward.py`): each graded
  day is scored by a model trained only on rows dated before it
  (historical CSV rows, backfill before that day, earlier graded days).
- **Early stopping** uses the latest slice of the training window, never
  the test day.
- **Rolling features** (L3/L5/L10, season averages, hit rates) use prior
  games only.
- **Season-to-date team rankings** are a single snapshot, so backfilled
  games played before the snapshot was saved get no matchup features.
- **Imputation and scaling** in secondary-model CV are fitted on
  training rows only.
- **Randomness** is seeded. Monte Carlo draws are seeded from their
  inputs, so the same game log always gives the same result.

## Data sources

| Source | How it is used | Terms |
|---|---|---|
| NBA.com stats via [`nba_api`](https://github.com/swar/nba_api) | Game logs, team stats, box scores, officials | NBA.com terms of use apply; `nba_api` is MIT-licensed |
| ESPN public scoreboard endpoints | Schedules, spreads, injuries, news | Undocumented API, no stated licence; for personal use |
| [PBPStats](https://www.pbpstats.com) API | Pace, on/off and WOWY splits | Free, no auth; no licence stated in this repo |
| [Sports Game Odds](https://sportsgameodds.com) API | Multi-book prop lines, historical odds | Needs `SGO_API_KEY`; subject to the provider's plan terms |
| [Kalshi](https://kalshi.com) API | Exchange prices for NBA markets | Subject to Kalshi's API terms |
| `nbainjuries` package | Official injury report | Optional |
| *NBA Database (1947 - Present)* CSV | Historical fallback for synthetic training rows | Not included; git-ignored |
| Bundled JSON (`predictions/2026-03-*/`, `board_*.json`) | Boards, analysed props and one graded day | Generated by this pipeline |

The repository does not state licences for third-party data beyond the above.
Check each provider's terms before redistributing data.

## Architecture

```
Board Text → parse_board.py → Parsed Props (JSON)
                                    ↓
                          run_board_v5.py (orchestrator)
                                    ↓
                    ┌───────────────┼───────────────┐
                    ↓               ↓               ↓
            game_researcher.py  nba_fetcher.py  venue_data.py
            (parallel agents)   (NBA API data)  (arena/travel)
                    ↓               ↓               ↓
                    └───────────────┼───────────────┘
                                    ↓
                          analyze_v3.py (15-layer pipeline)
                                    ↓
                    ┌───────────────┼───────────────┐
                    ↓               ↓               ↓
            correlations.py   matchup_scanner.py  game_flow.py
            (enrichment)      (defense-first)     (blowout risk)
                    ↓               ↓               ↓
                    └───────────────┼───────────────┘
                                    ↓
                    ┌───────────────┼───────────────┐
                    ↓               ↓               ↓
              xgb_model.py    mlp_model.py    model_arena.py
              (XGBoost)       (MLP NN)        (10-model ensemble)
                    ↓               ↓               ↓
                    └───────────────┼───────────────┘
                                    ↓
                          ensemble_prob (calibrated)
                                    ↓
                    ┌───────────────┼───────────────┐
                    ↓               ↓               ↓
            parlay_nexus.py   parlay_engine.py  parlay_optimizer.py
            (NEXUS v4 primary) (Engine backup)  (correlation-aware)
                    ↓               ↓               ↓
                    └───────────────┼───────────────┘
                                    ↓
                          Output: predictions/YYYY-MM-DD/
```

## Module reference

### Core Pipeline
| Module | Purpose |
|--------|---------|
| `run_board_v5.py` | Main orchestrator — runs everything end-to-end |
| `parse_board.py` | Parses raw sportsbook text into structured JSON |
| `analyze_v3.py` | 15-layer per-prop analysis (v13 market-calibrated) |
| `daily_pipeline.py` | One-command: grade yesterday + retrain + run today |

### Data Sources
| Module | Purpose |
|--------|---------|
| `nba_fetcher.py` | NBA API wrapper — game logs, team rankings, box scores |
| `game_researcher.py` | Parallel research agents — injuries, spreads, B2B, news |
| `venue_data.py` | Static arena altitude/timezone/lat-lng for all 30 teams |
| `sgo_client.py` | Sports Game Odds API — multi-book sportsbook lines |
| `pbp_client.py` | PBPStats.com API — pace, WOWY, on/off splits |

### ML Models
| Module | Purpose |
|--------|---------|
| `xgb_model.py` | XGBoost classifier — 143 features, primary scorer |
| `mlp_model.py` | MLP neural network — ensemble partner for XGBoost |
| `model_arena.py` | 10-model arena — trains diverse models, keeps top 5 |
| `regression_model.py` | XGBRegressor — predicts actual stat values, not just hit/miss |
| `train_current_lines.py` | Focused training — uses today's real sportsbook lines |
| `nn_embedder.py` | Deep NN — extracts 32-dim learned embeddings |
| `meta_learner.py` | Stacked meta-learner — learned model blending |
| `sim_model.py` | Monte Carlo simulation — KDE on L10 game logs |

### Parlay Builders
| Module | Purpose |
|--------|---------|
| `parlay_nexus.py` | NEXUS v4 — 38-agent consensus builder (PRIMARY) |
| `parlay_engine.py` | Engine v1.2 — data-driven UNDER bias builder (BACKUP) |
| `parlay_optimizer.py` | Correlation-aware — selects uncorrelated legs |
| `ev_optimizer.py` | Expected value — optimizes for +EV not just accuracy |

### Enrichment & Analysis
| Module | Purpose |
|--------|---------|
| `matchup_scanner.py` | Defense-first scanner — finds top 3-5 matchup exploits |
| `correlations.py` | Teammate/opponent correlations, usage redistribution |
| `game_flow.py` | Game script modeling — blowout risk, minutes impact |
| `line_movement.py` | Multi-book line disagreement analysis |
| `ref_model.py` | Referee crew tendency features |
| `coach_model.py` | Coach rotation/pace profiling |
| `pregame_check.py` | Pre-game availability filter (OUT/postponed) |
| `self_heal.py` | Post-grading bias detection |
| `market_signal.py` | SGO fair odds + consensus enrichment |

### Grading & Tracking
| Module | Purpose |
|--------|---------|
| `grade_results.py` | Grade predictions vs actual box scores |
| `grade_primary_parlays.py` | Grade NEXUS primary + Engine backup parlays |
| `grade_shadow_parlays.py` | Grade 122 shadow strategies for leaderboard |
| `measure_features.py` | Feature importance measurement + pruning |

### Training Data
| Module | Purpose |
|--------|---------|
| `backfill_training_data.py` | Reconstructs ~164K props from cached game logs |
| `backfill_sgo_box_scores.py` | Reconstructs ~200K props from SGO box scores |
| `backfill_historical_csv.py` | Historical CSV data loader |


## Development

```bash
ruff check .
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

CI (`.github/workflows/ci.yml`) runs lint, the offline tests and the
evaluation report on Python 3.13 for every push to `main` and every pull
request. Tests never touch the network.

## Limitations

- Only one graded day ships with the repository. Walk-forward results
  across many days need the git-ignored cache and graded history.
- No real prices are stored, so expected value, ROI and Kelly sizing
  outputs rely on an assumed -110 price, not the market.
- Many scripts under `predictions/` are exploratory backtests. Their
  printed numbers are not validated by the evaluation above.
- The focused-lines model applies today's line to past games. The line
  itself reflects information from after those games.
- Data sources are unofficial or rate-limited and can change without notice.

## Responsible gambling

This is a personal statistics project, not a betting service. Sports
outcomes are uncertain, and a model that looks good on one day can lose
over time. Never bet more than you can afford to lose, and follow the law
where you live. If gambling stops being fun, help is available. In the
US, call or text 1-800-GAMBLER.

## License

MIT. See [LICENSE](LICENSE).
