"""Chronological split helpers shared by model training and evaluation.

Every split here trains only on rows dated strictly before the day being
scored, so a model evaluated on date ``d`` never sees outcomes from ``d`` or
later. Early stopping uses the latest slice of the *training* window, never
the test day.
"""

import numpy as np

HISTORICAL_CUTOFF = "2026-"
BACKFILL_SOURCES = ("backfill", "sgo_backfill")


def walk_forward_splits(dates, sources=None, min_train=50, min_test=10):
    """Yield ``(test_date, train_mask, test_mask)`` for each graded test day.

    Test folds are graded rows on one date (>= ``HISTORICAL_CUTOFF``). The
    training mask holds historical rows (always pre-2026), backfill rows dated
    before the test day and graded rows from earlier graded days.
    """
    dates_arr = np.asarray(dates).astype(str)
    if sources is None:
        sources_arr = np.full(len(dates_arr), "graded")
    else:
        sources_arr = np.asarray(sources).astype(str)

    graded = sources_arr == "graded"
    historical = (sources_arr == "historical") & (dates_arr < HISTORICAL_CUTOFF)
    backfill = np.isin(sources_arr, BACKFILL_SOURCES)
    graded_dates = sorted(set(dates_arr[graded & (dates_arr >= HISTORICAL_CUTOFF)]))

    for test_date in graded_dates[1:]:
        before = dates_arr < test_date
        train_mask = historical | (backfill & before) | (graded & before)
        test_mask = graded & (dates_arr == test_date)
        if train_mask.sum() >= min_train and test_mask.sum() >= min_test:
            yield test_date, train_mask, test_mask


def inner_validation_split(train_mask, dates, frac=0.1):
    """Split a training mask into ``(fit_mask, val_mask)`` by time.

    The validation part is the latest training dates holding about ``frac`` of
    the training rows, for early stopping. Returns ``(train_mask, None)`` when
    the training window has fewer than two dates.
    """
    train_mask = np.asarray(train_mask, dtype=bool)
    dates_arr = np.asarray(dates).astype(str)
    train_dates = dates_arr[train_mask]
    unique = np.unique(train_dates)
    if len(unique) < 2:
        return train_mask, None

    target = max(1, int(round(frac * train_mask.sum())))
    counts = {d: int(c) for d, c in zip(*np.unique(train_dates, return_counts=True))}
    cutoff_idx = len(unique) - 1
    held = counts[unique[cutoff_idx]]
    while held < target and cutoff_idx > 1:
        cutoff_idx -= 1
        held += counts[unique[cutoff_idx]]
    cutoff = unique[cutoff_idx]

    val_mask = train_mask & (dates_arr >= cutoff)
    fit_mask = train_mask & (dates_arr < cutoff)
    return fit_mask, val_mask


def snapshot_is_as_of(game_date, snapshot_date):
    """True when a stats snapshot taken on ``snapshot_date`` may describe ``game_date``.

    A season-to-date snapshot includes every game up to the day it was taken,
    so it only reflects pre-game information for games played afterwards.
    """
    if not snapshot_date or not game_date:
        return False
    return str(game_date)[:10] > str(snapshot_date)[:10]
