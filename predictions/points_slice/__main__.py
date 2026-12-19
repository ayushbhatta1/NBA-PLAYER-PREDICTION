"""CLI: python -m predictions.points_slice build|freeze|settle|evaluate|explain

Offline only. No order endpoints, no trading credentials, no network calls.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from predictions.points_slice import dataset, evaluate, explain, forecast_log
from predictions.points_slice.contract import snapshot_from_dict

ROOT = dataset.ROOT
OUT = ROOT / "experiments" / "points-slice-2026-12-19"
BOXES = ROOT / "experiments" / "march-2026" / "final-boxes.json"


def _write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def _load_snaps(path):
    return [snapshot_from_dict(s) for s in json.loads(Path(path).read_text())["snapshots"]]


def cmd_build(a):
    boxes = json.loads(Path(a.boxes).read_text())
    snaps, days = [], {}
    for d in a.dates or sorted(boxes):
        day, meta = dataset.build_day(d, Path(a.pred_dir) / d / f"{d}_full_board.json", boxes[d])
        snaps += day
        days[d] = meta
    kalshi = dataset.kalshi_coverage(ROOT / "predictions" / "cache" / "kalshi" / "kalshi_props_2026-03-31.json")
    _write(a.out, {"family": "nba_player_points_over_under", "days": days, "kalshi_points_quotes": kalshi,
                   "snapshots": [s.to_dict() for s in snaps]})
    print(json.dumps({d: {"available_at": m["available_at"], "earliest_tip_utc": m["earliest_tip_utc"],
                          "availability_verified": m["availability_verified"], **m["counts"]}
                      for d, m in days.items()}, indent=1))


def cmd_freeze(a):
    written, refused = 0, []
    for snap in _load_snaps(a.dataset):
        p = snap.feature("archived_p_over")
        try:
            if p is None:
                raise ValueError(f"{snap.market_id}: no archived_p_over")
            forecast_log.freeze(a.log, snap, p, a.model_version)
            written += 1
        except ValueError as err:
            refused.append(str(err))
    print(json.dumps({"written": written, "refused": len(refused), "first_refusals": refused[:3]}, indent=1))


def cmd_settle(a):
    if a.log:
        forecast_log.check_for_settlement(forecast_log.read(a.log))
    data = json.loads(Path(a.dataset).read_text())
    boxes = json.loads(Path(a.boxes).read_text())
    settled = [replace(s, outcome=dataset.settle_snapshot(s, boxes.get(s.date, []))) for s in _load_snaps(a.dataset)]
    data["snapshots"] = [s.to_dict() for s in settled]
    _write(a.out, data)
    counts = {}
    for s in settled:
        key = f"{s.date} {s.outcome.result}" + ("" if s.outcome.reason == "final" else f" ({s.outcome.reason})")
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps(dict(sorted(counts.items())), indent=1))


def cmd_evaluate(a):
    protocol = json.loads(Path(a.protocol).read_text())
    log = forecast_log.read(a.log) if a.log else None
    report = evaluate.run(_load_snaps(a.settled), protocol, log)
    report["build_accounting"] = {d: m["counts"] for d, m in json.loads(Path(a.settled).read_text())["days"].items()}
    report["protocol_file"] = str(Path(a.protocol).resolve().relative_to(ROOT))
    report["protocol_sha256"] = forecast_log.hashlib.sha256(Path(a.protocol).read_bytes()).hexdigest()
    _write(a.out, report)
    print(json.dumps({"label": report["label"], "comparisons": report["pooled_comparisons_vs_base_rate"],
                      "paper_pnl": report["paper_pnl"] if isinstance(report["paper_pnl"], str) else "see file"},
                     indent=1))


def cmd_explain(a):
    print(json.dumps(explain.explain(forecast_log.read(a.log), a.market), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m predictions.points_slice", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--pred-dir", default=ROOT / "predictions")
    b.add_argument("--boxes", default=BOXES)
    b.add_argument("--dates", nargs="*")
    b.add_argument("--out", default=OUT / "dataset.json")
    f = sub.add_parser("freeze")
    f.add_argument("--dataset", required=True)
    f.add_argument("--log", required=True)
    f.add_argument("--model-version", default="archived_ensemble_p_over/v14")
    s = sub.add_parser("settle")
    s.add_argument("--dataset", default=OUT / "dataset.json")
    s.add_argument("--boxes", default=BOXES)
    s.add_argument("--log")
    s.add_argument("--out", default=OUT / "settled.json")
    e = sub.add_parser("evaluate")
    e.add_argument("--settled", default=OUT / "settled.json")
    e.add_argument("--protocol", default=OUT / "protocol.json")
    e.add_argument("--log")
    e.add_argument("--out", default=OUT / "evaluation.json")
    x = sub.add_parser("explain")
    x.add_argument("--log", required=True)
    x.add_argument("--market", required=True)
    a = p.parse_args(argv)
    try:
        {"build": cmd_build, "freeze": cmd_freeze, "settle": cmd_settle, "evaluate": cmd_evaluate,
         "explain": cmd_explain}[a.cmd](a)
    except ValueError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
