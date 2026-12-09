"""Plain-text table helpers for the command-line reports."""

DISCLAIMER = (
    "Percentages are model estimates that a pick hits, not guarantees. "
    "Check the evaluation report (python -m predictions.evaluate) before relying on them."
)

LEG_HEADER = f"    {'Player':<22} {'Stat':<4} {'Pick':<5} {'Line':>5}  {'Gap':>5}  {'L10':>4}  {'L5':>4}  {'Model est.':>10}"


def pct(value, digits=1):
    """0.547 -> '54.7%'; None or non-numbers -> 'n/a'."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def hit_rate(value):
    """Hit rates are stored as 0-100 numbers; show them as whole percentages."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.0f}%"


def section(title, width=72):
    return f"\n{'=' * width}\n  {title}\n{'=' * width}"


def leg_prob(leg):
    for key in ("ensemble_prob", "xgb_prob_calibrated", "xgb_prob", "prob"):
        if isinstance(leg.get(key), (int, float)):
            return leg[key]
    return None


def leg_row(leg, extra=""):
    """One aligned row per prop: who, what, line, gap, recent hit rates, model estimate."""
    gap = leg.get("gap")
    gap_str = f"{gap:+5.1f}" if isinstance(gap, (int, float)) else "  n/a"
    line = leg.get("line")
    line_str = f"{line:5.1f}" if isinstance(line, (int, float)) else "  n/a"
    row = (
        f"    {str(leg.get('player', '?'))[:22]:<22} {str(leg.get('stat', '?')).upper():<4} "
        f"{str(leg.get('direction', '?')):<5} {line_str}  {gap_str}  "
        f"{hit_rate(leg.get('l10_hit_rate')):>4}  {hit_rate(leg.get('l5_hit_rate')):>4}  {pct(leg_prob(leg)):>10}"
    )
    return f"{row}  {extra}".rstrip()
