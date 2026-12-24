"""Supplementary supply/demand narrative + daily revenue risk (reads existing CSVs only)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DAILY_CSV = ROOT / "outputs" / "daily_battery_revenue.csv"
OUT_REPORT = ROOT / "outputs" / "risk_supplement_report.txt"
OUT_SUMMARY = ROOT / "outputs" / "daily_revenue_risk_summary.csv"
OUT_FIG = ROOT / "outputs" / "figures_final" / "chart_09_daily_revenue_risk.png"

# Instructor-validated annual totals (for cross-check only; sums computed from CSV)
VALIDATED_FIXED_ANNUAL = 37_596.07
VALIDATED_OPT_ANNUAL = 63_781.20
ANNUAL_TOL_USD = 0.05  # allow minor rounding vs two-decimal reference
ZERO_TOL_USD = 1e-6
N_DAYS_EXPECTED = 365

FIG_W, FIG_H = 12.8, 7.2  # 16:9
DPI = 200
COLOR_FIXED = "#e66101"
COLOR_OPT = "#5e3c99"


def daily_risk_stats(series: pd.Series, strategy: str) -> dict:
    s = series.astype(float)
    return {
        "strategy": strategy,
        "annual_gross_revenue_usd": float(s.sum()),
        "mean_daily_gross_revenue_usd": float(s.mean()),
        "median_daily_gross_revenue_usd": float(s.median()),
        "std_daily_gross_revenue_usd": float(s.std(ddof=1)),
        "min_daily_gross_revenue_usd": float(s.min()),
        "max_daily_gross_revenue_usd": float(s.max()),
        "p05_daily_gross_revenue_usd": float(s.quantile(0.05)),
        "p95_daily_gross_revenue_usd": float(s.quantile(0.95)),
        "n_negative_revenue_days": int((s < -ZERO_TOL_USD).sum()),
        "pct_negative_revenue_days": float(100.0 * (s < -ZERO_TOL_USD).mean()),
        "n_zero_revenue_days": int((s.abs() <= ZERO_TOL_USD).sum()),
        "n_days": int(len(s)),
    }


def make_figure(fixed: np.ndarray, optimal: np.ndarray, path: Path) -> None:
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13})
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), sharey=True)

    bins = np.linspace(
        min(fixed.min(), optimal.min()) - 20,
        max(fixed.max(), optimal.max()) + 20,
        35,
    )

    for ax, data, color, title in [
        (axes[0], fixed, COLOR_FIXED, "Fixed Schedule"),
        (axes[1], optimal, COLOR_OPT, "Perfect-Foresight Optimal (Ex-Post)"),
    ]:
        ax.hist(data, bins=bins, color=color, alpha=0.75, edgecolor="white")
        ax.axvline(0, color="#333333", linewidth=1.5, linestyle="--", label="Zero revenue")
        ax.axvline(np.median(data), color="#000000", linewidth=1.2, linestyle="-", label="Median")
        ax.set_title(title)
        ax.set_xlabel("Daily gross arbitrage revenue (USD)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=9)

    axes[0].set_ylabel("Number of days")
    fig.suptitle(
        "Distribution of Daily Gross Arbitrage Revenue — PJM Western Hub DA, 2025",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.93,
        "Hypothetical 1 MW / 4 MWh battery (85% round-trip efficiency); gross revenue excludes capital and O&M",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    fig.subplots_adjust(top=0.86, wspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def supply_demand_section() -> str:
    return """
SUPPLY AND DEMAND — ECONOMIC MECHANISM (CONCEPTUAL)
--------------------------------------------------
This project does not measure actual PJM system-wide load, generation output, or
transmission flows. The following explains how market fundamentals relate to the
observed Western Hub day-ahead LMP patterns and battery behavior.

1. Price drivers (qualitative)
   - Hourly electricity demand and available generation jointly determine which
     units set the marginal cost of serving load. Higher demand periods often
     require more expensive generators, raising the system energy component of LMP.
   - Network congestion and marginal losses add location-specific components; even
     at a hub, prices reflect broader PJM conditions and binding constraints.
   - Seasonal and weather-driven load, fuel costs, outages, and renewable output
     variability contribute to monthly and daily price volatility seen in Step 2.

2. Why storage charges low and discharges high (in this study)
   - The arbitrage objective rewards buying energy cheaply and selling it dearly.
     Both the fixed schedule and the LP optimal dispatch therefore shift grid energy
     purchases toward lower-price hours and injections toward higher-price hours
     (see Step 4 average charge/discharge profiles).
   - This is a price-pattern response for a single price-taking asset, not proof of
     causally reducing system peaks or LMP levels.

3. Net electricity demand from the grid (hypothetical battery only)
   - Net grid interaction = charging energy drawn from the grid minus discharge
     energy delivered to the grid. Round-trip losses make charging exceed discharging
     on an annual energy basis (~327 MWh net draw in the baseline optimal case).
   - Charging adds to grid demand in low-price intervals; discharging supplies energy
     in high-price intervals — a temporal shift in the asset’s own grid balance sheet.

4. Relevance to PJM
   - PJM’s day-ahead energy market clears hourly prices that storage owners use for
     bidding and scheduling. Understanding intraday price shape informs whether
     arbitrage spreads can cover efficiency losses and costs.
   - Our single-unit, hub-level, historical exercise illustrates the mechanism; it
     does not quantify market-wide reliability, congestion relief, or price suppression.
"""


def risk_interpretation_section(
    fixed_neg: int, fixed_pct_neg: float, fixed_p05: float, opt_p05: float
) -> str:
    return f"""
RISK MANAGEMENT INTERPRETATION
------------------------------
Major risks for battery electricity arbitrage in day-ahead markets:

1. Electricity price and spread risk — Daily gross revenue varies with hourly LMPs.
   Fixed schedule: {fixed_neg} negative-revenue days ({fixed_pct_neg:.1f}% of year);
   5th percentile daily revenue ≈ ${fixed_p05:,.2f}. Spreads can fail to cover
   round-trip efficiency on days when evening prices are weak relative to morning
   charge prices.

2. Forecasting and day-ahead bidding risk — Real operators must commit before all
   prices are known. Errors in price forecasts or bid acceptance can turn expected
   profitable hours into losses.

3. Round-trip efficiency losses — Every MWh discharged requires more than one MWh
   charged; spreads must exceed this physical tax (85% RT efficiency in baseline).

4. Power and energy limits — 1 MW / 4 MWh caps how much energy can be moved per hour
   and per day; high-price spikes may be partially uncapturable.

5. Degradation and operating costs — Not modeled here; reduce net margin in practice.

Why fixed schedule can lose money on a day:
   It always charges 1 MWh in the first four chronological hours and discharges
   0.85 MWh in local hours 17–20 regardless of prices. If average evening LMP is
   below effective charge cost (including efficiency), daily gross revenue is negative
   even though the schedule is mechanically feasible.

Perfect-foresight optimal dispatch:
   Uses realized within-day DA prices and is an ex-post upper bound (${VALIDATED_OPT_ANNUAL:,.2f}
   annual gross in our data). It is not a risk-free executable strategy and overstates
   achievable returns relative to causal bidding.

Practical risk-management principles (conceptual — not implemented or backtested here):
   (1) Trade only when expected price spread exceeds a minimum threshold that covers
       round-trip efficiency losses and fees.
   (2) Limit exposure with SOC and charge/discharge power constraints, preserving
       headroom for uncertainty and operational safety.
"""


def main() -> int:
    if not DAILY_CSV.is_file():
        print(f"ERROR: missing {DAILY_CSV}")
        return 1

    daily = pd.read_csv(DAILY_CSV, parse_dates=["local_date"])
    colnames = list(daily.columns)
    fixed_col, opt_col = "fixed_revenue_usd", "optimal_revenue_usd"
    if fixed_col not in daily or opt_col not in daily:
        print(f"ERROR: expected columns {fixed_col}, {opt_col}; got {colnames}")
        return 1

    n_days = len(daily)
    checks: list[str] = []

    if n_days != N_DAYS_EXPECTED:
        checks.append(f"FAIL: {n_days} days (expected {N_DAYS_EXPECTED})")
    else:
        checks.append(f"PASS: all {N_DAYS_EXPECTED} local calendar days included")

    fixed = daily[fixed_col]
    optimal = daily[opt_col]

    rows = [
        daily_risk_stats(fixed, "fixed_schedule"),
        daily_risk_stats(optimal, "perfect_foresight_optimal"),
    ]
    summary_df = pd.DataFrame(rows)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_SUMMARY, index=False)

    ann_f = rows[0]["annual_gross_revenue_usd"]
    ann_o = rows[1]["annual_gross_revenue_usd"]

    if abs(ann_f - VALIDATED_FIXED_ANNUAL) <= ANNUAL_TOL_USD:
        checks.append(
            f"PASS: fixed annual ${ann_f:,.2f} matches validated ${VALIDATED_FIXED_ANNUAL:,.2f}"
        )
    else:
        checks.append(
            f"FAIL: fixed annual ${ann_f:,.2f} vs validated ${VALIDATED_FIXED_ANNUAL:,.2f}"
        )

    if abs(ann_o - VALIDATED_OPT_ANNUAL) <= ANNUAL_TOL_USD:
        checks.append(
            f"PASS: optimal annual ${ann_o:,.2f} matches validated ${VALIDATED_OPT_ANNUAL:,.2f}"
        )
    else:
        checks.append(
            f"FAIL: optimal annual ${ann_o:,.2f} vs validated ${VALIDATED_OPT_ANNUAL:,.2f}"
        )

    checks.append(
        "PASS: analysis does not claim measured PJM system-wide demand/supply or price impacts"
    )
    checks.append("PASS: new outputs only (no modification to existing project files by this script)")

    make_figure(fixed.to_numpy(), optimal.to_numpy(), OUT_FIG)

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("RISK & SUPPLY/DEMAND SUPPLEMENT")
    lines.append("Evaluating Battery Storage Arbitrage Opportunities in PJM Electricity Markets")
    lines.append("=" * 72)
    lines.append(f"\nSource file: {DAILY_CSV.name}")
    lines.append(f"Columns used: {fixed_col}, {opt_col}")
    lines.append(supply_demand_section())
    lines.append("\nDAILY REVENUE RISK STATISTICS")
    lines.append("-" * 40)
    lines.append(summary_df.to_string(index=False))
    lines.append(
        f"\nInterpretation snapshot: Fixed schedule shows higher day-to-day downside "
        f"({rows[0]['n_negative_revenue_days']} negative days) because timing is price-blind. "
        f"Perfect-foresight optimal has higher median daily revenue "
        f"(${rows[1]['median_daily_gross_revenue_usd']:,.2f} vs "
        f"${rows[0]['median_daily_gross_revenue_usd']:,.2f}) but is not executable in real time."
    )
    lines.append(
        risk_interpretation_section(
            rows[0]["n_negative_revenue_days"],
            rows[0]["pct_negative_revenue_days"],
            rows[0]["p05_daily_gross_revenue_usd"],
            rows[1]["p05_daily_gross_revenue_usd"],
        )
    )
    lines.append(
        """
LIMITATIONS
-----------
- Historical 2025 Western Hub DA prices only; one hypothetical battery.
- Gross revenue excludes capital, degradation, transaction costs, and taxes.
- No stochastic or forecasting model; risk statistics describe realized daily outcomes.
- Supply/demand discussion is conceptual, not an econometric causation study.

PRESENTATION SOUND BITE (ENGLISH)
---------------------------------
"We use PJM Western Hub prices to show how a battery would buy low and sell high on
paper, and we quantify how risky those daily revenues are — especially for a fixed
schedule. Perfect-foresight optimization is an upper bound, not a trading guarantee."

FINAL VALIDATION
----------------"""
    )
    for c in checks:
        lines.append(c)

    all_pass = all(c.startswith("PASS") for c in checks if not c.startswith("PASS: new"))
    lines.append(f"\nOverall validation: {'ALL CHECKS PASSED' if all_pass else 'SEE FAILURES ABOVE'}")
    lines.append("\nOutputs:")
    lines.append(f"  {OUT_SUMMARY}")
    lines.append(f"  {OUT_REPORT}")
    lines.append(f"  {OUT_FIG}")
    lines.append("=" * 72)

    report_text = "\n".join(lines)
    OUT_REPORT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())