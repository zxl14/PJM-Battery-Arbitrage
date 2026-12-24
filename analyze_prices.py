"""Step 2: Historical DA LMP price analysis — PJM Western Hub 2025."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV_PATH = Path(__file__).resolve().parent / "PJM_Western_Hub_2025.csv"
FIG_DIR = Path(__file__).resolve().parent / "outputs" / "figures"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

PRICE_COL = "total_lmp_da"
UTC_COL = "datetime_beginning_utc"
EPT_COL = "datetime_beginning_ept"
TZ_NY = "America/New_York"


def load_and_prepare(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Sort by UTC; add America/New_York fields; cross-check EPT. Returns df, warnings."""
    warns: list[str] = []
    df = df_raw.copy()
    df[UTC_COL] = pd.to_datetime(df[UTC_COL])
    df[EPT_COL] = pd.to_datetime(df[EPT_COL])
    df = df.sort_values(UTC_COL, kind="mergesort").reset_index(drop=True)

    if df[UTC_COL].duplicated().any():
        warns.append("Duplicate UTC timestamps found after load.")

    utc_aware = df[UTC_COL].dt.tz_localize("UTC", ambiguous="raise", nonexistent="raise")
    ts_ny = utc_aware.dt.tz_convert(TZ_NY)
    df["timestamp_ny"] = ts_ny
    df["local_hour"] = ts_ny.dt.hour
    df["local_date"] = ts_ny.dt.date
    df["local_month"] = ts_ny.dt.month

    # Cross-check: EPT export is naive Eastern; should match NY wall-clock to the minute.
    ept_naive = df[EPT_COL]
    ny_naive = ts_ny.dt.tz_localize(None)
    mismatch = ept_naive != ny_naive
    n_mismatch = int(mismatch.sum())
    if n_mismatch > 0:
        warns.append(
            f"EPT vs UTC→{TZ_NY} mismatch on {n_mismatch} row(s); "
            f"using UTC-derived local fields for analysis."
        )
        sample_idx = df.index[mismatch][:3].tolist()
        for i in sample_idx:
            warns.append(
                f"  row {i}: ept={ept_naive.iloc[i]!s}, ny_from_utc={ny_naive.iloc[i]!s}"
            )
    else:
        warns.append(f"PASS: {EPT_COL} matches UTC converted to {TZ_NY} on all rows.")

    hours_per_day = df.groupby("local_date", observed=True).size()
    short_days = hours_per_day[hours_per_day == 23]
    long_days = hours_per_day[hours_per_day == 25]
    if len(short_days) == 1 and len(long_days) == 1:
        warns.append(
            f"DST: 23-hour local day {short_days.index[0]}; "
            f"25-hour local day {long_days.index[0]} (no rows dropped)."
        )
    elif len(short_days) != 1 or len(long_days) != 1:
        warns.append(
            f"Note: {len(short_days)} local day(s) with 23 hours; "
            f"{len(long_days)} with 25 hours."
        )

    return df, warns


def annual_stats(prices: pd.Series) -> dict[str, float]:
    return {
        "mean_usd_per_mwh": prices.mean(),
        "median_usd_per_mwh": prices.median(),
        "min_usd_per_mwh": prices.min(),
        "max_usd_per_mwh": prices.max(),
        "std_usd_per_mwh": prices.std(ddof=1),
        "n_hours": len(prices),
    }


def plot_price_distribution(prices: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(prices, bins=50, color="#2c6e9a", edgecolor="white", alpha=0.9)
    ax.set_title("Distribution of Hourly Day-Ahead LMP — PJM Western Hub, 2025")
    ax.set_xlabel("Electricity Price (USD/MWh)")
    ax.set_ylabel("Number of Hours")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_avg_by_hour(hourly_avg: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    hours = hourly_avg.index.astype(int)
    ax.bar(hours, hourly_avg.values, color="#d95f02", edgecolor="white")
    ax.set_xticks(range(24))
    ax.set_title("Average Hourly Day-Ahead LMP by Local Hour — America/New_York, 2025")
    ax.set_xlabel("Local Hour of Day (0–23)")
    ax.set_ylabel("Average Price (USD/MWh)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_monthly_stats(monthly: pd.DataFrame, path: Path) -> None:
    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    fig, ax1 = plt.subplots(figsize=(11, 5))
    x = np.arange(1, 13)
    means = [monthly.loc[m, "mean_usd_per_mwh"] if m in monthly.index else np.nan for m in x]
    stds = [monthly.loc[m, "std_usd_per_mwh"] if m in monthly.index else np.nan for m in x]

    bars = ax1.bar(x - 0.2, means, width=0.4, label="Monthly Mean", color="#1b7837", alpha=0.85)
    ax1.errorbar(
        x - 0.2,
        means,
        yerr=stds,
        fmt="none",
        ecolor="#333333",
        capsize=4,
        label="±1 Std. Dev. (within month)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(month_labels)
    ax1.set_ylabel("Price (USD/MWh)")
    ax1.set_xlabel("Month")
    ax1.set_title("Monthly Average and Variability of Day-Ahead LMP — 2025")

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        stds,
        color="#7570b3",
        marker="o",
        linewidth=2,
        label="Monthly Std. Dev.",
    )
    ax2.set_ylabel("Standard Deviation (USD/MWh)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_daily_spread_distribution(daily_spread: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(daily_spread, bins=40, color="#e7298a", edgecolor="white", alpha=0.9)
    ax.set_title(
        "Daily Peak-to-Off-Peak Price Spread (Max − Min Hourly LMP)\n"
        "Indicator of intraday price separation — NOT battery arbitrage revenue"
    )
    ax.set_xlabel("Daily Price Spread (USD/MWh)")
    ax.set_ylabel("Number of Local Calendar Days")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def battery_relevance_section() -> str:
    return """
## Relevance for battery storage operators (conceptual)

Hourly and intraday price patterns shape *where* arbitrage might exist, but they do
not equal achievable battery revenue. A storage operator typically cares about:

- **Intraday spreads** (e.g., low midday vs high evening prices): wider spreads can
  support more discharge energy priced above charge energy, but realized margin depends
  on round-trip efficiency, duration limits, power rating, and simultaneous charge/discharge rules.
- **Hour-of-day averages**: help target operating windows (when to charge vs discharge)
  in a rule-based or optimization strategy; Western Hub averages alone do not reflect
  nodal congestion at a specific interconnect.
- **Monthly volatility (standard deviation)**: higher variability can raise opportunity
  but also forecasting and commitment risk in day-ahead markets.
- **Tail events (very high hourly prices)**: may dominate revenue in energy-only arbitrage
  but may be uncapturable if the battery cannot discharge at full power for those hours.
- **Negative or near-zero prices**: can favor charging but may coincide with export limits,
  outages, or minimum SOC requirements.

**Price spread vs arbitrage revenue:** The daily max−min spread uses the cheapest and
most expensive hour each day regardless of whether one hour can follow the other in a
feasible charge-discharge cycle, ignores losses, and does not subtract charging cost
from discharge revenue. Treat spreads as a *screening indicator* for arbitrage potential,
not expected profit.
"""


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.is_file():
        print(f"ERROR: missing {CSV_PATH}")
        return 1

    df_raw = pd.read_csv(CSV_PATH)
    df, load_warns = load_and_prepare(df_raw)
    prices = df[PRICE_COL].astype(float)

    ann = annual_stats(prices)
    hourly_avg = df.groupby("local_hour", observed=True)[PRICE_COL].mean().sort_index()
    monthly = df.groupby("local_month", observed=True)[PRICE_COL].agg(
        mean_usd_per_mwh="mean",
        std_usd_per_mwh=lambda s: s.std(ddof=1),
        median_usd_per_mwh="median",
        n_hours="count",
    )

    daily = df.groupby("local_date", observed=True)[PRICE_COL].agg(["min", "max", "count"])
    daily["spread_usd_per_mwh"] = daily["max"] - daily["min"]
    spread = daily["spread_usd_per_mwh"]
    spread_stats = {
        "mean_usd_per_mwh": spread.mean(),
        "median_usd_per_mwh": spread.median(),
        "p90_usd_per_mwh": spread.quantile(0.9),
        "min_usd_per_mwh": spread.min(),
        "max_usd_per_mwh": spread.max(),
        "n_days": len(spread),
    }
    top5 = daily.nlargest(5, "spread_usd_per_mwh")[
        ["min", "max", "spread_usd_per_mwh", "count"]
    ]

    # Charts
    chart_paths = {
        "chart_01_price_distribution.png": FIG_DIR / "chart_01_price_distribution.png",
        "chart_02_average_price_by_hour.png": FIG_DIR / "chart_02_average_price_by_hour.png",
        "chart_03_monthly_prices.png": FIG_DIR / "chart_03_monthly_prices.png",
        "chart_04_daily_peak_offpeak_spread.png": FIG_DIR
        / "chart_04_daily_peak_offpeak_spread.png",
    }
    plot_price_distribution(prices, chart_paths["chart_01_price_distribution.png"])
    plot_avg_by_hour(hourly_avg, chart_paths["chart_02_average_price_by_hour.png"])
    plot_monthly_stats(monthly, chart_paths["chart_03_monthly_prices.png"])
    plot_daily_spread_distribution(spread, chart_paths["chart_04_daily_peak_offpeak_spread.png"])

    # CSV exports
    summary_rows = []
    for k, v in ann.items():
        summary_rows.append({"metric": k, "value": v})
    summary_rows.append({"metric": "daily_spread_mean", "value": spread_stats["mean_usd_per_mwh"]})
    summary_rows.append({"metric": "daily_spread_median", "value": spread_stats["median_usd_per_mwh"]})
    summary_rows.append({"metric": "daily_spread_p90", "value": spread_stats["p90_usd_per_mwh"]})
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "price_analysis_summary.csv", index=False)

    hourly_avg.reset_index().rename(
        columns={"local_hour": "local_hour_ny", PRICE_COL: "avg_price_usd_per_mwh"}
    ).to_csv(OUT_DIR / "avg_price_by_local_hour.csv", index=False)

    monthly.reset_index().rename(columns={"local_month": "month"}).to_csv(
        OUT_DIR / "avg_price_by_month.csv", index=False
    )

    daily_out = daily.reset_index()
    daily_out.columns = [
        "local_date_ny",
        "min_price_usd_per_mwh",
        "max_price_usd_per_mwh",
        "n_hours_in_day",
        "daily_spread_usd_per_mwh",
    ]
    daily_out.to_csv(OUT_DIR / "daily_price_spreads.csv", index=False)

    # Text report
    lines: list[str] = []
    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out("=" * 72)
    out("PJM Western Hub 2025 — Historical Price Analysis (Step 2)")
    out(f"Source: {CSV_PATH.name}  |  Price: {PRICE_COL}  |  Timezone: {TZ_NY}")
    out("=" * 72)

    out("\n## Warnings / checks")
    for w in load_warns:
        out(f"- {w}")

    out("\n## Annual hourly price statistics (USD/MWh)")
    out(f"  Mean:   {ann['mean_usd_per_mwh']:.4f}")
    out(f"  Median: {ann['median_usd_per_mwh']:.4f}")
    out(f"  Min:    {ann['min_usd_per_mwh']:.4f}")
    out(f"  Max:    {ann['max_usd_per_mwh']:.4f}")
    out(f"  Std:    {ann['std_usd_per_mwh']:.4f}")
    out(f"  Hours:  {ann['n_hours']:,}")

    out("\n## Average price by local hour (America/New_York)")
    for h in range(24):
        if h in hourly_avg.index:
            out(f"  Hour {h:2d}: {hourly_avg[h]:.4f}")

    out("\n## Average price by month")
    for m in range(1, 13):
        if m in monthly.index:
            out(
                f"  Month {m:2d}: mean={monthly.loc[m, 'mean_usd_per_mwh']:.4f}, "
                f"std={monthly.loc[m, 'std_usd_per_mwh']:.4f}, "
                f"n={int(monthly.loc[m, 'n_hours'])}"
            )

    out("\n## Daily max − min spread (local calendar date; USD/MWh)")
    out(f"  Mean:   {spread_stats['mean_usd_per_mwh']:.4f}")
    out(f"  Median: {spread_stats['median_usd_per_mwh']:.4f}")
    out(f"  90th %: {spread_stats['p90_usd_per_mwh']:.4f}")
    out(f"  Days:   {spread_stats['n_days']}")

    out("\n## Five dates with largest daily spreads")
    for d, row in top5.iterrows():
        out(
            f"  {d}: spread={row['spread_usd_per_mwh']:.4f} "
            f"(min={row['min']:.4f}, max={row['max']:.4f}, hours={int(row['count'])})"
        )

    out("\n## Output files")
    for name, p in chart_paths.items():
        out(f"  {p}")
    out(f"  {OUT_DIR / 'price_analysis_summary.csv'}")
    out(f"  {OUT_DIR / 'avg_price_by_local_hour.csv'}")
    out(f"  {OUT_DIR / 'avg_price_by_month.csv'}")
    out(f"  {OUT_DIR / 'daily_price_spreads.csv'}")

    out(battery_relevance_section())
    out("=" * 72)

    report_path = OUT_DIR / "price_analysis_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out(f"\nReport saved: {report_path}")
    return 0


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        sys.exit(main())