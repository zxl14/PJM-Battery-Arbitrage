"""Regenerate presentation-ready figures (styling only; same underlying numbers)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "figures_final"
MONTHLY_CSV = ROOT / "outputs" / "avg_price_by_month.csv"
HOURLY_CSV = ROOT / "outputs" / "hourly_battery_dispatch.csv"
SENS_CSV = ROOT / "outputs" / "sensitivity_results.csv"
MKT_HOUR_CSV = ROOT / "outputs" / "market_impact_by_hour.csv"
EXAMPLE_DATE = "2025-02-21"

# Presentation defaults (consistent across refined figures)
DPI = 200
FIG_W, FIG_H = 11.0, 5.75
FIG_W_WIDE = 12.0


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": DPI,
        }
    )


def save_fig(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_03_monthly_prices_final(path: Path) -> None:
    monthly = pd.read_csv(MONTHLY_CSV)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    x = np.arange(1, 13)
    means = monthly.set_index("month").reindex(x)["mean_usd_per_mwh"].to_numpy()
    stds = monthly.set_index("month").reindex(x)["std_usd_per_mwh"].to_numpy()

    fig, ax1 = plt.subplots(figsize=(FIG_W, FIG_H))
    bar_x = x - 0.2
    ax1.bar(bar_x, means, width=0.4, label="Monthly mean LMP", color="#1b7837", alpha=0.85, zorder=2)
    ax1.errorbar(
        bar_x,
        means,
        yerr=stds,
        fmt="none",
        ecolor="#333333",
        capsize=4,
        zorder=3,
        label="±1 std. dev. (hourly, within month)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(month_labels)
    ax1.set_xlabel("Month (2025)")
    ax1.set_ylabel("Mean price (USD/MWh)")
    ax1.grid(axis="y", alpha=0.25, zorder=0)

    ax2 = ax1.twinx()
    ax2.plot(x, stds, color="#7570b3", marker="o", linewidth=2.2, markersize=6,
             label="Monthly std. dev.", zorder=4)
    ax2.set_ylabel("Std. dev. (USD/MWh)")

    fig.suptitle(
        "Monthly Day-Ahead LMP at PJM Western Hub",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.96,
        "Mean hourly prices and within-month volatility — 2025 calendar year",
        ha="center",
        fontsize=10,
        color="#444444",
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(right=0.78, top=0.86)
    save_fig(fig, path)


def chart_05_dispatch_example_final(path: Path) -> None:
    hourly = pd.read_csv(HOURLY_CSV)
    hourly["local_date"] = pd.to_datetime(hourly["local_date"]).dt.date.astype(str)
    day = hourly[hourly["local_date"] == EXAMPLE_DATE].copy().reset_index(drop=True)
    if day.empty:
        raise RuntimeError(f"No hourly rows for example date {EXAMPLE_DATE}")

    prices = day["price_usd_per_mwh"].to_numpy(dtype=float)
    charge = day["optimal_charge_mwh"].to_numpy(dtype=float)
    discharge = day["optimal_discharge_mwh"].to_numpy(dtype=float)
    soc_end = day["optimal_soc_end_mwh"].to_numpy(dtype=float)
    soc_start = np.zeros(len(day))
    soc_start[1:] = soc_end[:-1]

    hours = day["local_hour"].to_numpy(dtype=int)
    t = np.arange(len(hours))

    fig, ax1 = plt.subplots(figsize=(FIG_W, FIG_H))
    ax1.bar(t - 0.2, prices, width=0.45, color="#4393c3", alpha=0.75, label="Day-ahead LMP", zorder=1)
    ax1.set_ylabel("Price (USD/MWh)")
    ax1.set_xlabel("Chronological hour within local day (labels = local hour, ET)")
    ax1.set_xticks(t)
    ax1.set_xticklabels([str(h) for h in hours], rotation=45, ha="right")
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    w = 0.32
    ax2.bar(
        t - w / 2,
        charge,
        width=w,
        color="#d73027",
        alpha=0.9,
        label="Charge from grid (+MWh)",
        zorder=2,
    )
    ax2.bar(
        t + w / 2,
        -discharge,
        width=w,
        color="#1a9850",
        alpha=0.9,
        label="Discharge to grid (−MWh)",
        zorder=2,
    )
    ax2.plot(
        t,
        soc_start,
        color="#542788",
        marker="o",
        markersize=6,
        linewidth=2.5,
        label="SOC at hour start (MWh)",
        zorder=5,
    )
    ax2.axhline(0, color="#333333", linewidth=0.6, zorder=0)
    ax2.set_ylabel("Energy (MWh)")

    fig.suptitle(
        f"Illustrative Battery Dispatch Example — {EXAMPLE_DATE}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.96,
        "Perfect-foresight benchmark using PJM Western Hub day-ahead prices (not a real-time strategy)",
        ha="center",
        fontsize=10,
        color="#444444",
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
    )
    fig.subplots_adjust(right=0.72, top=0.86, bottom=0.18)
    save_fig(fig, path)


def _format_usd_k(value: float) -> str:
    if value >= 1000:
        return f"${value / 1000:.1f}k"
    return f"${value:.0f}"


def chart_07_sensitivity_final(path: Path) -> None:
    sens = pd.read_csv(SENS_CSV)

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W_WIDE, FIG_H))

    eff = sens[sens["scenario_group"].isin(["baseline", "efficiency_sensitivity"])].copy()
    eff = eff.sort_values("round_trip_efficiency")
    labels_eff = [f"{int(round(e * 100))}%" for e in eff["round_trip_efficiency"]]
    vals_eff = eff["annual_gross_revenue_usd"].to_numpy()
    colors_eff = [
        "#6e6e6e" if s == "step3_daily_battery_revenue_csv" else "#d95f02"
        for s in eff["source"]
    ]
    bars0 = axes[0].bar(labels_eff, vals_eff, color=colors_eff, edgecolor="white", linewidth=0.8)
    axes[0].set_title("Round-trip efficiency\n(4 MWh capacity, 1 MW power)")
    axes[0].set_xlabel("Round-trip efficiency")
    axes[0].set_ylabel("Annual gross revenue (USD)")
    axes[0].grid(axis="y", alpha=0.3)
    ymax0 = max(vals_eff) * 1.12
    axes[0].set_ylim(0, ymax0)
    for bar, val in zip(bars0, vals_eff):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax0 * 0.02,
            _format_usd_k(val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    cap = sens[sens["scenario_group"].isin(["baseline", "capacity_sensitivity"])].copy()
    cap = cap.sort_values("energy_capacity_mwh")
    labels_cap = [f"{int(c)}" for c in cap["energy_capacity_mwh"]]
    vals_cap = cap["annual_gross_revenue_usd"].to_numpy()
    colors_cap = [
        "#6e6e6e" if s == "step3_daily_battery_revenue_csv" else "#1b7837"
        for s in cap["source"]
    ]
    bars1 = axes[1].bar(labels_cap, vals_cap, color=colors_cap, edgecolor="white", linewidth=0.8)
    axes[1].set_title("Energy capacity\n(85% efficiency, 1 MW power)")
    axes[1].set_xlabel("Energy capacity (MWh)")
    axes[1].set_ylabel("Annual gross revenue (USD)")
    axes[1].grid(axis="y", alpha=0.3)
    ymax1 = max(vals_cap) * 1.12
    axes[1].set_ylim(0, ymax1)
    for bar, val in zip(bars1, vals_cap):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax1 * 0.02,
            _format_usd_k(val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "Sensitivity of Optimal Gross Arbitrage Revenue",
        fontsize=14,
        fontweight="bold",
        y=1.04,
    )
    fig.text(
        0.5,
        0.98,
        "Perfect-foresight LP upper bound — PJM Western Hub DA prices, 2025  |  "
        "Gray bars = baseline (85%, 4 MWh)",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )
    fig.subplots_adjust(top=0.82, wspace=0.28)
    save_fig(fig, path)


def chart_08_net_demand_final(path: Path) -> None:
    by_hour = pd.read_csv(MKT_HOUR_CSV)
    h = by_hour["local_hour_ny"].astype(int)
    avg_ch = by_hour["avg_charge_mwh"].to_numpy()
    avg_dis = by_hour["avg_discharge_mwh"].to_numpy()
    avg_net = by_hour["avg_net_grid_demand_mwh"].to_numpy()

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    width = 0.28
    ax.bar(h - width, avg_ch, width=width, color="#d73027", label="Avg charge (grid draw, +)", zorder=2)
    ax.bar(
        h,
        -avg_dis,
        width=width,
        color="#1a9850",
        label="Avg discharge (grid supply, −)",
        zorder=2,
    )
    ax.plot(
        h,
        avg_net,
        marker="o",
        markersize=6,
        color="#542788",
        linewidth=2.5,
        label="Avg net grid demand (charge − discharge)",
        zorder=4,
    )
    ax.axhline(0, color="#333333", linewidth=0.7, zorder=1)
    ax.set_xticks(range(24))
    ax.set_xlabel("Local hour of day (America/New_York)")
    ax.set_ylabel("Average energy per hour (MWh)")
    ax.grid(axis="y", alpha=0.25, zorder=0)

    fig.suptitle(
        "Average Hourly Net Grid Interaction of a Hypothetical Battery",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.96,
        "1 MW / 4 MWh battery, 85% efficiency, PJM Western Hub day-ahead prices, 2025",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    fig.text(
        0.5,
        0.02,
        "Sign convention: positive = net withdrawal from grid (charge); "
        "negative = net injection (discharge).",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.subplots_adjust(right=0.70, top=0.86, bottom=0.14)
    save_fig(fig, path)


def write_notes(path: Path) -> None:
    text = """Figure refinement notes (presentation layer only)
============================================

Sources: underlying values are read from existing Step 2–4 CSV outputs.
No optimization re-runs, no changes to source PJM CSVs, and no edits to
stored numerical results in outputs/*.csv.

chart_03_monthly_prices_final.png
  From: outputs/figures/chart_03_monthly_prices.png (data: avg_price_by_month.csv)
  Changes: clearer main title and subtitle; concise axis labels; dual-axis legend
  moved outside the plot area to the right; consistent fonts/DPI.

chart_05_battery_dispatch_example_final.png
  From: outputs/figures/chart_05_battery_dispatch_example.png
  Data: outputs/hourly_battery_dispatch.csv for local date 2025-02-21 (unchanged)
  Changes: illustrative dispatch title/subtitle per PPT guidance; legend outside plot;
  clearer charge (+) / discharge (−) labels; stronger SOC line visibility.

chart_07_sensitivity_analysis_final.png
  From: outputs/figures/chart_07_sensitivity_analysis.png
  Data: outputs/sensitivity_results.csv (unchanged bar heights)
  Changes: shortened suptitle; concise subplot titles; annual revenue labels on bars
  (e.g. $63.8k); baseline bars remain gray; layout tuned for slides.

chart_08_battery_net_demand_by_hour_final.png
  From: outputs/figures/chart_08_battery_net_demand_by_hour.png
  Data: outputs/market_impact_by_hour.csv (unchanged)
  Changes: precise title/subtitle for market relevance; sign convention footnote;
  legend outside plot; improved spacing for PPT.

Reproducibility: run refine_figures.py from the project root.
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    paths = {
        "chart_03_monthly_prices_final.png": OUT_DIR / "chart_03_monthly_prices_final.png",
        "chart_05_battery_dispatch_example_final.png": OUT_DIR
        / "chart_05_battery_dispatch_example_final.png",
        "chart_07_sensitivity_analysis_final.png": OUT_DIR
        / "chart_07_sensitivity_analysis_final.png",
        "chart_08_battery_net_demand_by_hour_final.png": OUT_DIR
        / "chart_08_battery_net_demand_by_hour_final.png",
    }

    for req in (MONTHLY_CSV, HOURLY_CSV, SENS_CSV, MKT_HOUR_CSV):
        if not req.is_file():
            print(f"ERROR: missing {req}")
            return 1

    chart_03_monthly_prices_final(paths["chart_03_monthly_prices_final.png"])
    chart_05_dispatch_example_final(paths["chart_05_battery_dispatch_example_final.png"])
    chart_07_sensitivity_final(paths["chart_07_sensitivity_analysis_final.png"])
    chart_08_net_demand_final(paths["chart_08_battery_net_demand_by_hour_final.png"])

    notes_path = OUT_DIR / "figure_refinement_notes.txt"
    write_notes(notes_path)

    print("Refined figures created:")
    for name, p in paths.items():
        print(f"  {name}\n    {p}")
    print(f"\nNotes:\n    {notes_path}")
    print("\nSummary of changes:")
    print("  - Titles/subtitles, legends, and labels improved for English PPT use")
    print("  - Legends placed outside plot areas where needed (charts 03, 05, 08)")
    print("  - Chart 07: bar value labels; baseline bars stay gray")
    print("  - Chart 08: explicit sign convention footnote")
    print("  - All series values taken from existing CSV outputs (no numerical changes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())