"""Step 4: Sensitivity analysis and electricity market implications."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from battery_dispatch import (
    E_CAP,
    ETA_RT,
    P_MAX,
    SIMUL_EPS,
    load_hourly_data,
    optimal_dispatch_day_params,
    validate_optimal_day,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
DAILY_STEP3 = OUT_DIR / "daily_battery_revenue.csv"
HOURLY_STEP3 = OUT_DIR / "hourly_battery_dispatch.csv"

BASELINE_ETA = 0.85
BASELINE_CAP = 4.0
BASELINE_P_MAX = 1.0
N_DAYS = 365


def run_yearly_lp(
    groups: dict,
    eta_rt: float,
    e_cap: float,
    p_max: float = BASELINE_P_MAX,
) -> tuple[float, list[str]]:
    """Perfect-foresight LP for every local day; return annual revenue and issues."""
    issues: list[str] = []
    daily_rev: list[float] = []
    for local_date in sorted(groups.keys()):
        day_df = groups[local_date]
        prices = day_df["total_lmp_da"].to_numpy(dtype=float)
        opt = optimal_dispatch_day_params(prices, p_max, e_cap, eta_rt)
        day_issues = validate_optimal_day(prices, opt, local_date, p_max, e_cap, eta_rt)
        issues.extend(day_issues)
        if not opt.success:
            daily_rev.append(np.nan)
        else:
            daily_rev.append(opt.revenue)
    if len(daily_rev) != N_DAYS:
        issues.append(f"Expected {N_DAYS} days, got {len(daily_rev)}.")
    annual = float(np.nansum(daily_rev))
    return annual, issues


def load_baseline_annual_from_step3() -> float:
    daily = pd.read_csv(DAILY_STEP3, parse_dates=["local_date"])
    return float(daily["optimal_revenue_usd"].sum())


def pct_diff(value: float, baseline: float) -> float:
    if baseline == 0:
        return np.nan
    return 100.0 * (value - baseline) / baseline


def part_a_sensitivity(groups: dict, baseline_annual: float) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict] = []
    all_issues: list[str] = []

    rows.append(
        {
            "scenario_group": "baseline",
            "round_trip_efficiency": BASELINE_ETA,
            "energy_capacity_mwh": BASELINE_CAP,
            "power_mw": BASELINE_P_MAX,
            "annual_gross_revenue_usd": baseline_annual,
            "avg_daily_gross_revenue_usd": baseline_annual / N_DAYS,
            "pct_diff_vs_baseline": 0.0,
            "source": "step3_daily_battery_revenue_csv",
        }
    )

    for eta in (0.75, 0.90):
        annual, issues = run_yearly_lp(groups, eta_rt=eta, e_cap=BASELINE_CAP)
        all_issues.extend(issues)
        rows.append(
            {
                "scenario_group": "efficiency_sensitivity",
                "round_trip_efficiency": eta,
                "energy_capacity_mwh": BASELINE_CAP,
                "power_mw": BASELINE_P_MAX,
                "annual_gross_revenue_usd": annual,
                "avg_daily_gross_revenue_usd": annual / N_DAYS,
                "pct_diff_vs_baseline": pct_diff(annual, baseline_annual),
                "source": "step4_lp_rerun",
            }
        )

    for cap in (2.0, 6.0):
        annual, issues = run_yearly_lp(groups, eta_rt=BASELINE_ETA, e_cap=cap)
        all_issues.extend(issues)
        rows.append(
            {
                "scenario_group": "capacity_sensitivity",
                "round_trip_efficiency": BASELINE_ETA,
                "energy_capacity_mwh": cap,
                "power_mw": BASELINE_P_MAX,
                "annual_gross_revenue_usd": annual,
                "avg_daily_gross_revenue_usd": annual / N_DAYS,
                "pct_diff_vs_baseline": pct_diff(annual, baseline_annual),
                "source": "step4_lp_rerun",
            }
        )

    # Cross-check: re-run baseline params should match Step 3 (without double-counting in table)
    check_annual, check_issues = run_yearly_lp(
        groups, eta_rt=BASELINE_ETA, e_cap=BASELINE_CAP
    )
    all_issues.extend(check_issues)
    rel_err = abs(check_annual - baseline_annual) / max(abs(baseline_annual), 1.0)
    if rel_err > 1e-4:
        all_issues.append(
            f"Baseline LP rerun {check_annual:.4f} differs from Step 3 "
            f"{baseline_annual:.4f} (rel err {rel_err:.2e})."
        )

    return pd.DataFrame(rows), all_issues


def plot_sensitivity(sens: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    eff = sens[sens["scenario_group"].isin(["baseline", "efficiency_sensitivity"])].copy()
    eff = eff.sort_values("round_trip_efficiency")
    labels_eff = [f"{int(e * 100)}%" for e in eff["round_trip_efficiency"]]
    colors_eff = ["#999999" if s == "step3_daily_battery_revenue_csv" else "#d95f02" for s in eff["source"]]
    axes[0].bar(labels_eff, eff["annual_gross_revenue_usd"], color=colors_eff, edgecolor="white")
    axes[0].set_title("Sensitivity to Round-Trip Efficiency\n(4 MWh capacity; 1 MW power)")
    axes[0].set_xlabel("Round-Trip Efficiency")
    axes[0].set_ylabel("Annual Gross Revenue (USD)")
    axes[0].grid(axis="y", alpha=0.3)

    cap = sens[sens["scenario_group"].isin(["baseline", "capacity_sensitivity"])].copy()
    cap = cap.sort_values("energy_capacity_mwh")
    labels_cap = [f"{int(c)} MWh" for c in cap["energy_capacity_mwh"]]
    colors_cap = ["#999999" if s == "step3_daily_battery_revenue_csv" else "#1b7837" for s in cap["source"]]
    axes[1].bar(labels_cap, cap["annual_gross_revenue_usd"], color=colors_cap, edgecolor="white")
    axes[1].set_title("Sensitivity to Energy Capacity\n(85% efficiency; 1 MW power)")
    axes[1].set_xlabel("Energy Capacity")
    axes[1].set_ylabel("Annual Gross Revenue (USD)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Perfect-Foresight Optimal Arbitrage — Parameter Sensitivity (2025)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def part_b_market_impact(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict, list[str]]:
    issues: list[str] = []
    if len(hourly) != 8760:
        issues.append(f"Hourly Step 3 file has {len(hourly)} rows (expected 8760).")

    ch = hourly["optimal_charge_mwh"].to_numpy(dtype=float)
    dis = hourly["optimal_discharge_mwh"].to_numpy(dtype=float)
    prices = hourly["price_usd_per_mwh"].to_numpy(dtype=float)

    hourly = hourly.copy()
    hourly["net_grid_demand_mwh"] = ch - dis

    by_hour = (
        hourly.groupby("local_hour", observed=True)
        .agg(
            avg_charge_mwh=("optimal_charge_mwh", "mean"),
            avg_discharge_mwh=("optimal_discharge_mwh", "mean"),
            avg_net_grid_demand_mwh=("net_grid_demand_mwh", "mean"),
            n_intervals=("local_hour", "count"),
        )
        .reset_index()
        .rename(columns={"local_hour": "local_hour_ny"})
    )

    total_charge = float(ch.sum())
    total_discharge = float(dis.sum())
    net_loss_mwh = total_charge - total_discharge

    ch_mask = ch > SIMUL_EPS
    dis_mask = dis > SIMUL_EPS
    wavg_charge = float(np.dot(prices[ch_mask], ch[ch_mask]) / ch[ch_mask].sum()) if ch_mask.any() else np.nan
    wavg_discharge = (
        float(np.dot(prices[dis_mask], dis[dis_mask]) / dis[dis_mask].sum()) if dis_mask.any() else np.nan
    )

    summary = {
        "total_charging_energy_mwh": total_charge,
        "total_discharging_energy_mwh": total_discharge,
        "net_grid_consumption_from_losses_mwh": net_loss_mwh,
        "energy_weighted_avg_price_charge_usd_per_mwh": wavg_charge,
        "energy_weighted_avg_price_discharge_usd_per_mwh": wavg_discharge,
        "price_spread_discharge_minus_charge_usd_per_mwh": wavg_discharge - wavg_charge,
    }

    return by_hour, summary, issues


def plot_net_demand(by_hour: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    h = by_hour["local_hour_ny"].astype(int)
    ax.bar(h - 0.3, by_hour["avg_charge_mwh"], width=0.25, label="Avg charge (grid draw)", color="#d73027")
    ax.bar(
        h,
        -by_hour["avg_discharge_mwh"],
        width=0.25,
        label="Avg discharge (grid supply, negative)",
        color="#1a9850",
    )
    ax.plot(
        h,
        by_hour["avg_net_grid_demand_mwh"],
        marker="o",
        color="#542788",
        linewidth=2,
        label="Avg net grid demand (charge − discharge)",
    )
    ax.axhline(0, color="k", linewidth=0.6)
    ax.set_xticks(range(24))
    ax.set_xlabel("Local Hour of Day (America/New_York)")
    ax.set_ylabel("Energy per Interval (MWh)")
    ax.set_title(
        "Baseline Optimal Dispatch — Average Battery Impact on Grid Energy\n"
        "Hypothetical 1 MW / 4 MWh at Western Hub (2025 DA prices)"
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def market_implications_text(summary: dict) -> str:
    return f"""
## Electricity market implications (qualitative; baseline optimal dispatch)

Using Step 3 perfect-foresight optimal hourly dispatch for a hypothetical 1 MW / 4 MWh
battery priced at PJM Western Hub day-ahead LMP:

- **Charging** draws {summary['total_charging_energy_mwh']:,.1f} MWh from the grid in 2025,
  concentrated in lower-price hours (energy-weighted average charge price
  {summary['energy_weighted_avg_price_charge_usd_per_mwh']:.2f} USD/MWh).
- **Discharging** injects {summary['total_discharging_energy_mwh']:,.1f} MWh,
  concentrated in higher-price hours (energy-weighted average discharge price
  {summary['energy_weighted_avg_price_discharge_usd_per_mwh']:.2f} USD/MWh).
- **Efficiency losses** imply net grid consumption of
  {summary['net_grid_consumption_from_losses_mwh']:,.1f} MWh (charge minus discharge).
- The battery **shifts** consumption and supply across time: it adds demand when prices
  are relatively low and adds supply when prices are relatively high, which is the
  textbook arbitrage pattern for energy storage.

**Limitation (required):** This is a single hypothetical unit using historical hub
prices. It does **not** demonstrate or quantify system-wide reductions in PJM prices,
congestion, or peak demand. Real impacts depend on fleet size, location, transmission,
market rules, and operator behavior.
"""


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    issues: list[str] = []

    if not DAILY_STEP3.is_file() or not HOURLY_STEP3.is_file():
        print("ERROR: Run battery_dispatch.py (Step 3) first.")
        return 1

    df, load_warns = load_hourly_data()
    issues.extend(load_warns)
    groups = {d: g.reset_index(drop=True) for d, g in df.groupby("local_date", sort=True)}
    if len(groups) != N_DAYS:
        issues.append(f"Expected {N_DAYS} local days in price data, got {len(groups)}.")

    baseline_annual = load_baseline_annual_from_step3()
    sens_df, sens_issues = part_a_sensitivity(groups, baseline_annual)
    issues.extend(sens_issues)

    sens_path = OUT_DIR / "sensitivity_results.csv"
    sens_df.to_csv(sens_path, index=False)

    chart07 = FIG_DIR / "chart_07_sensitivity_analysis.png"
    plot_sensitivity(sens_df, chart07)

    hourly = pd.read_csv(HOURLY_STEP3)
    by_hour, mkt_summary, mkt_issues = part_b_market_impact(hourly)
    issues.extend(mkt_issues)

    mkt_path = OUT_DIR / "market_impact_by_hour.csv"
    by_hour.to_csv(mkt_path, index=False)

    chart08 = FIG_DIR / "chart_08_battery_net_demand_by_hour.png"
    plot_net_demand(by_hour, chart08)

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out("=" * 72)
    out("Step 4 — Sensitivity Analysis & Market Implications")
    out("=" * 72)
    out("\n## Part A: Sensitivity (perfect-foresight optimal)")
    out(f"Baseline annual revenue (reused Step 3, η=85%, 4 MWh): {baseline_annual:,.2f} USD")
    out(f"Baseline avg daily: {baseline_annual / N_DAYS:,.2f} USD/day")
    out("\nScenario table:")
    out(sens_df.to_string(index=False))

    out("\n## Part A validation")
    fail_days = [i for i in sens_issues if "LP failed" in i or "SOC" in i or "energy balance" in i]
    if fail_days:
        out(f"Failures: {len(fail_days)}")
        for f in fail_days[:15]:
            out(f"  {f}")
    else:
        out("PASS: All sensitivity LP runs succeeded with constraints satisfied.")
    baseline_mismatch = [i for i in sens_issues if "Baseline LP rerun" in i]
    if baseline_mismatch:
        for m in baseline_mismatch:
            out(f"WARN: {m}")
    else:
        out("PASS: Baseline LP rerun matches Step 3 totals (not double-counted in CSV).")

    out("\n## Part B: Market impact (baseline optimal dispatch from Step 3)")
    for k, v in mkt_summary.items():
        out(f"  {k}: {v:,.4f}" if isinstance(v, float) else f"  {k}: {v}")
    out(market_implications_text(mkt_summary))

    out("\n## Output files")
    out(f"  {sens_path}")
    out(f"  {mkt_path}")
    out(f"  {chart07}")
    out(f"  {chart08}")

    out("\n## Issues / warnings")
    if issues:
        unique = list(dict.fromkeys(issues))
        for i in unique:
            out(f"  - {i}")
    else:
        out("  None")

    out("=" * 72)
    report = OUT_DIR / "step4_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out(f"\nReport saved: {report}")

    critical = [i for i in issues if "LP failed" in i or "differs from Step 3" in i or "Expected" in i[:10]]
    return 1 if critical else 0


if __name__ == "__main__":
    sys.exit(main())