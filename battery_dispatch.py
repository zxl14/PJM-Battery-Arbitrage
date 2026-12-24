"""Step 3: Simple hypothetical battery arbitrage — PJM Western Hub DA LMP 2025."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

CSV_PATH = Path(__file__).resolve().parent / "PJM_Western_Hub_2025.csv"
FIG_DIR = Path(__file__).resolve().parent / "outputs" / "figures"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

PRICE_COL = "total_lmp_da"
UTC_COL = "datetime_beginning_utc"
EPT_COL = "datetime_beginning_ept"
TZ_NY = "America/New_York"

P_MAX = 1.0  # MWh per hour (1 MW * 1 h)
E_CAP = 4.0  # MWh
ETA_RT = 0.85
ETA_C = float(np.sqrt(ETA_RT))
ETA_D = float(np.sqrt(ETA_RT))
DISCHARGE_MWH_TO_GRID = 0.85  # fixed schedule discharge energy to grid per hour
CHARGE_MWH_FROM_GRID = 1.0
DISCHARGE_LOCAL_HOURS = (17, 18, 19, 20)
N_CHARGE_HOURS_FIXED = 4

SIMUL_EPS = 1e-6
REV_TOL = 1e-4  # optimal should be >= fixed - REV_TOL


@dataclass
class DayFixedResult:
    feasible: bool
    message: str
    charge_mwh: np.ndarray
    discharge_mwh: np.ndarray
    soc: np.ndarray
    revenue: float


@dataclass
class DayOptResult:
    success: bool
    message: str
    charge_mwh: np.ndarray
    discharge_mwh: np.ndarray
    soc: np.ndarray
    revenue: float


@dataclass
class ValidationState:
    messages: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def note(self, msg: str) -> None:
        self.messages.append(msg)

    def fail(self, msg: str) -> None:
        self.issues.append(msg)


def load_hourly_data() -> tuple[pd.DataFrame, list[str]]:
    warns: list[str] = []
    df = pd.read_csv(CSV_PATH)
    n_raw = len(df)
    df[UTC_COL] = pd.to_datetime(df[UTC_COL])
    df[EPT_COL] = pd.to_datetime(df[EPT_COL])
    df = df.sort_values(UTC_COL, kind="mergesort").reset_index(drop=True)
    if len(df) != n_raw:
        warns.append("Row count changed during sort (unexpected).")
    if df[UTC_COL].duplicated().any():
        warns.append("Duplicate UTC timestamps in dataset.")

    utc_aware = df[UTC_COL].dt.tz_localize("UTC", ambiguous="raise", nonexistent="raise")
    ts_ny = utc_aware.dt.tz_convert(TZ_NY)
    df["timestamp_ny"] = ts_ny
    df["local_hour"] = ts_ny.dt.hour
    df["local_date"] = ts_ny.dt.date
    df["local_month"] = ts_ny.dt.month
    df[PRICE_COL] = pd.to_numeric(df[PRICE_COL], errors="coerce")
    return df, warns


def fixed_schedule_day(day_df: pd.DataFrame) -> DayFixedResult:
    """First 4 chronological hours charge 1 MWh; local 17–20 discharge 0.85 MWh to grid."""
    n = len(day_df)
    prices = day_df[PRICE_COL].to_numpy(dtype=float)
    c = np.zeros(n)
    d = np.zeros(n)
    msgs: list[str] = []

    if n < N_CHARGE_HOURS_FIXED:
        return DayFixedResult(
            False,
            f"Only {n} hour(s); need at least {N_CHARGE_HOURS_FIXED} for charging.",
            c,
            d,
            np.zeros(n + 1),
            np.nan,
        )

    for idx in range(N_CHARGE_HOURS_FIXED):
        c[idx] = CHARGE_MWH_FROM_GRID

    for h in DISCHARGE_LOCAL_HOURS:
        pos = np.where(day_df["local_hour"].to_numpy() == h)[0]
        if len(pos) != 1:
            return DayFixedResult(
                False,
                f"Expected exactly one interval for local hour {h}, found {len(pos)}.",
                c,
                d,
                np.zeros(n + 1),
                np.nan,
            )
        d[int(pos[0])] = DISCHARGE_MWH_TO_GRID

    soc = np.zeros(n + 1)
    for t in range(n):
        soc[t + 1] = soc[t] + ETA_C * c[t] - d[t] / ETA_D

    if soc[0] > SIMUL_EPS:
        msgs.append("starting SOC not zero")
    if abs(soc[-1]) > SIMUL_EPS:
        return DayFixedResult(
            False,
            f"Ending SOC = {soc[-1]:.6f} MWh (expected 0).",
            c,
            d,
            soc,
            np.nan,
        )
    if (soc < -SIMUL_EPS).any() or (soc > E_CAP + SIMUL_EPS).any():
        return DayFixedResult(
            False,
            f"SOC out of bounds [0, {E_CAP}]; min={soc.min():.6f}, max={soc.max():.6f}.",
            c,
            d,
            soc,
            np.nan,
        )
    if (c > P_MAX + SIMUL_EPS).any() or (d > P_MAX + SIMUL_EPS).any():
        return DayFixedResult(False, "Power limit violated in fixed schedule.", c, d, soc, np.nan)

    revenue = float(np.sum(prices * (d - c)))
    msg = "; ".join(msgs) if msgs else "OK"
    return DayFixedResult(True, msg, c, d, soc, revenue)


def optimal_dispatch_day_params(
    prices: np.ndarray,
    p_max: float = P_MAX,
    e_cap: float = E_CAP,
    eta_rt: float = ETA_RT,
) -> DayOptResult:
    n = len(prices)
    if n == 0:
        return DayOptResult(False, "empty day", np.array([]), np.array([]), np.array([]), np.nan)

    eta_c = float(np.sqrt(eta_rt))
    eta_d = float(np.sqrt(eta_rt))

    # x = [c_0..c_{n-1}, d_0..d_{n-1}, soc_1..soc_{n-1}]
    n_c = n
    n_d = n
    n_soc = max(n - 1, 0)
    n_var = n_c + n_d + n_soc

    def idx_c(t: int) -> int:
        return t

    def idx_d(t: int) -> int:
        return n_c + t

    def idx_soc(t: int) -> int:
        # soc_t for t in 1..n-1
        return n_c + n_d + (t - 1)

    obj = np.zeros(n_var)
    for t in range(n):
        obj[idx_c(t)] = prices[t]
        obj[idx_d(t)] = -prices[t]

    bounds = [(0.0, p_max)] * n_c + [(0.0, p_max)] * n_d + [(0.0, e_cap)] * n_soc

    if n_soc == 0:
        # Single-hour day (should not occur); still handle
        A_eq = np.zeros((1, n_var))
        A_eq[0, idx_c(0)] = -eta_c
        A_eq[0, idx_d(0)] = 1.0 / eta_d
        b_eq = np.zeros(1)
    else:
        A_eq = np.zeros((n, n_var))
        b_eq = np.zeros(n)
        for t in range(1, n + 1):
            row = t - 1
            if t < n:
                A_eq[row, idx_soc(t)] = 1.0
            if t > 1:
                A_eq[row, idx_soc(t - 1)] = -1.0
            A_eq[row, idx_c(t - 1)] = -eta_c
            A_eq[row, idx_d(t - 1)] = 1.0 / eta_d

    res = linprog(
        obj,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        return DayOptResult(False, res.message, np.zeros(n), np.zeros(n), np.zeros(n + 1), np.nan)

    x = res.x
    c = x[:n_c]
    d = x[n_c : n_c + n_d]
    soc = np.zeros(n + 1)
    if n_soc > 0:
        soc[1:n] = x[n_c + n_d :]
    for t in range(n):
        soc[t + 1] = soc[t] + eta_c * c[t] - d[t] / eta_d

    revenue = float(np.sum(prices * (d - c)))
    return DayOptResult(True, res.message, c, d, soc, revenue)


def optimal_dispatch_day(prices: np.ndarray) -> DayOptResult:
    return optimal_dispatch_day_params(prices, P_MAX, E_CAP, ETA_RT)


def validate_optimal_day(
    prices: np.ndarray,
    opt: DayOptResult,
    date,
    p_max: float = P_MAX,
    e_cap: float = E_CAP,
    eta_rt: float = ETA_RT,
) -> list[str]:
    """Return list of validation failure messages (empty if OK)."""
    issues: list[str] = []
    eta_c = float(np.sqrt(eta_rt))
    eta_d = float(np.sqrt(eta_rt))
    n = len(prices)
    if not opt.success:
        return [f"{date}: LP failed — {opt.message}"]
    c, d, soc = opt.charge_mwh, opt.discharge_mwh, opt.soc
    if (c > p_max + SIMUL_EPS).any() or (d > p_max + SIMUL_EPS).any():
        issues.append(f"{date}: power limit")
    if (soc < -SIMUL_EPS).any() or (soc > e_cap + SIMUL_EPS).any():
        issues.append(f"{date}: SOC bounds")
    if abs(soc[0]) > SIMUL_EPS or abs(soc[-1]) > SIMUL_EPS:
        issues.append(f"{date}: terminal SOC")
    for t in range(n):
        expected = soc[t] + eta_c * c[t] - d[t] / eta_d
        if abs(expected - soc[t + 1]) > 1e-5:
            issues.append(f"{date}: energy balance hour {t}")
            break
    return issues


def validate_dispatch(
    val: ValidationState,
    day_df: pd.DataFrame,
    fixed: DayFixedResult,
    opt: DayOptResult,
    date,
) -> None:
    n = len(day_df)
    prices = day_df[PRICE_COL].to_numpy(dtype=float)

    if not opt.success:
        val.fail(f"{date}: LP failed — {opt.message}")
        return

    c, d, soc = opt.charge_mwh, opt.discharge_mwh, opt.soc
    if len(c) != n:
        val.fail(f"{date}: length mismatch")
        return
    if (c < -SIMUL_EPS).any() or (d < -SIMUL_EPS).any():
        val.fail(f"{date}: negative c or d in optimal")
    if (c > P_MAX + SIMUL_EPS).any() or (d > P_MAX + SIMUL_EPS).any():
        val.fail(f"{date}: power limit violated (optimal)")
    if (soc < -SIMUL_EPS).any() or (soc > E_CAP + SIMUL_EPS).any():
        val.fail(f"{date}: SOC bounds violated (optimal)")
    if abs(soc[0]) > SIMUL_EPS or abs(soc[-1]) > SIMUL_EPS:
        val.fail(f"{date}: optimal start/end SOC not zero")
    for t in range(n):
        expected = soc[t] + ETA_C * c[t] - d[t] / ETA_D
        if abs(expected - soc[t + 1]) > 1e-5:
            val.fail(f"{date}: energy balance mismatch hour {t}")
            break

    simul_rev = float(np.sum(prices * (d - c)))
    if abs(simul_rev - opt.revenue) > 1e-4:
        val.fail(f"{date}: revenue mismatch {simul_rev} vs {opt.revenue}")

    both = (c > SIMUL_EPS) & (d > SIMUL_EPS)
    if both.any():
        hrs = day_df["local_hour"].to_numpy()[both].tolist()
        val.note(f"{date}: simultaneous charge & discharge in hour(s) {hrs} (optimal LP).")

    if fixed.feasible and opt.revenue + REV_TOL < fixed.revenue:
        val.fail(
            f"{date}: optimal revenue {opt.revenue:.4f} < fixed {fixed.revenue:.4f}"
        )


def hand_check_example(day_df: pd.DataFrame, fixed: DayFixedResult) -> str:
    """Short narrative for one day with small integer-friendly numbers where possible."""
    d = day_df["local_date"].iloc[0]
    lines = [
        f"Hand-check example — local date {d} (America/New_York)",
        f"Round-trip efficiency = {ETA_RT:.2f}, eta_charge = eta_discharge = {ETA_C:.6f}.",
        "Hourly gross revenue = price_t * (discharge_to_grid_t - charge_from_grid_t) USD.",
        "",
        f"{'Hr':>3} {'Price':>10} {'Charge':>8} {'Disch':>8} {'HourRev':>12}",
    ]
    prices = day_df[PRICE_COL].to_numpy()
    total = 0.0
    for t in range(len(day_df)):
        hr = int(day_df["local_hour"].iloc[t])
        ch = fixed.charge_mwh[t]
        dis = fixed.discharge_mwh[t]
        rev = prices[t] * (dis - ch)
        total += rev
        if ch > 0 or dis > 0:
            lines.append(
                f"{hr:3d} {prices[t]:10.4f} {ch:8.2f} {dis:8.2f} {rev:12.4f}"
            )
    lines.append(f"\nSum hourly revenue = {total:.4f} USD (fixed schedule).")
    lines.append(f"Ending SOC from simulation = {fixed.soc[-1]:.6f} MWh (expect 0).")
    return "\n".join(lines)


def pick_hand_check_day(daily_rows: list[dict], groups: dict) -> tuple:
    """Prefer a fixed-feasible day with both charge and discharge activity."""
    for row in sorted(daily_rows, key=lambda r: r["local_date"]):
        if not row["fixed_feasible"]:
            continue
        day_df = groups[row["local_date"]]
        fixed = fixed_schedule_day(day_df)
        if fixed.feasible and fixed.charge_mwh.sum() > 0:
            return row["local_date"], day_df, fixed
    first = daily_rows[0]["local_date"]
    return first, groups[first], fixed_schedule_day(groups[first])


def plot_example_day(
    day_df: pd.DataFrame,
    opt: DayOptResult,
    path: Path,
    title_date,
) -> None:
    hours = day_df["local_hour"].to_numpy()
    prices = day_df[PRICE_COL].to_numpy()
    t = np.arange(len(hours))

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(t - 0.25, prices, width=0.5, color="#4393c3", alpha=0.7, label="DA LMP")
    ax1.set_ylabel("Price (USD/MWh)")
    ax1.set_xlabel("Hour index within local day (chronological)")
    ax1.set_xticks(t)
    ax1.set_xticklabels([str(int(h)) for h in hours], rotation=45, ha="right")
    ax1.set_title(
        f"Perfect-Foresight Dispatch Example — {title_date}\n"
        "(Western Hub DA; ex-post upper bound, not real-time strategy)"
    )

    ax2 = ax1.twinx()
    width = 0.35
    ax2.bar(
        t,
        opt.charge_mwh,
        width=width,
        color="#d73027",
        alpha=0.8,
        label="Charge (MWh from grid)",
    )
    ax2.bar(
        t + width,
        -opt.discharge_mwh,
        width=width,
        color="#1a9850",
        alpha=0.8,
        label="Discharge (MWh to grid, negative)",
    )
    ax2.plot(
        t,
        opt.soc[:-1],
        color="#542788",
        marker="o",
        linewidth=2,
        label="SOC before hour (MWh)",
    )
    ax2.axhline(0, color="k", linewidth=0.5)
    ax2.set_ylabel("Energy (MWh)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumulative(daily: pd.DataFrame, path: Path) -> None:
    d = daily.sort_values("local_date").copy()
    d["cum_fixed"] = d["fixed_revenue_usd"].cumsum()
    d["cum_optimal"] = d["optimal_revenue_usd"].cumsum()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = pd.to_datetime(d["local_date"])
    ax.plot(x, d["cum_fixed"], label="Fixed schedule (cumulative)", color="#e66101", linewidth=2)
    ax.plot(
        x,
        d["cum_optimal"],
        label="Perfect-foresight optimal (cumulative)",
        color="#5e3c99",
        linewidth=2,
    )
    ax.set_title("Cumulative Gross Arbitrage Revenue — 2025")
    ax.set_xlabel("Local calendar date")
    ax.set_ylabel("Cumulative revenue (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df, load_warns = load_hourly_data()
    val = ValidationState()
    for w in load_warns:
        val.note(w)

    if len(df) != 8760:
        val.fail(f"Expected 8760 hourly rows, got {len(df)}.")

    groups = {d: g.reset_index(drop=True) for d, g in df.groupby("local_date", sort=True)}
    if len(groups) != 365:
        val.fail(f"Expected 365 local calendar days, got {len(groups)}.")

    hourly_records: list[dict] = []
    daily_records: list[dict] = []
    fixed_infeasible: list[str] = []

    for local_date in sorted(groups.keys()):
        day_df = groups[local_date]
        prices = day_df[PRICE_COL].to_numpy(dtype=float)
        fixed = fixed_schedule_day(day_df)
        opt = optimal_dispatch_day(prices)
        validate_dispatch(val, day_df, fixed, opt, local_date)

        if not fixed.feasible:
            fixed_infeasible.append(f"{local_date}: {fixed.message}")

        daily_records.append(
            {
                "local_date": local_date,
                "n_hours": len(day_df),
                "fixed_feasible": fixed.feasible,
                "fixed_revenue_usd": fixed.revenue if fixed.feasible else np.nan,
                "optimal_revenue_usd": opt.revenue if opt.success else np.nan,
                "revenue_uplift_usd": (
                    opt.revenue - fixed.revenue
                    if fixed.feasible and opt.success
                    else np.nan
                ),
                "fixed_message": fixed.message,
                "optimal_solver_message": opt.message,
            }
        )

        for t in range(len(day_df)):
            hourly_records.append(
                {
                    "datetime_beginning_utc": day_df[UTC_COL].iloc[t],
                    "timestamp_ny": day_df["timestamp_ny"].iloc[t],
                    "local_date": local_date,
                    "local_hour": int(day_df["local_hour"].iloc[t]),
                    "price_usd_per_mwh": prices[t],
                    "fixed_charge_mwh": fixed.charge_mwh[t],
                    "fixed_discharge_mwh": fixed.discharge_mwh[t],
                    "fixed_soc_end_mwh": fixed.soc[t + 1],
                    "fixed_hourly_revenue_usd": prices[t]
                    * (fixed.discharge_mwh[t] - fixed.charge_mwh[t]),
                    "optimal_charge_mwh": opt.charge_mwh[t] if opt.success else np.nan,
                    "optimal_discharge_mwh": opt.discharge_mwh[t] if opt.success else np.nan,
                    "optimal_soc_end_mwh": opt.soc[t + 1] if opt.success else np.nan,
                    "optimal_hourly_revenue_usd": (
                        prices[t] * (opt.discharge_mwh[t] - opt.charge_mwh[t])
                        if opt.success
                        else np.nan
                    ),
                }
            )

    hourly_out = pd.DataFrame(hourly_records)
    daily_out = pd.DataFrame(daily_records)

    if len(hourly_out) != len(df):
        val.fail(
            f"Hourly output rows {len(hourly_out)} != input rows {len(df)}."
        )

    n_out_hours = hourly_out.groupby("local_date").size()
    if not (n_out_hours == df.groupby("local_date").size()).all():
        val.fail("Hour counts per day do not match source after dispatch.")

    # Example chart: day with highest optimal revenue uplift or high optimal revenue
    example_date = daily_out.loc[
        daily_out["revenue_uplift_usd"].idxmax(skipna=True), "local_date"
    ]
    example_df = groups[example_date]
    example_opt = optimal_dispatch_day(example_df[PRICE_COL].to_numpy())

    # Hand-check: simpler day — first fixed-feasible January weekday
    hc_date, hc_df, hc_fixed = pick_hand_check_day(daily_records, groups)
    hand_check_text = hand_check_example(hc_df, hc_fixed)

    chart05 = FIG_DIR / "chart_05_battery_dispatch_example.png"
    chart06 = FIG_DIR / "chart_06_strategy_comparison.png"
    plot_example_day(example_df, example_opt, chart05, example_date)
    plot_cumulative(daily_out, chart06)

    daily_out.to_csv(OUT_DIR / "daily_battery_revenue.csv", index=False)
    hourly_out.to_csv(OUT_DIR / "hourly_battery_dispatch.csv", index=False)

    # Monthly aggregation
    daily_out["local_month"] = pd.to_datetime(daily_out["local_date"]).dt.month
    monthly = daily_out.groupby("local_month").agg(
        days=("local_date", "count"),
        fixed_revenue_usd=("fixed_revenue_usd", "sum"),
        optimal_revenue_usd=("optimal_revenue_usd", "sum"),
        avg_fixed_daily_usd=("fixed_revenue_usd", "mean"),
        avg_optimal_daily_usd=("optimal_revenue_usd", "mean"),
    )
    monthly.to_csv(OUT_DIR / "monthly_battery_revenue.csv")

    ann_fixed = daily_out["fixed_revenue_usd"].sum()
    ann_opt = daily_out["optimal_revenue_usd"].sum()
    neg_fixed_days = daily_out.loc[daily_out["fixed_revenue_usd"] < 0, "local_date"].tolist()
    simul_days = [
        r for r in val.messages if "simultaneous charge" in r.lower()
    ]

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out("=" * 72)
    out("PJM Western Hub 2025 — Battery Arbitrage Dispatch (Step 3)")
    out("=" * 72)
    out("\n## Modeling assumptions")
    out(f"- Asset: {P_MAX} MW charge/discharge, {E_CAP} MWh, eta_rt={ETA_RT}")
    out(f"- eta_charge = eta_discharge = sqrt({ETA_RT}) = {ETA_C:.6f}")
    out("- Daily reset: SOC 0 at start and end of each local calendar day")
    out("- Price-taking at Western Hub DA LMP; no fees, degradation, or capital cost")
    out("- Optimal dispatch: perfect foresight LP (ex-post upper bound)")

    out("\n## Load / integrity")
    for w in load_warns:
        out(f"- {w}")
    out(f"- Hourly rows processed: {len(df):,} (output {len(hourly_out):,})")
    out(f"- Local calendar days: {len(groups)}")

    out("\n## Annual gross arbitrage revenue (USD)")
    out(f"- Fixed schedule total:        {ann_fixed:,.2f}")
    out(f"- Perfect-foresight optimal:   {ann_opt:,.2f}")
    out(f"- Uplift (optimal − fixed):    {ann_opt - ann_fixed:,.2f}")
    out(f"- Mean daily fixed:            {daily_out['fixed_revenue_usd'].mean():,.2f}")
    out(f"- Mean daily optimal:          {daily_out['optimal_revenue_usd'].mean():,.2f}")
    out(f"- Days with negative fixed revenue: {len(neg_fixed_days)}")
    if neg_fixed_days[:10]:
        out(f"  Examples: {neg_fixed_days[:5]}")

    out("\n## Monthly totals (USD)")
    out(monthly.to_string())

    out("\n## Fixed schedule feasibility")
    if fixed_infeasible:
        out(f"INFEASIBLE days: {len(fixed_infeasible)}")
        for msg in fixed_infeasible[:10]:
            out(f"  {msg}")
    else:
        out("PASS: Fixed schedule feasible on all 365 local days.")

    out("\n## Validation")
    if val.issues:
        out("FAILURES:")
        for i in val.issues:
            out(f"  - {i}")
    else:
        out("PASS: All automated validation checks passed.")
    if simul_days:
        out(f"Simultaneous charge/discharge (optimal): {len(simul_days)} day(s) logged.")
        for s in simul_days[:10]:
            out(f"  {s}")
    else:
        out("No simultaneous charge/discharge above numerical tolerance in optimal dispatch.")

    out("\n## Hand-checkable one-day example (fixed schedule)")
    out(hand_check_text)

    out("\n## Illustrative optimal dispatch chart")
    out(f"Example date for chart_05 (max uplift day): {example_date}")

    out("\n## Output files")
    out(f"  {OUT_DIR / 'daily_battery_revenue.csv'}")
    out(f"  {OUT_DIR / 'hourly_battery_dispatch.csv'}")
    out(f"  {OUT_DIR / 'monthly_battery_revenue.csv'}")
    out(f"  {chart05}")
    out(f"  {chart06}")

    out("\n## Limitations")
    out(
        "- Fixed schedule is illustrative; evening discharge may buy high-price "
        "charge hours on some days."
    )
    out(
        "- Perfect-foresight optimal exceeds any causal DA bidding strategy; "
        "use only as theoretical benchmark."
    )
    out("- Hub LMP may differ from a battery's physical node.")
    out("- 1-hour granularity ignores intra-hour sub-hourly markets.")
    out("=" * 72)

    report_path = OUT_DIR / "battery_dispatch_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out(f"\nReport saved: {report_path}")

    return 1 if val.issues or fixed_infeasible else 0


if __name__ == "__main__":
    sys.exit(main())