"""PJM Western Hub 2025 DA LMP — read-only data validation."""
from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parent / "PJM_Western_Hub_2025.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
REPORT_PATH = OUTPUT_DIR / "data_validation_report.txt"

EXPECTED_PNODE_ID = 51288
EXPECTED_PNODE_NAME = "WESTERN HUB"
LMP_SUM_TOLERANCE = 0.02  # USD/MWh; allow small rounding vs components


def main() -> int:
    buffer = StringIO()
    lines: list[str] = []

    def out(msg: str = "") -> None:
        print(msg)
        lines.append(msg)
        buffer.write(msg + "\n")

    if not CSV_PATH.is_file():
        out(f"ERROR: CSV not found: {CSV_PATH}")
        _write_report(lines)
        return 1

    df = pd.read_csv(CSV_PATH)
    out("=" * 72)
    out("PJM Western Hub 2025 — Data Validation Report")
    out(f"Source: {CSV_PATH.name}")
    out("=" * 72)

    # --- 2. Structure overview ---
    out("\n## 1. Dataset structure (read-only load)")
    out(f"Row count: {len(df):,}")
    out(f"Column count: {len(df.columns)}")
    out("\nColumn names:")
    for i, c in enumerate(df.columns, 1):
        out(f"  {i:2d}. {c}")
    out("\nData types:")
    out(df.dtypes.to_string())
    out("\nFirst 5 records:")
    out(df.head(5).to_string())

    # --- 3. Pricing node ---
    out("\n## 2. Pricing node verification")
    unique_ids = df["pnode_id"].dropna().unique()
    unique_names = df["pnode_name"].dropna().unique()
    id_ok = len(unique_ids) == 1 and unique_ids[0] == EXPECTED_PNODE_ID
    name_ok = len(unique_names) == 1 and str(unique_names[0]).strip() == EXPECTED_PNODE_NAME
    out(f"Unique pnode_id values: {sorted(unique_ids.tolist())}")
    out(f"Unique pnode_name values: {[str(x) for x in unique_names]}")
    if id_ok and name_ok:
        out(f"PASS: All rows are pnode_id={EXPECTED_PNODE_ID} ({EXPECTED_PNODE_NAME}).")
    else:
        bad_id = df[df["pnode_id"] != EXPECTED_PNODE_ID]
        out(f"FAIL: {len(bad_id)} row(s) do not match expected pnode_id {EXPECTED_PNODE_ID}.")

    # --- Parse timestamps ---
    utc = pd.to_datetime(df["datetime_beginning_utc"], errors="coerce")
    ept = pd.to_datetime(df["datetime_beginning_ept"], errors="coerce")
    utc_parse_fail = utc.isna().sum() - df["datetime_beginning_utc"].isna().sum()
    ept_parse_fail = ept.isna().sum() - df["datetime_beginning_ept"].isna().sum()

    # --- 4. Calendar coverage ---
    out("\n## 3. Timestamp coverage (2025)")
    out("Chronological key: datetime_beginning_utc")
    if utc.notna().any():
        out(f"UTC min: {utc.min()}")
        out(f"UTC max: {utc.max()}")
    if ept.notna().any():
        out(f"EPT min: {ept.min()}")
        out(f"EPT max: {ept.max()}")

    year_start_utc = pd.Timestamp("2025-01-01 05:00:00")  # midnight EPT (EST) on Jan 1
    year_end_ept = pd.Timestamp("2025-12-31 23:00:00")
    # Last hour of 2025 in EPT → corresponding UTC depends on EST (UTC+5)
    year_end_utc_inclusive = pd.Timestamp("2026-01-01 04:00:00")  # 23:00 EST Dec 31

    utc_valid = utc.dropna().sort_values()
    expected_hours_non_leap = 8760

    first_utc = utc_valid.iloc[0] if len(utc_valid) else pd.NaT
    last_utc = utc_valid.iloc[-1] if len(utc_valid) else pd.NaT
    ept_valid = ept.dropna().sort_values()
    first_ept = ept_valid.iloc[0] if len(ept_valid) else pd.NaT
    last_ept = ept_valid.iloc[-1] if len(ept_valid) else pd.NaT

    coverage_notes: list[str] = []
    if first_ept == pd.Timestamp("2025-01-01 00:00:00") and last_ept == pd.Timestamp(
        "2025-12-31 23:00:00"
    ):
        coverage_notes.append(
            "PASS (EPT): Spans 2025-01-01 00:00 through 2025-12-31 23:00 local (inclusive hourly)."
        )
    else:
        coverage_notes.append(
            f"CHECK (EPT): Expected Jan 1 00:00 – Dec 31 23:00 2025; "
            f"got {first_ept} – {last_ept}."
        )

    if len(utc_valid) == expected_hours_non_leap:
        coverage_notes.append(
            f"PASS (UTC count): {len(utc_valid):,} rows matches 8760 non-leap-year hours."
        )
    else:
        coverage_notes.append(
            f"CHECK (UTC count): {len(utc_valid):,} rows; expected {expected_hours_non_leap} "
            f"for a full hourly year (non-leap)."
        )

    # DST: EPT should have 23h on spring-forward day, 25h on fall-back day
    ept_local = ept.dt.floor("h")
    hours_per_ept_day = ept_local.dt.date.value_counts()
    dst_spring = pd.Timestamp("2025-03-09").date()
    dst_fall = pd.Timestamp("2025-11-02").date()
    spring_count = int(hours_per_ept_day.get(dst_spring, 0))
    fall_count = int(hours_per_ept_day.get(dst_fall, 0))
    out("\nDaylight saving (EPT calendar days):")
    out(f"  2025-03-09 (spring forward): {spring_count} hour(s) — expect 23 if US Eastern rules apply.")
    out(f"  2025-11-02 (fall back):       {fall_count} hour(s) — expect 25 if US Eastern rules apply.")
    if spring_count == 23 and fall_count == 25:
        out("  PASS: Spring/fall hour counts consistent with US Eastern DST.")
    else:
        out("  NOTE: Review EPT timestamps if counts differ from 23/25.")

    for note in coverage_notes:
        out(note)

    # --- 5. Missing, duplicates, intervals ---
    out("\n## 4. Missing values, duplicates, hourly regularity")
    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0]
    optional_hub_cols = {"voltage", "equipment", "zone"}
    critical_cols = [c for c in df.columns if c not in optional_hub_cols]
    critical_missing = missing[critical_cols]
    critical_missing = critical_missing[critical_missing > 0]
    if missing_nonzero.empty:
        out("PASS: No missing values in any column.")
    else:
        out("Missing values per column:")
        out(missing_nonzero.to_string())
        if (
            set(missing_nonzero.index) <= optional_hub_cols
            and critical_missing.empty
        ):
            out(
                "NOTE: voltage, equipment, and zone are empty for all rows — "
                "typical for PJM HUB pricing nodes; not a blocker for LMP work."
            )

    dup_utc = df["datetime_beginning_utc"].duplicated(keep=False)
    n_dup_groups = df.loc[dup_utc, "datetime_beginning_utc"].nunique()
    n_dup_rows = dup_utc.sum()
    if n_dup_rows == 0:
        out("PASS: No duplicate datetime_beginning_utc values.")
    else:
        out(f"FAIL: {n_dup_rows} rows involved in duplicate UTC timestamps ({n_dup_groups} unique UTC values).")

    utc_sorted = utc_valid.reset_index(drop=True)
    if len(utc_sorted) > 1:
        deltas = utc_sorted.diff().dropna()
        irregular = deltas[deltas != pd.Timedelta(hours=1)]
        if irregular.empty:
            out("PASS: All consecutive UTC timestamps are exactly 1 hour apart.")
        else:
            out(f"FAIL: {len(irregular)} gap(s) are not 1 hour (showing up to 10):")
            for idx in irregular.index[:10]:
                prev_t = utc_sorted.iloc[idx - 1]
                curr_t = utc_sorted.iloc[idx]
                out(f"  {prev_t} -> {curr_t} ({deltas.loc[idx]})")
            missing_hours = _missing_hourly_slots(utc_sorted)
            if missing_hours:
                out(f"Inferred missing UTC hour slots: {len(missing_hours)} (first 5: {missing_hours[:5]})")
            extra_hours = _extra_hourly_slots(utc_sorted, utc_sorted.min(), utc_sorted.max())
            if extra_hours:
                out(f"Unexpected UTC timestamps outside strict range: {len(extra_hours)}")

    if utc_parse_fail or ept_parse_fail:
        out(f"WARN: Unparseable timestamps — UTC extra NaNs: {utc_parse_fail}, EPT extra NaNs: {ept_parse_fail}")

    # --- 6. total_lmp_da statistics ---
    out("\n## 5. Day-ahead total LMP (total_lmp_da, USD/MWh)")
    lmp = pd.to_numeric(df["total_lmp_da"], errors="coerce")
    neg_hours = int((lmp < 0).sum())
    out(f"Minimum:  {lmp.min():.6f}")
    out(f"Maximum:  {lmp.max():.6f}")
    out(f"Mean:     {lmp.mean():.6f}")
    out(f"Median:   {lmp.median():.6f}")
    out(f"Std dev:  {lmp.std():.6f}")
    out(f"Negative-price hours: {neg_hours:,}")

    # --- 7. LMP decomposition ---
    out("\n## 6. LMP component reconciliation")
    out("Check: total_lmp_da ≈ system_energy_price_da + congestion_price_da + marginal_loss_price_da")
    energy = pd.to_numeric(df["system_energy_price_da"], errors="coerce")
    cong = pd.to_numeric(df["congestion_price_da"], errors="coerce")
    loss = pd.to_numeric(df["marginal_loss_price_da"], errors="coerce")
    recomputed = energy + cong + loss
    residual = (lmp - recomputed).abs()
    max_res = residual.max()
    n_over_tol = int((residual > LMP_SUM_TOLERANCE).sum())
    out(f"Tolerance: ±{LMP_SUM_TOLERANCE} USD/MWh")
    out(f"Max |residual|: {max_res:.6f}")
    out(f"Mean |residual|: {residual.mean():.6f}")
    if n_over_tol == 0:
        out("PASS: All rows reconcile within tolerance.")
    else:
        out(f"FAIL: {n_over_tol} row(s) exceed tolerance.")
        worst = residual.nlargest(5)
        for i in worst.index:
            out(
                f"  row {i}: total={lmp.iloc[i]:.6f}, sum={recomputed.iloc[i]:.6f}, "
                f"|diff|={residual.iloc[i]:.6f}, utc={df.loc[i, 'datetime_beginning_utc']}"
            )

    # --- Summary ---
    out("\n## 7. Summary")
    issues: list[str] = []
    if not (id_ok and name_ok):
        issues.append("pricing node mismatch")
    if n_dup_rows > 0:
        issues.append("duplicate UTC timestamps")
    if len(utc_sorted) > 1 and not irregular.empty:
        issues.append("irregular hourly UTC intervals")
    if not critical_missing.empty:
        issues.append("missing values in critical columns")
    if n_over_tol > 0:
        issues.append("LMP component reconciliation failures")
    if len(utc_valid) != expected_hours_non_leap:
        issues.append("row count differs from 8760")
    if issues:
        out("Issues requiring attention: " + "; ".join(issues))
    else:
        out("No critical issues detected in automated checks.")

    out("\n" + "=" * 72)
    _write_report(lines)
    out(f"\nReport saved to: {REPORT_PATH}")
    return 0 if not issues else 2


def _missing_hourly_slots(sorted_utc: pd.Series) -> list[pd.Timestamp]:
    if sorted_utc.empty:
        return []
    full = pd.date_range(sorted_utc.min(), sorted_utc.max(), freq="h")
    have = set(sorted_utc)
    return [t for t in full if t not in have]


def _extra_hourly_slots(
    sorted_utc: pd.Series, t_min: pd.Timestamp, t_max: pd.Timestamp
) -> list[pd.Timestamp]:
    full = set(pd.date_range(t_min, t_max, freq="h"))
    return [t for t in sorted_utc if t not in full]


def _write_report(lines: list[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())