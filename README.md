# PJM Battery Storage Arbitrage Analysis

## Project Overview

This project evaluates battery storage arbitrage opportunities using historical day-ahead electricity prices from PJM Western Hub in 2025.

The analysis compares a simple fixed charging schedule with a perfect-foresight optimization model and examines how battery efficiency, energy capacity, and electricity price uncertainty affect potential revenue.

## Methodology

The study uses 8,760 hourly electricity prices and assumes a hypothetical battery with:

- 1 MW charging/discharging power
- 4 MWh energy capacity
- 85% round-trip efficiency

A linear programming model determines hourly charging and discharging decisions subject to battery operating constraints.

## Key Results

| Strategy | Annual Gross Revenue |
|---|---:|
| Fixed Schedule | $37,596 |
| Perfect-Foresight Optimal | $63,781 |

The perfect-foresight benchmark produces approximately **69.6% higher gross revenue** than the fixed schedule.

The fixed schedule also generates negative daily gross revenue on 42 days.

## Project Files

- `validate_pjm_data.py` — Data validation
- `analyze_prices.py` — Historical electricity price analysis
- `battery_dispatch.py` — Battery dispatch optimization
- `step4_analysis.py` — Sensitivity and market interaction analysis
- `refine_figures.py` — Chart formatting
- `risk_supplement.py` — Daily revenue risk analysis

## Limitations

The optimization uses historical prices with perfect foresight and represents an ex-post benchmark, not an executable trading strategy.

The analysis excludes battery investment costs, degradation, and detailed market bidding requirements.

## Data Source

PJM Data Miner 2 — Western Hub Day-Ahead Hourly LMPs, 2025.

The electricity price dataset is not included in this public repository. Data should be obtained through PJM's official channels.

## Tools

Python, pandas, NumPy, SciPy, and Matplotlib.
