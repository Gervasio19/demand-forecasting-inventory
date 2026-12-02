# Demand Forecasting & Inventory Optimization

End-to-end decision-support system on the **M5 (Walmart)** dataset: probabilistic demand forecasts →
inventory policy parameters → simulated cost and service outcomes → an interactive dashboard for
a store replenishment planner.

> **Status:** 🚧 Phase 1 — Data acquisition & data contract.
> All business costs in this project are hypothetical and labelled **[H]**. Simulated improvements
> are not verified real-world outcomes.

## Question this project answers

*"For each product in store CA_1, how much should be ordered this week to hit a target service
level at the lowest total inventory cost — and how much does a better forecast actually save?"*

## Project structure

```
demand-forecasting-inventory/
├── configs/            # YAML configs: data subset, backtest windows, cost & lead-time assumptions [H]
├── data/
│   ├── raw/            # original M5 CSVs (you download these — git-ignored)
│   ├── interim/        # validated Parquet tables (generated)
│   └── processed/      # feature tables (generated)
├── src/dfio/
│   ├── data/           # load, validate, reshape
│   ├── features/       # calendar, price, lag/rolling features
│   ├── forecasting/    # baselines, statistical & ML models (quantile output)
│   ├── evaluation/     # metrics, rolling-origin backtesting
│   ├── inventory/      # safety stock, reorder policies, allocation
│   └── simulation/     # inventory simulator & KPIs
├── app/                # Streamlit app (reads artifacts only)
├── artifacts/          # forecasts, policy parameters, simulation results (generated)
├── notebooks/          # narrative analysis & EDA (logic lives in src/)
├── reports/            # evaluation reports and figures
├── tests/              # pytest
└── docs/               # data acquisition, data dictionary, methodology, decision log
```

## Quick start

Requires **Python ≥ 3.10**.

```bash
# 1. Clone
git clone https://github.com/Gervasio19/demand-forecasting-inventory.git
cd demand-forecasting-inventory

# 2. Create an environment (optional but recommended) and install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Download the data (see docs/data_acquisition.md) into data/raw/

# 4. Run tests
pytest

# 5. Run the pipeline
python -m dfio prepare             # Phase 1 (in progress)
```

## Roadmap

| # | Phase | Status |
|---|---|---|
| 0 | Discovery & requirements | ✅ |
| 1 | Data acquisition & data contract | 🚧 |
| 2 | EDA & demand segmentation | ⏳ |
| 3 | Evaluation harness + baselines | ⏳ |
| 4 | Thin end-to-end vertical slice | ⏳ |
| 5 | ML forecasting (LightGBM, quantiles) | ⏳ |
| 6 | Inventory policy design | ⏳ |
| 7 | Business simulation | ⏳ |
| 8 | Budget-constrained multi-product allocation | ⏳ |
| 9 | Decision-support app | ⏳ |
| 10 | Documentation & final audit | ⏳ |

Key decisions and their rationale: [`docs/decision_log.md`](docs/decision_log.md).

## Data

M5 Forecasting – Accuracy, Kaggle. Not redistributed here — see
[`docs/data_acquisition.md`](docs/data_acquisition.md).
