# Demand Forecasting & Inventory Optimization

End-to-end decision-support system on the **M5 (Walmart)** dataset: probabilistic demand forecasts →
inventory policy parameters → simulated cost and service outcomes → an interactive dashboard for
a store replenishment planner.

> **Status:** Phase 10, final audit done, publication pending ([report](reports/phase10_final_audit.md)): **2 of 3 primary claims pass, 1 fails.** Phase 9 ✅ (the [app](#the-app), hand-tested by the owner). Phase 8 ✅ ([report](reports/phase8_allocation.md)): the registered criterion passes 4/4, but the gain is too small to matter in practice. Phase 7 ✅ ([report](reports/phase7_simulation.md)): both registered criteria pass 3/3. Phase 6 ✅ ([report](reports/phase6_policy.md)): P1 passes, P2 fails (5 of 6 cost scenarios).
>
> **Budget [H]: the allocation principle matters more than the optimiser.** With 60 % of the wanted stock budget, one common service level for all items costs **16 % less** than cutting every target by the same percentage. A unit-by-unit optimiser adds only **0.7 %**, so the simple rule is good enough.
>
> **Stress test [H]:** with random late deliveries, the cost-based target costs **$25.6k less** than the uniform 95 % target if neither plans for lateness (the registered test), but only **$12.2k less** if both do (normal demand, old stock keeps its value). **If stock older than 91 days loses half its cost and both plan for lateness, the result reverses:** the 95 % target is $13.0k cheaper. The directions are the same with ±30 % demand shocks. A reorder point costs less than the cost-based target in every case tested. Same demand year as Phase 6: a stress test, not independent confirmation.
>
> **Policy result [H]:** under hypothetical costs, a cost-based service target lowers total cost by **9.0 %** against a uniform 95 % target (95 % CI of the saving $5.7k–8.5k on $79.7k). **It reverses if old stock loses value:** the break-even is a loss of about 17 % of cost on stock older than 91 days (10 % for FOODS; post-hoc). It also fails with half the margin, and ties up $223k of stock at cost instead of $153k.
>
> **ML result:** at matched pooled fill rate, the LightGBM-driven policy needs **7.8 % less inventory** than the SES-driven one (95 % CI 5.7–10.3 %), without needing future prices. **This saving did not repeat in a second store (TX_1): 2.3 %, −3.6 to +6.8 %, a registered FAIL.** The lower forecast error did repeat: about 12 % lower there and about 13 % lower on the holdout.
>
> **Baseline result (Phase 4):** at matched pooled fill rate, the SES-driven (R, S) policy needs **12.9 % less inventory** than seasonal naive (95 % CI 11.1–14.8 %, item bootstrap). At matched cycle service level it is roughly a tie (SES needs 4.9 % *more* units at the 95 % target). Simulated on observed (censored) sales, lead time 7 days [H], no costs yet.
>
> All business costs in this project are hypothetical and labelled **[H]**. Simulated improvements
> are not verified real-world outcomes.

## The app

A weekly planning tool that answers *"what should I order this week, and why?"*, in English and Vietnamese. The pictures show the **demo mode: every item, sale and price is synthetic.**

![Orders page of the demo on an 80 % budget: what the budget removed, then the order list with quantities and reasons](docs/images/app_orders.png)

```bash
pip install -r app/requirements.txt          # Python 3.13; no M5 files and no LightGBM needed
streamlit run app/streamlit_app.py --server.address localhost
```

| Page | Question |
|---|---|
| [This week's orders](docs/images/app_orders.png) | What to order, why, what the budget removed, and which lines need a look? CSV download |
| [Overview](docs/images/app_overview.png) | What does the system do, what did the study find, and which tests failed? |
| [Demand history](docs/images/app_history.png) | How did an item, department or category sell up to today? |
| [Forecast and uncertainty](docs/images/app_forecast.png) | How much may sell in the next 7 to 21 days, and how good are the forecasts? |
| [Policy and budget trade-offs](docs/images/app_tradeoffs.png) | What did each simulated policy or budget cost, and how well did it serve? |
| [Assumptions and limitations](docs/images/app_assumptions.png) | Which values are hypothetical, and what is not modelled? |

Orders, targets and costs react to the week, budget, margin, holding rate, goodwill loss and write-off rates. **Service levels do not:** they are shown only for settings that were simulated.
For the same week and stock the app returns exactly the orders of the simulation engine (test).

**Full mode** shows the M5 results on a computer that holds the files: run `python -m dfio build-app-data` after Phases 5–8 (about 4 minutes), then the command above. It opens on
`localhost` only, holds no sales of the holdout and must not be published. Deployment of the demo: [`docs/deployment.md`](docs/deployment.md).

## Question this project answers

*"For each product in store CA_1, how much should be ordered this week to hit a target service
level at the lowest total inventory cost — and how much does a better forecast actually save?"*

## Key findings so far (Phase 2, [details](reports/phase2_eda.md))

- **Sparse at the day, smooth at the week:** 90 % of the 3,049 items are intermittent or lumpy at
  daily resolution, 61 % are smooth at weekly resolution — the weekly class drives the safety-stock
  distribution for the weekly (R = 7) review policy.
- **SNAP is a food effect:** SNAP days lift FOODS by +11.9 % vs ~+4 % elsewhere, i.e. ~8 pp
  attributable to SNAP if the early-month payday effect is similar across categories.
- **Off-shelf periods matter more than stockouts:** suspected stockouts cover 1.1–2.5 % of active
  days (depending on the detection threshold), but long "dormant" zero runs cover ~12 % and change the
  weekly demand class of 636 items — how to mask them is a Phase 3 decision.
- **Rule-based closure:** the store is closed every Dec 25 (5 days, zero sales) and is open every other day.

## Key findings, Phase 3 ([details](reports/phase3_baselines.md))

- **Leakage-proof harness first:** 13 rolling origins (Apr 2015 – Mar 2016), point + quantile
  forecasts for days and 7/14/28-day sums, holdout sales dropped before any model runs
  ([what did use them](#use-of-the-holdout)), and a test that catches a model reading the future.
- **Baselines to beat:** simple exponential smoothing for the 14-day protection interval (wQL 0.184,
  best at 8 of 13 origins) and a 28-day moving average × weekday index for daily accuracy (RMSSE
  0.698, best at 12 of 13); Croston/SBA over-forecast by +6–12 % and lose almost everywhere.
- **Window quantiles needed their own uncertainty model:** treating the days of a window as
  independent made a 90 % quantile of 14-day demand cover only ~85–87 %. Phase 3b estimates the
  window dispersion from each model's own multi-step errors inside the history. SES now covers
  90.7 % and passes the pre-registered gate (within 2 pp at 7/14 days in every ABC class) with no loss
  in accuracy. TSB and the weekday moving average **fail** it in one cell: items with a near-zero
  mean that sell again. That is a forecasting problem, left to Phase 5.
- **Masking with hindsight is biased between models:** dropping retrospectively "dormant" days
  would have made Croston the best model; the primary scenario masks only what a planner knows.

## Key findings, Phase 4 ([details](reports/phase4_vertical_slice.md))

- **Compare forecasts on the service-vs-stock curve, not at one target:** at τ = 0.95 the naive forecast has the
  best service of all, with four times the stock.
- **Hitting the service target does not prove a good forecast:** the seasonal naive covers only 84 % of 14-day
  windows but reaches 98 % cycle service, because unstable targets ratchet stock up and it can only sell off.
- **Calibrated is not the same as efficient:** at τ = 0.95 the calibrated window head covers 94.6 % (simpler head: 91.5 %) but
  needs 1–6 % more stock than the simpler head at equal fill rate.
- **Items that stop selling strand stock instead of triggering orders:** dormant items hold 11 % of stock value and
  generate 1.4 % of demand; their restarts cause 15 % of all lost units.

## Key findings, Phase 5 ([details](reports/phase5_ml_forecasting.md))

- **LightGBM beats both baselines where orders are decided:** 14-day wQL 0.159 vs 0.184 for SES, better at 13 of 13 origins.
- **One pre-registered check failed:** daily RMSSE on the slowest items (class C) is worse than a 28-day moving average (0.603 vs 0.596).
- **Known future prices add almost nothing:** the variant without them saves the same stock.
- **Dormant items needed their own model:** a hurdle head (restart probability × size) fixes their calibration and serves 96.5 % of
  restart demand (SES: 85.3 %), but the policy now also orders some stock for items that stay off the shelf.

## Key findings, Phase 6 ([details](reports/phase6_policy.md))

All costs are hypothetical **[H]**.

- **One target for all, but higher:** with costs proportional to price the best target is 99.2 % for every item. It costs less than
  95 % overall (−$7.2k), unless stock older than 91 days loses more than about 17 % of its cost (post-hoc break-even).
- **Different targets per item are suggested, not established:** in a post-hoc cut the gain comes from the best sellers, while
  class C costs 11 % more.
- **The better forecast is worth $7.3k (9.1 %)** against SES under the same cost-based rule (95 % CI $5.7k–9.0k, post-hoc).
- **Ordering less often saves more:** a reorder point cuts order lines by 35 % and cost by another 7.4 %, if a line costs $0.20.
- **Stock dormant items, but lightly:** a lower target for them is cheaper than the full target and than ordering nothing.
- **No gain from the one smoothing variant tested** (changes capped at 20 % a week), nor from a 98 % fill-rate target for lumpy items.

## Key findings, Phase 7 ([details](reports/phase7_simulation.md))

Lead times, shocks and costs are hypothetical **[H]**; the demand year is the one of Phase 6.

- **The cost-based target beats the 95 % target by less once both plan for late deliveries, and then loses if old stock loses value.** Cost difference with normal
  demand (95 % interval), minus means the cost-based target is cheaper:

  | | Old stock keeps its value | Stock older than 91 days loses 50 % |
  |---|---|---|
  | Neither plans for lateness (registered test) | −$25.6k (−29.5 to −21.8) | −$4.5k (−8.7 to −0.3) |
  | Both plan for lateness | **−$12.2k** (−15.5 to −9.0) | **+$13.0k** (+9.0 to +16.8) |

- **Late deliveries cost more than a four-week demand jump of 30 %:** about 4 times as much under the 95 % target, 3 times under the other policies.
- **Planning for late deliveries pays for every policy if stock keeps its value,** at the price of $18–34k more stock. At a 50 % write-off it clearly pays
  only for the 95 % target.
- **Late deliveries make stock on hand look smaller, not the money tied up:** stock on hand plus in transit stays the same.
- **Demand over 17 and 21 days is covered almost as well as over 14** (98.9–99.0 % at a 99.2 % target), except for the best sellers at 21 days.

## Key findings, Phase 8 ([details](reports/phase8_allocation.md))

Costs, lead times and budgets are hypothetical **[H]**; the demand year is the one of Phases 6 and 7. The budget covers stock on hand and on order, at 60–90 % of what the
cost-based target would hold ($363k).

- **The principle matters more than the optimiser.** At the 60 % budget one common service level costs 16 % less than cutting every target by the same percentage; the optimiser
  adds 0.7 %.
- **One common service level is good enough.** The optimiser beats it at 4 of 4 budgets (registered test), by $284–1,159 in 44 weeks. That is 0.4–0.8 % of cost, below the 1 % limit set in advance.
- **Filling class A completely before anything else costs 94–285 % more** than one common level. Only this extreme form was tested; it does not show that ABC prioritisation is wrong in general.
- **Hypothesis for Phase 10, not a recommendation (post-hoc):** a 90 % budget ties with no limit if stock keeps its value, and 80 % is the cheapest level tested if stock older
  than 91 days loses half its cost.
- **The formula's value of an extra dollar is too high** compared with the simulation, so it ranks weeks and budgets but is not an amount to expect.

## Key findings, Phase 10 ([details](reports/phase10_final_audit.md))

Registered before any code or run ([registration](docs/phase10_registration.md)); nothing was changed after the results. Costs are hypothetical **[H]**.

- **H1 PASS.** On the holdout of CA_1, opened once, LightGBM has a lower 14-day wQL than SES: 0.156 against 0.179 (difference −0.0227, −0.0296 to −0.0162).
- **T1 PASS.** The same in store TX_1, never analysed before: 0.185 against 0.211 (−0.0256, −0.0300 to −0.0215).
- **T2 FAIL.** The stock saving of CA_1 does not repeat in TX_1. Afterwards, a quarter of the extra lost units was traced to one best seller that returned after a break in sales;
  this is an explanation, not a new result.
- **The policy results repeat:** the cost-based target is cheaper than the 95 % target if stock keeps its value and dearer at a 50 % write-off; reorder points and one common service level under a budget win again.
- **Budget:** at a 50 % write-off 80 % is again the cheapest level tested. Without write-off the 90 % budget is not equivalent to no limit in TX_1: it is 1.1 % cheaper, so the registered equivalence is not confirmed.

## Use of the holdout

The holdout is the last 28 days of sales (d_1914–d_1941). **No forecast or policy was fitted or selected on holdout sales.** It is not
fully unseen, though: the Phase 2 analysis and the item labels made there (ABC by revenue, demand class) used the full history, and
the ABC labels are part of some pass/fail checks, among them C2a and C4 of Phase 5. The
[full list](reports/phase7_simulation.md#where-labels-from-the-full-history-enter-a-rule) is in the Phase 7 report. With labels that only look back, no decision changes; C4 would be a narrow pass instead of the
registered fail ([check](reports/phase8_label_check.md)). From now on, any label
used for a decision must be built only from data available at that time. The holdout was used once, in Phase 10, behind a [lock file](reports/phase10_holdout_lock.json).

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
│   ├── simulation/     # inventory simulator & KPIs
│   └── app/            # calculations of the app, build commands, demo generator
├── app/                # Streamlit app (reads artifacts only) and its synthetic demo data
├── artifacts/          # forecasts, policy parameters, simulation results (generated)
├── notebooks/          # narrative analysis & EDA (logic lives in src/)
├── reports/            # evaluation reports and figures
├── tests/              # pytest
└── docs/               # data acquisition, data dictionary, methodology, decision log
```

## Quick start

Requires **Python ≥ 3.10** (developed and tested on 3.13).

```bash
# 1. Clone
git clone https://github.com/Gervasio19/demand-forecasting-inventory.git
cd demand-forecasting-inventory

# 2. Install into an environment of your choice (a fresh venv is recommended)
python -m venv .venv               # optional
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # direct deps, pinned; also installs src/dfio in editable mode
# or, for an exact reproduction of the verified environment (incl. transitive deps):
# pip install -r requirements-lock.txt

# macOS only: LightGBM needs the OpenMP runtime -> brew install libomp   (Windows needs nothing extra)

# 3. Download the data (see docs/data_acquisition.md) into data/raw/

# 4. Run tests (the real-data integration test is skipped if data/raw/ is empty)
pytest

# 5. Run the pipeline
python -m dfio prepare             # Phase 1: validate raw files -> data/interim/ca1_sales_long.parquet
python -m dfio segment             # Phase 2: closure days, stockout runs, item segments -> data/processed/
python -m dfio backtest            # Phase 3: 13-origin backtest of 9 baselines -> data/processed/backtest/ (~6 min)
python -m dfio backtest --optional --comparison --sensitivity  # ... plus ETS, old-window-head variants, smoothing-constant variants (~12.5 min)
python -m dfio backtest --figures-only  # regenerate reports/figures/phase3_*.png from the saved tables
python -m dfio simulate            # Phase 4: weekly re-fit, (R, S) policy, daily simulation -> data/processed/simulation/ (~1 min)
python -m dfio simulate --figures-only  # regenerate reports/figures/phase4_*.png from the saved tables
# Phase 5 (LightGBM, about 1 h on 4 cores): commands at the end of reports/phase5_ml_forecasting.md
python -m dfio optimize            # Phase 6: cost-based targets and reorder points (needs the Phase 5 model cache) -> data/processed/phase6/policy/ (~3 min)
python -m dfio simulate --policy-config  # Phase 6: simulate and cost every policy -> data/processed/phase6/simulation/ (~35 s)

python -m dfio stress              # Phase 7: random lead times and demand shocks, 852 simulations -> data/processed/phase7/ (~8-16 min; --jobs 2 with little memory)
python -m dfio allocate            # Phase 8: split a stock budget six ways, 840 simulations -> data/processed/phase8/allocation/ (~10 min)
python -m dfio build-app-data      # Phase 9: files of the app in full mode -> artifacts/app/ (~4 min)
python -m dfio build-demo          # Phase 9: the synthetic demo -> app/demo_data/ (~1 min, needs no M5 files)
python -m dfio external-check      # Phase 10: the frozen pipeline on store TX_1, then the registered tests -> data/processed/TX_1/ (~1 h)
python -m dfio reproduce           # Phase 10: CA_1 again, compared with every saved table -> data/processed/phase10/reproduction/

# 6. Re-run the EDA notebook (writes reports/figures/phase2_*.png)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/02_eda.ipynb
```

**Reproduced on Windows.** Phases 1–4 were built on macOS (arm64) and rebuilt from the raw files on Windows 11
(x86-64) with the lock file: counts match exactly and the reported metrics agree at their printed precision
(details and one report rounding slip: D110). All Phase 5 results come from the Windows machine (D111).

**Dependency files.** `requirements.txt` lists the direct dependencies with exact pins — edit this
one when adding a library. `requirements-lock.txt` is the full `pip freeze` of a clean venv built
from it (Python 3.13, macOS) and pins every transitive package too; regenerate it after changing
`requirements.txt` (fresh venv → `pip install -r requirements.txt` → `pip freeze --exclude-editable`,
then keep the trailing `-e .`).

**Figures and notebook.** The committed `reports/figures/phase2_*.png` are **pixel-identical across
environments, but their bytes depend on the Pillow version** (the PNG encoder). They were generated with
Pillow 11.3; the lock file pins Pillow 13.0, so re-running the notebook there may show binary diffs on the
PNGs with no visual change. The notebook has **no automated test**: verify it with the `nbconvert`
command in step 6, which must finish without errors and leave `notebooks/02_eda.ipynb` unchanged.

`prepare` validates every input against the data contract, writes the long daily table
(5,918,109 rows = 3,049 items × 1,941 days, ~17 MB Parquet) and a validation summary to
[`reports/phase1_data_validation.md`](reports/phase1_data_validation.md). It fails loudly on a missing
raw file or any contract violation. Columns and semantics: [`docs/data_dictionary.md`](docs/data_dictionary.md).

## Roadmap

| # | Phase | Status |
|---|---|---|
| 0 | Discovery & requirements | ✅ |
| 1 | Data acquisition & data contract | ✅ |
| 2 | EDA & demand segmentation | ✅ |
| 3 | Evaluation harness + baselines | ✅ |
| 4 | Thin end-to-end vertical slice | ✅ |
| 5 | ML forecasting (LightGBM, quantiles) | ✅ |
| 6 | Inventory policy design | ✅ |
| 7 | Business simulation | ✅ |
| 8 | Budget-constrained multi-product allocation | ✅ |
| 9 | Decision-support app | ✅ |
| 10 | Final audit ✅ ([report](reports/phase10_final_audit.md)), documentation & publication | ⏳ |

Key decisions and their rationale: [`docs/decision_log.md`](docs/decision_log.md).

## Data

M5 Forecasting – Accuracy, Kaggle. Not redistributed here — see
[`docs/data_acquisition.md`](docs/data_acquisition.md).
