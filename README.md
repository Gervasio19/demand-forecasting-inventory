# Weekly Replenishment Planner

**From a demand forecast to an order list with reasons, tested on Walmart's M5 data.**

**▶ [Open the live demo](https://demand-forecasting-inventory.streamlit.app)** (synthetic data, English and Vietnamese; it may need a minute to wake up)

A store manager decides every week how much of about 3,000 products to order. Too little loses sales, too much ties up money. This project forecasts demand with its uncertainty, turns the
forecast into order quantities, splits a limited budget over the products, and explains each order line in an app.

## Main result

**A LightGBM model lowers the 14-day forecast error by about 12 % against exponential smoothing. The gain repeated on data kept back until the end (12.7 %) and in a second store (12.2 %).**

![Forecast error is lower in all three checks; the stock saving of the first store does not repeat in the second](reports/figures/phase10_01_main_result.png)

**A better forecast did not reliably mean less stock.** In the store used for development the model needed 7.8 % less stock for the same service. In the second store it was 2.3 %, and the
interval includes zero: this test **failed**.

Error = weighted quantile loss (wQL), which judges the whole forecast range. Test rules were written down before the final runs, and nothing was changed after them.

| Final check | Result (95 % interval) | |
|---|---|---|
| **H1** Lower forecast error, last 28 days of store CA_1 | −12.7 % (−16.5 to −9.0) | ✅ PASS |
| **T1** Lower forecast error, second store TX_1 | −12.2 % (−14.2 to −10.2) | ✅ PASS |
| **T2** Less stock at equal service, second store TX_1 | 2.3 % less (−3.6 to +6.8) | ❌ FAIL |
| **S1–S7** Secondary tests in TX_1 | all confirmed except **S6** | ❌ S6 not met |

Post-hoc explanation of T2: about a quarter of the extra units lost came from one best seller that returned after a break in sales ([report](reports/phase10_final_audit.md)).

## The app

It answers *"what should I order this week, and why?"* in English and Vietnamese. **Every item, sale and price in the demo and the picture is synthetic.**

![Orders page of the demo on an 80 % budget: what the budget removed, then the order list with quantities and reasons](docs/images/app_orders.png)

To run it on your computer:

```bash
git clone https://github.com/Gervasio19/demand-forecasting-inventory.git
cd demand-forecasting-inventory
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt    # Python 3.13; no M5 files needed
streamlit run app/streamlit_app.py --server.address localhost
```

More pictures: [overview](docs/images/app_overview.png), [forecast](docs/images/app_forecast.png), [policies and budgets](docs/images/app_tradeoffs.png), [assumptions](docs/images/app_assumptions.png).

## How it works

1. **Forecast.** One LightGBM model for all products, with a separate part for products that have stopped selling. It predicts the whole range of demand, not one number.
2. **Target stock.** The assumed cost of running out is weighed against the assumed cost of holding stock. Late deliveries are planned for.
3. **Budget.** If money is short, all products are held to one common service level.
4. **Check.** 13 forecast dates and 51 simulated weeks, with a test that catches a model reading the future. Then the last 28 days, opened once, and a second store with frozen settings.

## What else the study found

Costs are hypothetical, so these amounts compare policies; they are not real savings. The direction was the same in both stores.

- **How a tight budget is split matters.** At 60 % of the wanted stock, one common service level cost 16 % less than cutting every product equally (17 % in TX_1). An optimiser added only 0.7 % in CA_1, so the app
  uses the simple rule.
- **High stock targets are not always right.** Cost-based targets were 13 % cheaper than a fixed 95 % service level (12 % in TX_1). If stock older than 91 days loses half its value, they were 11 % more
  expensive (16 % in TX_1).

## Limitations

- **All costs, lead times and budgets are hypothetical.** M5 holds sales and prices only. The results are simulations, not savings measured in a shop.
- **Both stores cover the same years and belong to the same retailer.** Nothing here shows how the method works elsewhere or later.
- **Observed sales are not demand.** Sales lost to an empty shelf are invisible, so the simulated service is optimistic.
- **The last 28 days were not fully unseen.** The first data exploration covered them, but no forecast or policy was trained or chosen on them.
- **Products that return after a break in sales are forecast too low for some time.** This is the clearest weakness and the next thing to work on. The model was not changed after the final check.
- **Other tests failed too:** C4 (daily error of the slowest products) and P2 (cost advantage with half the margin). S6 (a 90 % budget as good as no limit) is not confirmed.

## More

| | |
|---|---|
| [One-page summary](docs/summary.md) | the project in one page |
| [Final audit](reports/phase10_final_audit.md) and [its registration](docs/phase10_registration.md) | every result against what was expected |
| [Findings by phase](docs/findings.md) | details, with links to all reports |
| [Run and reproduce](docs/reproduce.md) | full set-up on Windows and macOS, pipeline, project structure |
| [Decision log](docs/decision_log.md) | every decision and its reason |
| [Data dictionary](docs/data_dictionary.md), [deployment](docs/deployment.md) | tables; how to host the demo |

**Tools:** Python, LightGBM, pandas, NumPy, SciPy, Streamlit, Plotly, pytest.

**AI assistance:** built with Claude as a coding assistant. Decisions, reviews and results are recorded in the [decision log](docs/decision_log.md).

**Data:** [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy), Kaggle. The competition rules do not allow the data to be passed on, so they are **not included**
([how to get them](docs/data_acquisition.md)).

**Licence:** [MIT](LICENSE) for the code and the synthetic demo data. It does not cover the M5 data.
