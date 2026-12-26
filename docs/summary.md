# Weekly Replenishment Planner — one-page summary

**Problem.** A store manager orders about 3,000 products every week. Too little loses sales, too much ties up money. How much should be ordered, and does a better forecast help?

**What was built.** A system that forecasts demand with its uncertainty, sets a stock target for every product, splits a limited budget, and shows an order list with a reason for each line. The app is in English and
Vietnamese and has a [public demo](https://demand-forecasting-inventory.streamlit.app) with synthetic data only.

**Data.** M5 (Walmart, 2011–2016): 3,049 products in store CA_1 for development, store TX_1 for the final check.

**Main result.** The 14-day forecast error (wQL) is about 12 % lower than with exponential smoothing, and this repeated:

| Check | Error against exponential smoothing (95 % interval) |
|---|---|
| Store CA_1, 13 test dates (development) | −13.7 % (−16.3 to −11.4) |
| Store CA_1, last 28 days, opened once | −12.7 % (−16.5 to −9.0) |
| Second store TX_1, frozen settings | −12.2 % (−14.2 to −10.2) |

**What did not work.** In CA_1 the model needed 7.8 % less stock for the same service. In TX_1 it was 2.3 % (−3.6 to +6.8), so the registered test **failed** and the saving is not a general result.

**Other findings (hypothetical costs, simulated)**

- With 60 % of the wanted stock budget, one common service level cost 16 % less than equal cuts (17 % in TX_1). An optimiser added only 0.7 % in CA_1, so the simple rule was kept.
- Cost-based stock targets were 13 % cheaper than a fixed 95 % service level, but 11 % more expensive if stock older than 91 days loses half its value. The same reversal appeared in TX_1.

**How the results were protected**

- Rules were written down before the final runs: three main claims and seven groups of secondary tests. Two of the three main claims passed, one failed. One secondary test (S6) was not confirmed.
- The last 28 days were locked in the code and opened once. Nothing was changed after the results.
- Every saved result of the first store was computed again and came out identical before the final check.

**Limitations**

- Costs, lead times and budgets are assumed. These are not savings measured in a shop.
- Both stores cover the same years and the same retailer.
- Products that return after a break in sales are forecast too low for some time. This is future work.

**Tools.** Python, LightGBM, pandas, SciPy, Streamlit, pytest. Built with Claude as a coding assistant; decisions, reviews and results are in the [decision log](decision_log.md).

Details: [README](../README.md), [final audit](../reports/phase10_final_audit.md).
