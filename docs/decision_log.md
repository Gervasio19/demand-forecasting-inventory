# Decision Log

Phase 0 (Discovery) — closed 2026-12-02. Every assumption marked **[H]** is hypothetical, not real business data.

| ID | Decision | Rationale |
|---|---|---|
| D01 | Dataset: **M5 Forecasting – Accuracy** (Walmart, Kaggle) | SKU-level daily data, real hierarchy, weekly sell prices give a cost basis for inventory economics, mix of smooth and intermittent demand |
| D02 | Subset: **store CA_1, all 3 categories (~3,049 series)**, using `sales_train_evaluation.csv` (d_1–d_1941) | Enough heterogeneity for segmentation, small enough to iterate on a laptop; pipeline stays extensible to more stores |
| D03 | Timeline: ~4–6 weeks, depth prioritised over speed | Portfolio project |
| D04 | User persona: **store replenishment planner reviewing orders weekly** → periodic-review (R, S) policy with R = 7 days as primary policy | Realistic for grocery/retail; dashboard answers "how much to order this week?" |
| D05 | Unmet demand = **lost sales** | Realistic for retail |
| D06 | Costs [H] derived from M5 prices: unit cost = price × (1 − margin [H]); holding rate 20–25%/yr [H]; stockout cost = lost margin + goodwill penalty [H]; fixed cost per order [H]. All in one YAML config | Anchored to real prices, fully configurable |
| D07 | Lead time: **fixed first, stochastic lead time as extension** | Learn the simple case, then quantify the effect of lead-time uncertainty on safety stock |
| D08 | **Probabilistic (quantile) forecasting is core** | The inventory layer depends on demand uncertainty |
| D09 | **Multi-product allocation under a budget constraint is core** | Main differentiator; requires constrained optimisation |
| D10 | Evaluation harness + baselines built **before** advanced models; thin end-to-end vertical slice early (Phase 4) | Fair model comparison; always have a working system |
| D11 | Stack: **pandas** for analysis/modelling, **DuckDB** for SQL on Parquet | Familiar tool + justified SQL use |
| D12 | Environment: shared local env allowed; repo ships `requirements.txt` (pinned at Phase 1 closure) + documented Python version; commands as `python -m dfio ...` (macOS + Windows) | Reproducible without depending on one machine |
| D13 | No MLflow; results logged to Parquet, reports in Markdown | Avoid overengineering |
| D14 | App deployment decision deferred to Phase 9 | Depends on artifact size and Kaggle redistribution rules |
| D15 | Raw M5 data is **never committed** | Kaggle competition rules forbid redistribution |
| D16 | Prophet and deep learning excluded unless EDA gives a specific justification; ARIMA only on aggregated series | Unsuitable for intermittent daily SKU data |

Phase 1 (Data acquisition & data contract) — 2026-12-02.

| ID | Decision | Rationale |
|---|---|---|
| D17 | **pandera** is the validation framework: declarative schemas for every raw input (after store filtering) and for the output table, validated lazily (all failures collected) and re-raised as `DataContractError`. Cross-table / whole-table rules (sales conservation, row count, per-item day coverage, active rows without price) are plain functions in `dfio.data.validate` | Schemas double as documentation and are reusable in tests and later phases; a single-DataFrame schema cannot express invariants that compare two tables |
| D18 | **Keep pre-launch rows** and add boolean **`is_active`** = True from the item's first week with a sell price onward. No rows are dropped. A missing price on an active row (post-launch gap) **fails the pipeline** — never silently filled. `is_active` is price-based and differs from the first-sale date used for the M5 RMSSE scale (needed in Phase 3, not added yet) | A missing price means "not on the shelf", so pre-launch zeros are not zero demand; keeping the rows preserves a rectangular panel while letting later phases mask them for intermittency, safety stock and metrics |
