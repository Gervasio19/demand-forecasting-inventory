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
| D19 | Hard contract check: **inactive rows must have `sales == 0`** (0 violations in CA_1) | Business rule (nothing sells before it is listed) and a partial guard against day/date misalignment in the reshape, which sales conservation cannot detect |
| D20 | SNAP flag column is **`snap`**, read from calendar column `snap_<state_id>` of the store's single `state_id` (no hardcoded state) | Pipeline stays correct when `subset.store_id` points at a TX or WI store |
| D21 | Validation **re-reads the written Parquet** and validates it again (full read-back, not schema-only) | Guards what downstream phases actually read; it caught an all-null categorical losing its dtype in Parquet. Costs ~0.5 GB peak memory |
| D22 | The committed validation report holds **deterministic values only**; runtime and peak memory are printed to the console | Re-running `prepare` must not create git diffs |
| D23 | Real-data integration test **runs by default** under `pytest` (marker `integration`), auto-skipped when `data/raw/` is incomplete | The contract on real data is checked on every full test run without breaking CI or fresh clones |
| D24 | Two dependency files: **`requirements.txt`** = direct deps with exact pins (edited by hand); **`requirements-lock.txt`** = full `pip freeze` of a clean venv (incl. transitive) | Readable intent plus exact reproducibility; verified by a fresh clone + clean venv run on 2026-12-02 |

Phase 2 (EDA & demand segmentation) — 2026-12-02.

| ID | Decision | Rationale |
|---|---|---|
| D25 | Commit ~10 selected PNG figures to `reports/figures/phase2_*.png` (`.gitignore` admits only that pattern) | The report must render on GitHub without running anything |
| D26 | Commit `notebooks/02_eda.ipynb` **with outputs**, kept lean: logic in `src/dfio/analysis/`, figures linked as images (not embedded), executed with `--ExecutePreprocessor.record_timing=False` | Readable narrative, small diffs, byte-identical reruns |
| D27 | Suspected stockouts are **flagged only** (`stockout_runs.parquet`); sales are never modified. Treatment decided in Phase 3 | Detection from sales alone is uncertain; keep raw data and the decision separate |
| D28 | Syntetos–Boylan cut-offs **ADI = 1.32, CV² = 0.49**, measured from each item's **first non-zero sale** | Standard cut-offs; pre-launch and pre-first-sale zeros are not demand |
| D29 | **matplotlib** for static report figures; plotly reserved for the app | Deterministic PNGs for the repo; interactivity belongs in Phase 9 |
| D30 | Closure days are **data-driven**: store-day total < 5 % of the median store-day total. Stored as `data/processed/closure_days.parquet`; the Phase 1 table is not modified | Found exactly the 5 Christmas days (total 0); next-lowest day is ~50 % of median, so the rule separates cleanly |
| D31 | SBC at **two resolutions**: daily (baseline selection, evaluation slices; closure days excluded) and **weekly** on full Walmart weeks, starting at the first full week after first sale, final 2-day week dropped (safety-stock distribution). ADI is count-based (periods / non-zero periods) | The R = 7 policy cares about weekly demand; partial weeks would bias weekly totals down |
| D32 | Class **"insufficient"** when < 10 non-zero periods or a window < 56 days (daily) / < 8 weeks (weekly); kept as a safeguard | CV² is unreliable with few observations; 0 items are affected in CA_1 |
| D33 | CV² uses the **population variance (ddof = 0)** of non-zero sizes; undefined (null) with < 2 non-zero periods | Matches the usual SBC definition; a single size has no dispersion |
| D34 | Stockout detector: zero runs after first sale on open days (closures neither split nor lengthen a run); **empirical p0** from the 91 open days before the run (Laplace-smoothed, ≥ 28 days of history); flag when **p0^k < α = 1e-4** | Empirical p0 respects over-dispersion (Poisson over-flags lumpy items). With ~674k tested runs, α = 1e-4 implies ≤ ~67 false runs under independence (< 1 % of flags); Bonferroni (~7e-8) would remove almost all power. α sensitivity (1e-3/1e-5) is reported |
| D35 | Flagged runs **≤ 28 days = stockout**, **> 28 days = dormant** (likely off-shelf, seasonal or delisted) | A weekly-replenished store is unlikely to be out of stock > 4 weeks; most flagged days are in runs > 56 days |
| D36 | **ABC on revenue (price × units) of the last 52 full weeks**, cuts 80 % / 95 % cumulative; the item crossing a cut takes the higher class; ties by item id | Reflects the current assortment; late launches are not penalised |
| D37 | Event/SNAP effects estimated per category by OLS on log units with weekday and year-month fixed effects, event-type and 3-day pre-event dummies, **Newey–West HAC SE with 14 lags** (`configs/segment.yaml`) | Uplift with uncertainty instead of raw comparisons; residuals are autocorrelated |
| D38 | Sales response to price changes measured against a **4-week pre-change baseline**, relative to no-change weeks | A week-over-week comparison is inflated by regression to the mean (changes often follow zero-sales weeks) |
| D39 | Report a **dormant-days sensitivity** of the SBC classes (daily and weekly) but keep the primary classification on all days from first sale | Makes the dependence on off-shelf periods visible before Phase 3 decides on masking |
| D40 | New pinned dependencies: duckdb, matplotlib, statsmodels (runtime); ipykernel, nbconvert, nbformat (notebooks). Lock file regenerated from a clean venv | SQL on Parquet (D11), figures (D29), HAC regressions (and ETS in Phase 3), reproducible notebook execution |

Phase 2 closure — 2026-12-02.

| ID | Decision | Rationale |
|---|---|---|
| D41 | **Dormant-day masking is part of the Phase 3 masking decision from the start**, alongside pre-launch rows, closure days and suspected stockouts | Dormant runs cover ~12 % of active open days and change the weekly class of 636 items; they behave like pre-launch zeros |
| D42 | **No Pillow upgrade** in the shared development env. Committed PNGs are pixel-identical across environments; their bytes depend on the Pillow version (documented in README) | Avoid changing the shared env for byte-level reproducibility of images whose content is already identical |
| D43 | **No automated notebook test**; the notebook is verified by the documented `nbconvert` command (fresh kernel, no timing metadata) | Executing it writes into `reports/figures/`; the logic it calls is already unit- and integration-tested in `src/` |
| D44 | The SNAP effect is reported with an explicit **attribution assumption**: ~8 pp of the FOODS uplift is SNAP if the early-month payday effect is similar across categories | Month fixed effects cannot separate SNAP from paydays; the assumption is stated rather than hidden |
