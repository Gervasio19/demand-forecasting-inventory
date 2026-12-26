# Data Dictionary

Scope: store **CA_1**, all 3 categories, 3,049 items × 1,941 days (2011-01-29 → 2016-05-22).
Produced by `python -m dfio prepare` (`src/dfio/data/`); the contract is enforced in
`src/dfio/data/validate.py` and summarised in [`reports/phase1_data_validation.md`](../reports/phase1_data_validation.md).

## 1. Raw inputs (`data/raw/`, never committed — see [data_acquisition.md](data_acquisition.md))

### `sales_train_evaluation.csv` — daily unit sales, wide

30,490 rows (10 stores × 3,049 items); only CA_1 rows are kept (filtered while reading, in chunks).

| Column | Loaded dtype | Meaning | Allowed values / nulls |
|---|---|---|---|
| `id` | category | Series id `<item_id>_<store_id>_evaluation` | unique, no nulls |
| `item_id` | category | Product: department and a three-digit number | no nulls |
| `dept_id` | category | Department (7), e.g. `FOODS_3` | no nulls |
| `cat_id` | category | Category | `FOODS`, `HOBBIES`, `HOUSEHOLD` |
| `store_id` | category | Store | `CA_1` after filtering |
| `state_id` | category | State | exactly one value (`CA`); selects the calendar SNAP column, not carried to the output |
| `d_1` … `d_1941` | int16 | Units sold that day | integer ≥ 0, no nulls; columns must be exactly `d_1..d_1941` in **numeric** order |

### `calendar.csv` — day index → date

1,969 rows in the file; only `d_1 … d_1941` are kept (the last 28 days are the Kaggle test horizon).

| Column | Loaded dtype | Meaning | Allowed values / nulls |
|---|---|---|---|
| `date` | datetime64[ns] | Calendar date | unique; `d_1` = 2011-01-29; continuous 1-day steps |
| `wm_yr_wk` | int16 | Walmart week `1YYWW` (weeks start on **Saturday**) | 11101 … 11617; the last week has only 2 days in the horizon |
| `d` | string | Day key joining to the sales columns | exactly `d_1 … d_1941` in date order |
| `event_name_1/2` | category | Named event (e.g. `SuperBowl`) | mostly null; both columns share one category set |
| `event_type_1/2` | category | Event type | `Cultural`, `National`, `Religious`, `Sporting`, or null |
| `snap_<state>` | int8 → loaded as `snap` | SNAP purchases allowed in that state (`snap_CA`, `snap_TX`, `snap_WI`) | 0 / 1; only the column of the store's `state_id` is loaded (CA for CA_1) |
| `weekday`, `wday`, `month`, `year`, other `snap_*` | — | not loaded (derivable, or other states) | — |

### `sell_prices.csv` — weekly prices

~6.8M rows; filtered to CA_1 and to the weeks in the horizon (the file extends to week 11621).

| Column | Loaded dtype | Meaning | Allowed values / nulls |
|---|---|---|---|
| `store_id` | category | Store | `CA_1` after filtering |
| `item_id` | category | Product | no nulls |
| `wm_yr_wk` | int16 | Walmart week | — |
| `sell_price` | float32 | Average shelf price that week (USD) | > 0, no nulls |

Key: (`store_id`, `item_id`, `wm_yr_wk`) is unique. **No row = the item was not on sale that week** (not price 0).

## 2. Output: `data/interim/ca1_sales_long.parquet`

One row per (item, day): **5,918,109 rows**, sorted by (`id`, `date`), Parquet with zstd compression,
~17 MB on disk, ~176 MB in memory. Not committed (generated).

| Column | dtype | Meaning | Allowed values / nulls |
|---|---|---|---|
| `id` | category | Series id | 3,049 values, no nulls |
| `item_id` | category | Product | 3,049 values, no nulls |
| `dept_id` | category | Department | no nulls |
| `cat_id` | category | Category | `FOODS`, `HOBBIES`, `HOUSEHOLD` |
| `store_id` | category | Store | `CA_1` only |
| `d` | category (**ordered**) | M5 day key | categories `d_1 < d_2 < … < d_1941` (numeric order, so sorting by `d` is chronological) |
| `date` | datetime64[ns] | Calendar date | 2011-01-29 … 2016-05-22; every item has every date exactly once |
| `wm_yr_wk` | int16 | Walmart week | no nulls |
| `sales` | int16 | Units sold | integer ≥ 0 (max 648 in CA_1) |
| `sell_price` | float32 | Weekly shelf price | > 0 where present; **null only where `is_active == False`** |
| `is_active` | bool | Item is on sale: True from its first week with a price onward | no nulls |
| `event_name_1`, `event_name_2` | category | Named events | mostly null (158 event days, 4 with a second event) |
| `event_type_1`, `event_type_2` | category | Event types | `Cultural`, `National`, `Religious`, `Sporting`, or null |
| `snap` | bool | SNAP day in the store's state (`snap_<state_id>` from the calendar; CA for CA_1) | no nulls (10 days per month in CA) |

Table-level rules: (`item_id`, `date`) unique; total `sales` equals the CA_1 total in the wide file
(7,832,248 units).

## 3. Semantics and caveats

### Missing price vs price 0

A missing `sell_price` means the item was not listed that week, so `sales = 0` on those days is a
structural zero, not zero demand. These rows are kept (rectangular panel) and flagged
`is_active = False` (decision D18). In CA_1, 1,845 of 3,049 items launch after the first day and
19.1% of rows are inactive. There are **no** missing prices after launch in CA_1; if one appears,
`prepare` fails with `DataContractError` rather than filling it.

### `is_active` (price-based) vs first sale (sales-based)

`is_active` starts at the **first week with a price**. The M5 RMSSE scale (and other "since launch"
logic) starts at the **first non-zero sale**, which can be later:

- Because prices are weekly and launches fall within a week, first sale is typically 0–6 days after
  the start of the first priced week (median 1 day); one item waits 285 days.
- 6,703 rows are active but before the item's first sale.

The first-sale date is now available per item as `first_sale_date` in `item_segments.parquet` (Phase 2).

### Zero sales while active

55.2% of active rows have zero sales. Some of these may be **stockouts** (censored demand): M5 has
no inventory data, so true zero demand and stockouts cannot be told apart. Phase 2 flags suspected
stockout and dormant runs (section 4) without modifying sales.

### Other observations for Phase 2 (EDA)

- Minimum price is 0.01 (7 rows, one item): valid under the contract (> 0) but suspicious.
- `float32` prices carry ~7 significant digits (e.g. 4.98 → 4.9800000191): compare with a tolerance.

## 4. Phase 2 outputs (`data/processed/`, generated by `python -m dfio segment`, not committed)

All three are derived from the Phase 1 table, which is never modified. Contracts: pandera schemas in
`src/dfio/analysis/{segments,stockouts,closures}.py`. Parameters: `configs/segment.yaml`.

### Windows used by the segment columns (they differ on purpose)

| Window | Definition | Used by |
|---|---|---|
| **active open days** | `is_active == True` (from the first priced week) and not a closure day | `mean_daily_sales`, `zero_share`, stockout/dormant **rates** |
| **daily SBC window** | from the first non-zero sale to the end, closure days excluded | `window_days`, `n_nonzero`, `adi`, `cv2`, `demand_class` |
| **weekly SBC window** | full Walmart weeks starting with the first full week after first sale; final partial week dropped | `window_weeks`, `n_nonzero_weeks`, `adi_weekly`, `cv2_weekly`, `demand_class_weekly` |
| **ABC window** | last 52 full Walmart weeks | `revenue_52w`, `revenue_share`, `abc_class` |
| **whole history** | all 1,941 days | `total_sales` |

**These windows include the holdout (d_1914–d_1941).** Use the labels only for report slices; a label used for a decision must be rebuilt from data available at that time (D184).

So `zero_share` (active-day window, starts at the first **priced** day) is **not** `1 − 1/adi`
(daily SBC window, starts at the first **sale**): the days between first price and first sale count as
zeros in `zero_share` but not in `adi`.

### `item_segments.parquet` — one row per item (3,049)

| Column | dtype | Meaning | Allowed values / nulls |
|---|---|---|---|
| `item_id`, `dept_id`, `cat_id` | category | Item and hierarchy | `item_id` unique |
| `first_price_date` | datetime64[ns] | First day with a sell price (`is_active` starts) | no nulls |
| `first_sale_date` | datetime64[ns] | First day with sales > 0 | ≥ `first_price_date`; null only if never sold (none in CA_1) |
| `days_price_to_first_sale` | Int16 | `first_sale_date − first_price_date` in days | ≥ 0 |
| `total_sales` | int32 | Units over the whole history | ≥ 0 |
| `mean_daily_sales` | float32 | Mean units per active open day | ≥ 0 |
| `zero_share` | float32 | Share of active open days with zero sales | 0–1 |
| `revenue_52w` | float64 | Σ price × units over the last 52 full weeks (USD) | ≥ 0 |
| `revenue_share` | float64 | `revenue_52w` / store total | 0–1, sums to 1 |
| `abc_class` | category | A (top 80 % cumulative revenue), B (next 15 %), C (rest or zero revenue) | A / B / C |
| `window_days` | int16 | Days in the daily SBC window | ≥ 0 |
| `n_nonzero` | int16 | Days with sales > 0 in that window | ≥ 0 |
| `adi` | float32 | `window_days / n_nonzero` | ≥ 1; null if never sold |
| `cv2` | float32 | (std / mean)² of non-zero daily sizes, ddof = 0 | ≥ 0; null only if `n_nonzero < 2` |
| `demand_class` | category | Daily SBC class (cut-offs 1.32 / 0.49; at a cut-off → higher side) | smooth / erratic / intermittent / lumpy / insufficient |
| `window_weeks`, `n_nonzero_weeks` | int16 | Weekly window length and non-zero weeks | ≥ 0 |
| `adi_weekly`, `cv2_weekly` | float32 | As above on weekly totals | as above |
| `demand_class_weekly` | category | Weekly SBC class | as `demand_class` |
| `n_suspected_stockout_days` | int32 | Open days inside flagged **stockout** runs | ≥ 0 |
| `n_stockout_runs` | int32 | Number of flagged stockout runs | ≥ 0 |
| `n_dormant_days` | int32 | Open days inside flagged **dormant** runs | ≥ 0 |

### `stockout_runs.parquet` — one row per flagged zero run (11,352 at α = 1e-4)

| Column | dtype | Meaning | Allowed values / nulls |
|---|---|---|---|
| `item_id` | category | Item | (`item_id`, `start_date`) unique |
| `run_type` | category | `stockout` if `length_days ≤ 28`, else `dormant` | stockout / dormant |
| `start_date`, `end_date` | datetime64[ns] | First and last zero day of the run (inclusive) | `end_date ≥ start_date` |
| `length_days` | int16 | Zero days in the run, **closure days not counted** | ≥ 1 |
| `p0` | float32 | Zero-day share in the 91 open days before the run (Laplace-smoothed) | (0, 1) |
| `log10_p` | float32 | `length_days × log10(p0)` — evidence; more negative = stronger | < log10(α) |
| `is_open_ended` | bool | Run reaches the last day of data (right-censored) | — |

Expanding runs to days: an interval join on (`item_id`, `start_date ≤ date ≤ end_date`), excluding
closure days. **The flag uses the whole run (future information): do not use it as a model feature.**

### `closure_days.parquet` — one row per closed store-day (5 in CA_1: Dec 25, 2011–2015)

| Column | dtype | Meaning |
|---|---|---|
| `store_id` | category | Store |
| `date` | datetime64[ns] | Closed day |
| `store_sales` | int64 | Store total units that day |
| `ratio_to_median` | float64 | `store_sales` / median store-day total (rule: < 0.05) |

## 5. Phase 3 outputs (`data/processed/backtest/`, generated by `python -m dfio backtest`, not committed)

Rolling-origin backtest of the baselines (D45–D60). Parameters: `configs/backtest.yaml`. The
directory is rebuilt on every run (temporary sibling + swap), so it reflects exactly one complete
run (a `--models` subset run replaces a full one). ~66 MB for 10 models × 13 origins.

Common keys: `origin` = last day the forecaster saw (datetime64, a Sunday); `step` = 1 … 28 days
after the origin; `fit_mask` = `base` (closures, pre-launch and pre-first-sale days masked) or
`causal` (base + dormant runs detected from history ≤ origin, D47). Items enter an origin once they
have sold (D52). Quantile columns `q50, q80, q90, q95, q99` = levels 0.5 … 0.99.

### `forecasts_daily/model=<name>/origin=<YYYY-MM-DD>.parquet` — one row per (fit_mask, item, step)

| Column | dtype | Meaning |
|---|---|---|
| `fit_mask` | category | `base` / `causal` (ETS: `base` only, D55) |
| `origin` | datetime64[ns] | Forecast origin |
| `item_id` | category | Item |
| `step` | int8 | Days after the origin (1–28) |
| `date` | datetime64[ns] | Forecast day = origin + step |
| `actual` | int16 | Units sold (attached by the harness after forecasting) |
| `mean` | float32 | Point forecast = forecast mean (D49) |
| `q50` … `q99` | float32 | Daily quantiles (NB1 head: integer-valued); non-decreasing in the level |
| `is_closed` | bool | Store closure day: forecast is exactly 0 and the day is excluded from metrics (D51) |
| `dormant_at_origin` | bool | Item dormant at the origin by the causal detector (scenario B excludes the whole item-origin) |
| `dormant_retro` | bool | Day inside a Phase 2 **retrospective** dormant run (scenario C exclusion; uses future data) |
| `stockout_retro` | bool | Day inside a Phase 2 retrospective stockout run (scenario S exclusion) |

### `forecasts_window/model=<name>/origin=<YYYY-MM-DD>.parquet` — one row per (fit_mask, item, window, block)

Blocks are consecutive 7/14/28-day windows starting at origin + 1 (D50): `7d` blocks 1–4, `14d`
blocks 1–2, `28d` block 1. Block 1 is the protection interval R + L for L = 0 / 7 / 21.

| Column | dtype | Meaning |
|---|---|---|
| `fit_mask`, `origin`, `item_id` | — | as above |
| `window` | category | `7d` / `14d` / `28d` |
| `block`, `start_step`, `end_step` | int8 | Block number and its first / last step (inclusive) |
| `n_open_days` | int8 | Open days in the block (6 when it contains Dec 25) |
| `actual` | int32 | Units sold in the block |
| `mean` | float32 | Sum of the daily means of open days |
| `q50` … `q99` | float32 | **Window quantiles computed by the model** (NB1 sum under independence), not sums of daily quantiles |
| `dormant_at_origin`, `dormant_retro`, `stockout_retro` | bool | As above; the retro flags are True if **any** day of the block is flagged |

### `item_origin.parquet` — one row per (origin, item)

| Column | dtype | Meaning |
|---|---|---|
| `origin`, `item_id` | — | Keys |
| `scale_sq`, `scale_abs` | float64 | Mean squared / absolute one-step naive difference over the base-mask history (RMSSE / MASE denominators, D59); NaN with < 2 valid days or a constant history |
| `weight` | float64 | Revenue (units × price) of the 28 days before the origin (WRMSSE weight) |
| `dormant_at_origin` | bool | Causal dormant flag at the origin |
| `n_fit_days` | int32 | Base-mask fit-valid days in the history |

### Scoreboard tables (long format)

| Table | Keys | Values |
|---|---|---|
| `scoreboard.parquet` | `scenario` (A/B/C/S), `resolution` (`daily`, `7d`, `14d`, `28d` = block 1), `slice_dim` (`all`, `cat_id`, `demand_class`, `demand_class_weekly`, `abc_class`), `slice_value`, `model`, `metric` | `value` (float64). Metrics: `n_obs`, `wape`, `bias`, `wql_q50…q99`, `wql_mean`, `cov_lo_q..` = P(y < q), `cov_hi_q..` = P(y ≤ q); daily only: `rmsse_mean/median/p90`, `wrmsse`, `mase_mean`, `n_item_origins`, `n_unscaled` |
| `calibration.parquet` | `scenario`, `resolution`, `slice_dim`, `slice_value`, `model`, `level` | `cov_lower`, `cov_upper`, `n_obs` |
| `per_origin.parquet` | `scenario`, `resolution`, `origin`, `model`, `metric` | `value` (slice `all`) |
| `by_block.parquet` | `scenario`, `window`, `block`, `model`, `metric` | `value` (slice `all`; horizon decay) |
| `exclusions.parquet` | `scenario` | open item-days, excluded item-days and units, their shares, excluded item-origins |

Ratios with a zero denominator are NaN (D53). Scenario rows are absent for models not run with that
scenario's fit mask (ETS in B and C).

## 6. Phase 4 outputs (`data/processed/simulation/`, generated by `python -m dfio simulate`, not committed)

Weekly (R, S) policy simulated day by day (D76–D90). Parameters: `configs/simulation.yaml`. The directory is
rebuilt on every run (temporary sibling + swap); a `--drivers` subset run replaces a full one.

Common keys: `driver` = forecast driver (`ses`, `ses_indep`, `snaive7`, `naive`); `tau` = target level of S
(0.5 and 0.7 are curve-only); `review` = last day the forecaster saw (a Sunday; the order is placed the next
morning and arrives on `review` + 8). **Demand is observed sales (censored). Values are units × `sell_price` [H].**

### `targets.parquet` — one row per (driver, review, item), from the item's entry on

| Column | dtype | Meaning |
|---|---|---|
| `s50` … `s99` | int32 | Order-up-to level S = window quantile of the next 14 days |
| `dormant_at_review` | bool | Causal dormant flag at the review (D47) |
| `window_demand` | int32 | Units sold in `review` + 1 … + 14 (evaluation only) |

### `cycles/driver=<name>.parquet` — one row per (tau, item, review)

The **cycle governed by the review** is the 7 days `review` + 8 … + 14 (D81).

| Column | dtype | Meaning |
|---|---|---|
| `target`, `position_before`, `ordered` | int32 | S, inventory position just before the review, units ordered |
| `window_demand` | int32 | As above |
| `demand`, `served`, `lost` | int32 | Units in the governed cycle; `demand = served + lost` |
| `stockout_days`, `open_days` | int8 | Open days with lost units; open days of the cycle |
| `on_hand_days` | int32 | Σ end-of-day on hand over the 7 days |
| `on_hand_value_days`, `served_value` | float64 | The same, and served units, at the day's shelf price [H] |
| `dormant` | bool | Item dormant at the governing review (D82) |
| `in_kpi`, `in_kpi_sensitivity` | bool | Cycle starts ≥ 8 / ≥ 4 weeks after the item's entry (D80) |

### `daily/driver=<name>.parquet` — daily ledger at the headline τ = 0.95

`item_id`, `date`, `demand`, `receipts`, `orders`, `served`, `lost`, `on_hand` (end of day). Balance: previous
`on_hand` + `receipts` − `served` = `on_hand`; on the item's first day the initial stock S is added.

### KPI tables

| Table | Keys | Values |
|---|---|---|
| `kpis` | `driver`, `slice_dim`, `slice_value`, `tau` | KPIs below, 8-week warm-up |
| `kpis_sensitivity` | `driver`, `tau` | the same with a 4-week warm-up |
| `item_kpis` | `driver`, `tau`, `item_id` | the same per item |
| `dormant` | `driver`, `tau`, `group` | the same for `not_dormant`, `dormant_restart`, `dormant_no_sale`, `dormant_all` |
| `csl_bridge` | `driver`, `tau` | `coverage` + `saved_ip_above_target` + `saved_lost_units_earlier` = `csl` |
| `tradeoff`, `tradeoff_sensitivity` | `reference`, `comparator`, `service`, `tau`, `basis` | stock of both at the comparator's service level, `saving`, `ci_low`, `ci_high`, `share_not_comparable` (resamples outside the reference curve); NaN = not comparable |
| `tradeoff_secondary` | as above | CSL axis, and every other driver as reference |
| `spells` | `driver`, `tau`, `item_id`, `start_review` | dormant spells: `n_reviews`, `left_truncated`, `open_at_end`, `price`, `stock_start`, `position_start`, `ordered_in_spell`, and the first-in-first-out fate `sold_in_spell` + `sold_later` + `still_on_hand` = `stock_start` (D87) |
| `spell_summary` | `driver`, `tau`, `spells` (`all` / `started_in_window` / `already_running`) | totals in units and value (`*_value`) |

KPI columns: `fill_rate` (pooled), `fill_rate_item_mean`, `csl` (all cycles), `csl_demand` (cycles with demand),
`coverage` = P(window demand ≤ S), `stockout_day_share`, `demand_units`, `lost_units`, `avg_on_hand` and
`avg_value` (store total, average per calendar day of the KPI window), `turnover_units` / `turnover_value`
(annualised), `n_orders`, `ordered_units`, `n_cycles`, `n_cycles_demand`, `n_items`, `n_items_no_demand`.

## 7. Phase 5 outputs (`data/processed/phase5/`, not committed)

Global LightGBM forecaster next to the baselines (D95–D109). Phase 3 and 4 outputs are not overwritten.

| Directory | Written by | Content |
|---|---|---|
| `phase5/backtest/` | `python -m dfio backtest --models … --output-dir data/processed/phase5/backtest` | same tables as section 5, with models `lgbm` (primary candidate) and `lgbm_noprice` (ablation without target-day prices); `lgbm_diag_base` is the dormant-item head that D119 did not select, a diagnostic that never enters the criteria. All run with the `base` fit mask only, so they are absent from scenarios B and C |
| `phase5/simulation/` | `python -m dfio simulate --drivers … --output-dir … --backtest-dir …` | same tables as section 6, with drivers `lgbm` and `lgbm_noprice` |
| `phase5/evaluation/` | `python -m dfio evaluate-ml` | the tables below |

| Table | Keys | Values |
|---|---|---|
| `criteria` | `model`, `criterion` (C1, C2a, C2b, C3, C4), `check` | `value`, `threshold`, `passed`: one row per check (D106) |
| `criteria_summary` | `model`, `criterion` | `checks`, `passed_checks`, `passed` (all checks pass) |
| `dormant_calibration` | `model`, `resolution`, `level`, `state` (`dormant` / `not_dormant` at the origin), `abc_class` (`all`, A, B, C) | `n_obs`, `cov_lower` = P(y < q), `cov_upper` = P(y ≤ q), `under` / `over` (2 pp thresholds of D66) |
| `stability` | `driver`, `tau` | `volatility` = Σ abs(S_t − S_{t−1}) / ΣS over the KPI reviews, `share_position_above_target` = share of KPI reviews with inventory position > S |
| `side_effects` | `model`, `source` (`backtest` / `simulation`), `measure` | `value`: effects of the head on dormant items at τ = 0.95 (D120) |
| `importance` | `bucket` (`1-14`, `15-28`), `feature` | `group`, `gain_share` (mean over the 13 origins' models), `mean_abs_shap` (log scale, about 20,000 forecast rows), `shap_share`, `direction` (Spearman correlation of value and SHAP; empty for categoricals), `dormant_shap`, `n_rows`, `n_dormant_rows` |

`data/processed/lgbm_cache/` holds models, out-of-fold means and dormant states under content hashes (D109). It can
be deleted at any time; the next run rebuilds it. `reports/phase5_tuning.json`, `reports/phase5_rehearsal.json` and
`reports/phase5_head_selection.json` are the committed records of the parameter search, the first rehearsal and the head selection.

## 8. Phase 6 outputs (`data/processed/phase6/`, not committed)

Cost-based policies (D127–D150). **All costs are hypothetical [H]**, in USD over the KPI window, from `configs/costs.yaml`.

Policy names: `U95` uniform τ = 0.95; `NV` cost-based τ\*; `NV[<scenario>]` τ\* recomputed for one cost scenario; `RSS` (R,s,S) at the
base K, `RSS[K=…]` at another; `FR98` fill-rate target for lumpy items; `DZ` nothing ordered while dormant; `WO50` / `WO100` lower τ for
dormant items; `SM` smoothed targets.

### `policy/`, written by `python -m dfio optimize`

| File | Keys | Values |
|---|---|---|
| `targets` | `driver`, `policy`, `item_id`, `review` | `target` = S, `reorder` = s (S − 1 for order-up-to policies, −1 = never order), `has_reorder`, `dormant_at_review` |
| `taus` | `driver`, `policy` | `tau`, `tau_dormant` (0 = not stocked). Lumpy items under `FR98` follow the fill-rate rule instead |
| `coverage` | `driver`, `sample` (`backtest_origins` / `weekly_reviews`), `window`, `tau`, `slice_dim`, `slice_value` | `n`, `coverage` = P(y ≤ q), `exceedance_ratio` = (1 − coverage) / (1 − τ), `materially_below` (ratio > 2, only for τ ≥ 0.99) |
| `eoq` | `item_id` | `annual_demand` (forecast), `price`, `eoq_units`, `eoq_days`; reference only |
| `fill_items` | `item_id` | `fill_rate_target`: weekly class lumpy on data up to the first review |
| `settings.json` | | costs, policy and schedule used; `simulate` refuses targets written with other settings |

### `simulation/`, written by `python -m dfio simulate --policy-config`

| Table | Keys | Values |
|---|---|---|
| `policy_kpis` | `driver`, `policy`, `slice_dim`, `slice_value` | the KPI columns of section 6; the four quantities below; `holding`, `stockout`, `ordering`, `total` at base costs; `write_off_50`, `write_off_100` (not in `total`) |
| `comparisons` | `kind`, `scenario`, `driver_a`, `policy_a`, `driver_b`, `policy_b`, `write_off_share` | `cost_a`, `cost_b`, `difference` = a − b, `ci_low`, `ci_high` (paired item bootstrap), `relative` |
| `item_costs` | `driver`, `policy`, `item_id` | units and the four quantities per item |
| `stability` | `driver`, `policy` | `tau`, `volatility`, `share_position_above_target` |
| `daily/driver=…_policy=….parquet` | `item_id`, `date` | daily ledger of `U95` and `NV` |

Cost quantities, free of any cost parameter: `on_hand_value_days` (Σ end-of-day stock × price), `lost_value` (Σ lost units × price),
`order_lines`, `aged_value` (value of units still on hand 91 days after receipt, first in first out, counted once). Slices: `dormant`,
`dormant_outcome` (`restart` / `no_sale` within 14 days), `fill_rate_group` (`targeted` / `other`), and the Phase 2 segments.

## 9. Phase 7 outputs (`data/processed/phase7/`, not committed)

Stress test (D157–D176), written by `python -m dfio stress`. **All scenario values and costs are hypothetical [H]** (`configs/stress.yaml`,
`configs/costs.yaml`). Amounts are USD over the KPI window (308 days) per simulation, averaged over the lead-time seeds.

Common keys: `design` = `random` (one lead time per delivery, 30 seeds), `fixed` (always 7 days) or `department` (one draw per department);
`scenario` = `base` / `up` / `down`; `planner` = `unaware` / `aware`; `policy` = `U95`, `NV`, `RSS`, `RSS+WO50` (selected after seeing Phase 6).

| Table | Keys | Values |
|---|---|---|
| `criteria` | `criterion` (R1, R2), `scenario` | `difference` = cost of `policy_a` − `policy_b`, `ci_low`, `ci_high`, `passed` (interval entirely below 0) |
| `comparisons` | common keys, `policy_a`, `policy_b`, `write_off_share` | `cost_a`, `cost_b`, `difference`, two-way bootstrap interval, `relative`, `seeds_below_zero` of `n_seeds` |
| `aware_unaware` | `scenario`, `policy`, `write_off_share` | aware − unaware: `extra_on_hand_cost` with interval, `extra_transit_cost`, `difference` in total cost with interval; fill rate, CSL and cost of both planners |
| `summary` | common keys, `slice_dim`, `slice_value` | KPIs below. Slices: `all`, category, ABC, weekly class, and `dormant` (state at the review that governs the week) |
| `runs` | common keys, `seed` | the same KPIs for every single simulation |
| `worst` | common keys, `write_off_share`, `ranking` (`own`: the 3 most expensive seeds of the policy; `common`: one set per scenario) | `seeds`, `mean_cost`, `worst_cost`, `worst_fill_rate`, `worst_csl` |
| `coverage` | `scenario`, `window` (14d, 17d, 21d), `tau`, `slice_dim`, `slice_value` | `n_reviews` (windows that end by d_1913), `n`, `coverage`, `exceedance_ratio` = (1 − coverage) / (1 − τ) |
| `weekly` | common keys, `week` (Monday) | store totals: `demand`, `lost`, `on_hand_cost`, `transit_cost` |
| `scenario_demand` | `scenario` | units in the shock window and in all simulated days |
| `targets` | `scenario`, `planner`, `item_id`, `review` | `dormant_at_review`, `target_<policy>` = S, `reorder_<policy>` = s |
| `lead_times` | `seed` | lead time of the order placed after each review day |
| `items/design=…_scenario=…_planner=….parquet` | `seed`, `policy`, `item_id` | the quantities behind every KPI |

KPIs: `fill_rate`; `csl` = share of item-weeks (Monday to Sunday) without a lost unit; `on_hand_cost` = average end-of-day stock at unit cost;
`transit_cost` = average stock ordered but not received, at unit cost, **never charged holding**; `turnover` = cost of goods sold / average stock
on hand, per year; `holding`, `stockout`, `ordering`; `write_off_50` = loss at a 50 % write-off of stock older than 91 days; `total_0` and
`total_50` = total cost without and with it.

## 10. Phase 8 outputs (`data/processed/phase8/allocation/`, not committed)

Budget allocation (D193–D208), written by `python -m dfio allocate`. **Costs, lead times and budgets are hypothetical [H]** (`configs/allocation.yaml`).
Amounts are USD over the KPI window (308 days) per simulation, averaged over 30 lead-time seeds; KPIs as in section 9. ABC and weekly classes use sales up to d_1549 only.

Common keys: `budget` = `60`, `70`, `80`, `90` (% of `full_budget` in `settings.json`) or `none`; `policy` = `UNI`, `PROP`, `ABC`, `CYC`, `CYC-MIN`, `CYC-greedy`
(a deliberately wrong solver, for teaching only). `PROP` and `ABC` without a budget equal `UNI` and are not stored.

| Table | Keys | Values |
|---|---|---|
| `criteria` | `criterion` (A1), `budget` | CYC − UNI at write-off 0 %: `difference`, `ci_low`, `ci_high`; `relative…` = the same as a share of UNI's cost; `passed` (interval below 0); `worth_it_in_practice` (saving of at least 1 %) |
| `comparisons` | `budget`, `policy_a`, `policy_b`, `write_off_share` | every method − UNI, and CYC-greedy − CYC: costs, difference and share with intervals, `seeds_below_zero` |
| `summary` | common keys, `slice_dim`, `slice_value` | KPIs. Slices: `all`, category, ABC, weekly class, dormant |
| `runs` | common keys, `seed` | KPIs of every simulation |
| `trace` | common keys, `seed`, `review` | one weekly order. `budget_usd`; `held` / `used` = on hand + on order at cost before / after ordering; `shadow_price` = USD per week and dollar of budget (cost-based methods only); `implied_tau` = common τ (UNI only); `over` = stock already above the budget, nothing ordered; `floor` = floor applied (CYC-MIN); `n_watched` = non-dormant items with expected weekly demand ≥ 1; `n_zero` = those with no stock and no order; `stuck_value` = stock above the unconstrained target |
| `budget` | common keys | means and extremes of `trace` over the reviews that govern KPI weeks; `used_share`; `floor_lowered_share` = share of reviews with a floor below 95 % |
| `coverage` | `window` (7d–21d), `tau`, slice | as in section 9 |
| `items/budget=….parquet` | `seed`, `policy`, `item_id` | the quantities behind every KPI |

## 11. App files (`artifacts/app/`, not committed; `app/demo_data/`, synthetic, committed)

Written by `python -m dfio build-app-data` (M5, about 28 MB) and `python -m dfio build-demo` (synthetic, about 1 MB) with the same code (D217–D231). Rows of `weeks/`, `sales.npy` and
`dormant.npy` follow the order of `items`. **No file holds sales of the holdout.** Costs, budgets, lead times and stock are hypothetical [H].

| File | Content |
|---|---|
| `manifest.json` | `source` (`M5` or `SYNTHETIC`), `schema`, dates, `reviews`, `budgets` (label → USD, `none` = no limit), `full_budget`, `state_seed`, windows and lead times, `base_costs`, `closed_days`, `files` with `sha256` |
| `items.parquet` | `item_id`, `dept_id`, `cat_id`, `abc_class`, `demand_class` (both from sales up to the first review only) |
| `weeks/<review>.parquet` | `entered`, `new_item`, `dormant` (known at the review), `price`; for windows of 7, 10, 14, 17 and 21 days `mean_`, `d_`, `p_zero_`, `hurdle_` = parameters of the demand distribution; per stock situation `on_hand_`, `on_order_` (units after the receipts of the day, before ordering) and `engine_` (order or opening stock of the simulation, for the equality check) |
| `sales.npy`, `dormant.npy` | daily units (items × days, 16 bit) up to the day before the holdout; packed bits of the dormant flag judged on that last day (the app removes periods that were not yet recognisable on the review day) |
| `scenarios.parquet` | `family` (`budget`, `policy`, `on_time`), `planner`, `budget`, `policy`, `cat_id` and the quantities behind every cost: `on_hand_value_days`, `transit_value_days`, `lost_value`, `order_lines`, `aged_value` (at sell price), `demand`, `served`, `weeks`, `ok_weeks`, `n_days`; mean over the lead-time seeds |
| `stored_costs.parquet` | total cost, fill rate and CSL of the same settings as saved by Phases 6–8, to check the re-costing |
| `comparisons.parquet` | saved differences between policies with 95 % intervals, base costs |
| `models.parquet`, `calibration.parquet` | saved forecast errors and coverage, scenario A |

`app/study_results.json` (committed): results of the pre-registered criteria, the final audit (`audit`: H1, T1, T2, S1–S7) and a few totals of the M5 study, no item-level value.

## 12. Phase 10 outputs (not committed, except the lock file)

| Path | Content |
|---|---|
| `reports/phase10_holdout_lock.json` (committed) | when the holdout was opened, commit, registration commit, hash of code and configuration |
| `data/processed/phase10/holdout/`, `rehearsal/` | `backtest/`, `simulation/`, `policy/`, `policy_simulation/` as in sections 5 to 8, for three reviews; `summary/`: `h1`, `accuracy`, `calibration`, `dormant_calibration`, `dormant_demand`, `stock_saving`, `driver_kpis`, `policy_costs`, `policy_comparisons`, `per_review`. **Holds holdout sales; never read by the app** |
| `data/processed/phase10/reproduction/` | CA_1 computed again, same tables as sections 5 to 10 |
| `data/interim/TX_1/`, `data/processed/TX_1/` | the same tables for store TX_1, model cache included; `known_ahead.parquet` = calendar and prices up to d_1927, without sales. ABC and demand classes use sales up to d_1549 only |
| `data/processed/TX_1/audit/tests.parquet` | one row per registered comparison: `test`, `a`, `b`, `setting`, `difference` (A − B; for T2 the saving), `ci_low`, `ci_high`, `relative…`, `verdict`, `overall` (S5, S7), `too_small_to_matter`; `t2_points` = saving per τ and basis; `s1_cells` = coverage per cell |
