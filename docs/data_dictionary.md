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
| `item_id` | category | Product, e.g. `FOODS_3_090` | no nulls |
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

The first-sale date is **not** a column yet; it will be derived in Phase 3 where the RMSSE scale needs it.

### Zero sales while active

55.2% of active rows have zero sales. Some of these may be **stockouts** (censored demand): M5 has
no inventory data, so true zero demand and stockouts cannot be told apart.

### Other observations for Phase 2 (EDA)

- Minimum price is 0.01 (7 rows, one item: `HOUSEHOLD_1_443`): valid under the contract (> 0) but suspicious.
- `float32` prices carry ~7 significant digits (e.g. 4.98 → 4.9800000191): compare with a tolerance.
