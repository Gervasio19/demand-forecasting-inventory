# Phase 2 — EDA & demand segmentation (store CA_1)

Scope: 3,049 items × 1,941 days (2011-01-29 → 2016-05-22), Phase 1 table `data/interim/ca1_sales_long.parquet`
(unchanged). Reproduce: `python -m dfio segment` (tables) and
`jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/02_eda.ipynb`
(tables + figures).
Logic: `src/dfio/analysis/`. Parameters: `configs/segment.yaml`. Decisions: D25–D40 in
[`docs/decision_log.md`](../docs/decision_log.md).

All effects below are **associations** estimated from observational sales data, not causal effects.

> **The holdout is included here (note added 2026-12-24, D184).** This analysis and the ABC and demand-class labels use all 1,941 days, including
> the 28 holdout days d_1914–d_1941. The ABC labels later entered some pass/fail checks ([list](phase7_simulation.md#where-labels-from-the-full-history-enter-a-rule)).
> Any label used for a decision from now on must be rebuilt from data available at that time.

## Key findings

| # | Finding | Implication |
|---|---|---|
| 1 | Weekday pattern is strong and multiplicative: weekend peak +25–34 % vs the average day (HOBBIES Sunday only +11 %), Tue–Thu −10 to −20 %; HOBBIES peaks Saturday, the others Sunday | **Phase 3/5:** seasonal-naive baseline with a 7-day season; weekday × category features |
| 2 | Trend differs by category: HOBBIES +49 % and HOUSEHOLD +59 % (2012 → 2015 weekly mean), FOODS flat with level shifts | **Phase 3:** rolling-origin backtest with origins in several years; **Phase 5:** recent-level features |
| 3 | SNAP days: FOODS **+11.9 %** (95 % CI 10.7–13.1), HOBBIES +3.7 %, HOUSEHOLD +4.7 %. SNAP buys only food, so **~8 pp** of the FOODS uplift is attributable to SNAP if the early-month payday effect is similar across categories | **Phase 5:** `snap` feature interacted with category |
| 4 | Event types are mostly neutral or **negative** (Cultural −10 to −15 %); the 3 days *before* an event are +2–5 % | **Phase 5:** event name/type plus pre-event lead features, not one "event" flag |
| 5 | The store is closed every Dec 25 (5 days, total sales 0); no other closure | **Phase 3/5/7:** predict 0 by rule; drop from training, metrics and σ; simulator treats it as a non-selling day |
| 6 | At daily resolution 90 % of items are intermittent or lumpy; at weekly resolution 61 % are smooth | **Phase 3:** Croston/SBA/TSB baselines, zero-safe metrics; **Phase 6:** weekly class picks the safety-stock distribution |
| 7 | Aggregation removes noise: median CV 1.51 (item) → 0.20 (store), zero share 58 % → 0 % | **Phase 5:** a global model pooling SKUs; store/category accuracy says nothing about SKU accuracy |
| 8 | Revenue is only moderately concentrated: class A = 41 % of items (80 % of 52-week revenue), C = 28.5 % of items (5 %) | **Phase 6/8:** service targets by ABC class; the long tail cannot be ignored in the budget |
| 9 | Suspected stockouts cover **1.1–2.5 %** of active open days across α = 1e-5…1e-3 (1.6 % at α = 1e-4; FOODS 2.0 %); **dormant** zero runs (> 28 days) cover **12.2 %**, robust to α (11.7–12.7 %) | **Phase 3:** decide masking of dormant days in targets/metrics; stockout flag is not a model feature |
| 10 | Excluding dormant days changes the class of 193 items (daily) and **636 items (weekly)** | **Phase 3/6:** class labels are sensitive to off-shelf periods; re-derive after the Phase 3 masking decision |
| 11 | HOBBIES and HOUSEHOLD have more zeros than FOODS (median zero share 73 % / 65 % vs 49 % on active days): clearly more, not "far" more | **Phase 5/6:** category matters, but the SBC class is the better sparsity descriptor |
| 12 | Prices change rarely (median item: 0.2–0.5 changes/year) and by small steps (median ±6–8 %); FOODS shows the expected response (cuts > 10 %: +31 % vs no-change weeks), HOBBIES/HOUSEHOLD are noisy | **Phase 5:** relative-price features; **Phase 6:** price is piecewise constant |
| 13 | One-day spikes ≥ 10× the item mean: 672 days (FOODS 372, HOBBIES 275, HOUSEHOLD 25) | **Phase 5:** quantile/robust losses; no clipping of history |
| 14 | First sale follows the first priced week by 1 day (median), 6 days (p99); one item 285 days | **Phase 3:** RMSSE scale and SBC windows start at first sale (done: `first_sale_date`) |

## 1. Trend, yearly seasonality, day of week

![weekly trend](figures/phase2_01_weekly_trend.png)

| category | 2012 weekly mean | 2015 weekly mean | growth |
|---|---|---|---|
| FOODS | 20,104 | 20,235 | +0.7 % |
| HOBBIES | 2,543 | 3,783 | +48.7 % |
| HOUSEHOLD | 4,275 | 6,799 | +59.0 % |

![day of week](figures/phase2_02_dow_profile.png)

| index (1 = average day) | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|
| FOODS | 0.96 | 0.85 | 0.82 | 0.83 | 1.00 | 1.25 | 1.29 |
| HOBBIES | 0.94 | 0.90 | 0.89 | 0.89 | 1.03 | 1.25 | 1.11 |
| HOUSEHOLD | 0.97 | 0.83 | 0.80 | 0.81 | 0.97 | 1.28 | 1.34 |

![yearly](figures/phase2_03_yearly_profile.png)

The detrended week-of-year index is noisy (about 5 observations per week) but shows a summer high
(weeks 22–36, up to +10–15 %) and a pre-Christmas low (weeks 47–51).

**Implication for Phase 3 / 5:** weekday is the dominant seasonality → seasonal-naive (7-day) baseline
and weekday × category features. Model the yearly pattern smoothly (Fourier terms or a few seasonal
features), not with 52 free dummies. Backtest origins should span years with different trends.

## 2. Event and SNAP effects

Model per category: `log(units) ~ weekday + year-month FE + snap + event types + pre_event`, OLS with
Newey–West (HAC) standard errors, **max lags = 14** (`configs/segment.yaml: uplift.hac_maxlags`);
`pre_event` = the 3 days before an event that are not events themselves; closure days excluded.

![uplift](figures/phase2_04_uplift.png)

| term (days) | FOODS | HOBBIES | HOUSEHOLD |
|---|---|---|---|
| SNAP (640) | **+11.9 %** [10.7, 13.1] | +3.7 % [1.3, 6.1] | +4.7 % [3.5, 6.0] |
| Cultural (40) | −10.2 % [−12.5, −7.8] | −10.4 % [−15.0, −5.6] | −15.1 % [−18.1, −11.9] |
| National (46) | +3.9 % [−1.3, 9.5] | −14.3 % [−23.7, −3.7] | −0.2 % [−7.9, 8.1] |
| Religious (55) | +1.5 % [−0.8, 3.9] | +0.6 % [−4.2, 5.7] | +0.6 % [−2.1, 3.3] |
| Sporting (16) | −3.4 % [−7.7, 1.1] | −10.0 % [−18.2, −1.0] | −7.9 % [−15.1, −0.2] |
| pre-event (407) | +4.6 % [2.9, 6.4] | +2.6 % [−0.1, 5.3] | +2.3 % [0.8, 3.8] |

**SNAP vs payday.** SNAP days are always the 1st–10th of the month, so the year-month fixed effects
cannot separate SNAP from an early-month payday effect: the SNAP coefficient captures both. The
category contrast separates them under one assumption. SNAP benefits can only buy **food**, so in
HOBBIES and HOUSEHOLD the coefficient (+3.7 %, +4.7 %; ~+4 % on average) is essentially the payday
effect. **If the payday effect is similar across categories**, the FOODS excess over the others,
11.9 % − ~4 % ≈ **8 percentage points**, is attributable to SNAP itself. The assumption is untestable
with sales data alone (paydays might lift food more than non-food), so 8 pp is an estimate, not a
measurement.

**Implication for Phase 5:** `snap` × category feature; event features by name or type with pre-event
leads; expect events to lower as often as raise demand.

## 3. Heterogeneity: ABC and departments

![pareto](figures/phase2_05_pareto.png)

| ABC (last 52 full weeks) | items | revenue share |
|---|---|---|
| A | 1,248 (41 %) | 80 % |
| B | 932 (31 %) | 15 % |
| C | 869 (28.5 %) | 5 % |

| dept | items | revenue share | median mean daily units | median zero share |
|---|---|---|---|---|
| FOODS_1 | 216 | 5.4 % | 0.94 | 53 % |
| FOODS_2 | 398 | 12.9 % | 0.78 | 59 % |
| FOODS_3 | 823 | 36.3 % | 1.42 | 43 % |
| HOBBIES_1 | 416 | 16.0 % | 0.63 | 61 % |
| HOBBIES_2 | 149 | 0.6 % | 0.18 | 86 % |
| HOUSEHOLD_1 | 532 | 21.3 % | 0.94 | 49 % |
| HOUSEHOLD_2 | 515 | 7.5 % | 0.32 | 76 % |

**Implication for Phase 6 / 8:** concentration is weaker than the classic 20/80, so ABC-differentiated
service levels matter for the budget allocation; `dept_id` is a strong feature and an evaluation slice
(HOBBIES_2 is almost all zeros).

## 4. Demand classification (Syntetos–Boylan)

Cut-offs ADI 1.32, CV² 0.49 (D28); window from first sale; daily excludes closure days; weekly uses
full Walmart weeks from the first full week after first sale, final 2-day week dropped (D31); CV² with
ddof = 0 (D33). No item is "insufficient" under the rule in D32.

![SBC map](figures/phase2_06_sbc_scatter.png)
![class shares](figures/phase2_07_class_shares.png)

| items | smooth | erratic | intermittent | lumpy |
|---|---|---|---|---|
| daily | 236 (7.7 %) | 78 (2.6 %) | 2,193 (71.9 %) | 542 (17.8 %) |
| weekly | 1,846 (60.5 %) | 127 (4.2 %) | 900 (29.5 %) | 176 (5.8 %) |

| share of category | daily smooth | daily intermittent | daily lumpy | weekly smooth | weekly intermittent |
|---|---|---|---|---|---|
| FOODS | 10.7 % | 58.3 % | 27.0 % | 64.6 % | 24.6 % |
| HOBBIES | 1.1 % | 79.3 % | 18.1 % | 49.9 % | 35.6 % |
| HOUSEHOLD | 7.3 % | 86.6 % | 5.0 % | 60.6 % | 33.0 % |

Phase 1 hypothesis (HOBBIES/HOUSEHOLD have far more zeros than FOODS): **partly confirmed** — median
zero share on active days 73 % (HOBBIES) and 65 % (HOUSEHOLD) vs 49 % (FOODS); median daily ADI 3.66 /
2.85 / 1.97. FOODS has the most *lumpy* items (large, variable sizes), HOUSEHOLD the most *intermittent*.

![aggregation](figures/phase2_08_aggregation.png)

| level (last 364 open days) | series | median CV | median zero share |
|---|---|---|---|
| item | 3,039 | 1.51 | 58 % |
| dept | 7 | 0.23 | 0 % |
| category | 3 | 0.21 | 0 % |
| store | 1 | 0.20 | 0 % |

**Implication for Phase 3 / 5 / 6:** include Croston/SBA/TSB and zero-aware metrics (RMSSE, pinball;
no MAPE) at daily resolution; use the **weekly** class to choose the demand distribution for the R = 7
safety stock; a global model is justified by the aggregation effect.

## 5. Suspected stockouts (flag only, D27)

Detector (D34/D35): zero runs after first sale on open days; `p0` from the previous 91 open days
(Laplace-smoothed, ≥ 28 days of history); flag when `p0^k < α`, α = 1e-4; flagged runs > 28 days are
**dormant**. Stored as `data/processed/stockout_runs.parquet`, one row per run.

Stockout and dormant days as a share of **active open days**:

| category | active open days | stockout days | stockout rate | dormant days | dormant rate |
|---|---|---|---|---|---|
| FOODS | 2,254,276 | 46,171 | **2.0 %** | 319,784 | 14.2 % |
| HOBBIES | 886,408 | 8,480 | **1.0 %** | 74,262 | 8.4 % |
| HOUSEHOLD | 1,634,941 | 20,022 | **1.2 %** | 186,289 | 11.4 % |
| all | 4,775,625 | 74,673 | **1.6 %** | 580,335 | 12.2 % |

α sensitivity (674,058 runs tested; expected false runs = α × tests under independence):

| α | flagged runs | stockout runs | stockout days | dormant days | stockout-day rate | expected false runs |
|---|---|---|---|---|---|---|
| 1e-3 | 16,679 | 10,607 | 119,998 | 606,182 | 2.5 % | 674 |
| **1e-4** | 11,352 | 5,786 | 74,673 | 580,335 | **1.6 %** | 67 |
| 1e-5 | 8,911 | 3,683 | 51,487 | 560,155 | 1.1 % | 7 |

**The stockout-day rate is a range, not a point: 1.1–2.5 % of active open days** across α = 1e-5…1e-3
(1.6 % at the chosen α = 1e-4). Stockout days fall by about a third per 10× stricter α (−38 % from
1e-3 to 1e-4, −31 % from 1e-4 to 1e-5; ×2.3 across the range). **Dormant days are robust to α**
(560k–606k, i.e. 11.7–12.7 % of active open days, within ±5 % of the α = 1e-4 value): long gaps are
flagged at any α; short runs are the uncertain part. The independence assumption understates long zero runs, so
the detector leans towards over-flagging; slow movers are almost never flagged (low power).

![examples](figures/phase2_09_stockout_examples.png)

**These three series are invented** and run through the real detector (D215: no sales of real items are
published). They show the patterns found in the data: a fast item with a dormant gap and a stockout, a
medium item with a short stockout and a long gap, and a stockout in an intermittent series.

**Dormant-days sensitivity** (primary classification unchanged; dormant days dropped from the daily
window, weeks containing a dormant day dropped from the weekly window):

| category | items | items with dormant runs | class changes (daily) | class changes (weekly) |
|---|---|---|---|---|
| FOODS | 1,437 | 1,120 | 152 | 374 |
| HOBBIES | 565 | 370 | 14 | 59 |
| HOUSEHOLD | 1,047 | 727 | 27 | 203 |
| all | 3,049 | 2,217 | **193** | **636** |

Daily changes go only one way: intermittent → smooth (121) and lumpy → erratic (72), i.e. dormant
zeros inflate ADI exactly as pre-launch zeros did.

**Implication for Phase 3:** decide whether dormant days are masked (like pre-launch rows) from
training targets, metrics and σ estimates; if masked, re-derive the classes. The stockout flag uses the
whole run (future information) — never a model feature as is; a causal "zero days so far" feature is
the safe alternative.

## 6. Anomalies

- **Christmas closure**: 2011–2015 Dec 25, store total 0 (`closure_days.parquet`). Next-lowest days
  (Thanksgiving) are ~50 % of the median, so the 5 % rule separates cleanly.
- **0.01 price**: one item has a single week at 0.01, a 99.6 % cut, likely a data error; cap or ignore it in
  price features.
- **Spikes** (≥ 10× item mean and ≥ 20 units): 672 days; the largest is more than 200 times the
  mean of its item. Rare bulk purchases; keep them, use robust/quantile losses.
- **First priced week → first sale**: median 1 day, p99 6 days, max 285 days → windows start at first sale.

**Implication for Phase 3 / 5 / 7:** closure handling by rule; no outlier clipping; price features
robust to the 0.01 week.

## 7. Price dynamics

![price response](figures/phase2_10_price_response.png)

| category | items with ≥ 1 change | median changes / item / year | median abs change | share decreases | share temporary (≤ 4 weeks) |
|---|---|---|---|---|---|
| FOODS | 78 % | 0.46 | 7.6 % | 38 % | 6 % |
| HOBBIES | 67 % | 0.28 | 7.4 % | 38 % | 6 % |
| HOUSEHOLD | 65 % | 0.20 | 6.1 % | 50 % | 7 % |

Response = log(1 + units) − log(1 + mean units of the 4 previous weeks), minus the same quantity in
no-change weeks. FOODS: cut > 10 % +31 %, cut ≤ 10 % +19 %, rise ≤ 10 % +6 %, rise > 10 % −2 %.
HOBBIES/HOUSEHOLD: +7 to +20 % in every bucket, no gradient, small n (62–366 weeks).
*Method note:* a week-over-week comparison showed sales "rising" after both cuts and rises, because
price changes often follow a zero-sales week (29 % vs 21 % for unchanged weeks) — regression to the
mean. The 4-week baseline removes most of that artefact.

**Implication for Phase 5 / 6:** price is a sparse, mostly permanent signal; use relative price
(price / item's recent average) and keep it for FOODS-heavy models; promotions are not a major driver
in this data.

## Open issues

1. **Dormant days** (12 % of active days) — mask or keep in Phase 3 targets/metrics; the weekly class of
   636 items depends on it.
2. **Stockout treatment** (D27) — flags are descriptive; Phase 3 decides between ignoring, masking in
   metrics, or demand un-censoring.
3. The detector assumes independent days; autocorrelation makes it over-flag. No ground truth exists to
   calibrate α.
4. SNAP vs early-month payday cannot be separated with sales data alone.
5. Yearly seasonality rests on ~5 cycles; Phase 5 should prefer smooth yearly terms.
