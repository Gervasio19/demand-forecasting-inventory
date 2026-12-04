# Phase 3 — Evaluation harness & baselines (store CA_1)

Scope: 3,049 items, **13 rolling origins** (Sundays 2015-04-26 … 2016-03-27, step 28 days, expanding
window), horizon 28 days, scored days 2015-04-27 … 2016-04-24. The holdout d_1914–d_1941
(2016-04-25 … 2016-05-22) is dropped when the panel is loaded and is **not** scored here.
Reproduce: `python -m dfio backtest --sensitivity` (≈ 8 min; 10 default models in ≈ 6.5 min), figures
with `python -m dfio backtest --figures-only`. Logic: `src/dfio/forecasting/`, `src/dfio/evaluation/`.
Parameters: `configs/backtest.yaml`. Decisions: D45–D62 in [`docs/decision_log.md`](../docs/decision_log.md).

Every model returns a daily **mean** (the point forecast), daily quantiles 0.5/0.8/0.9/0.95/0.99 and
quantiles of 7/14/28-day sums starting at origin + 1. Quantiles come from one shared **NB1 head**
(Var = d · mean, d from the model's own one-step in-sample residuals), so differences between
models are differences in the **mean model**. Window quantiles use the exact sum of NB1 days
**assuming independent days** (D49).

Scenarios (D46): **A** = primary (no dormant masking); **B** = causal dormant mask (training + whole
item-origins dormant at the origin excluded); **C** = retrospective dormant days excluded
(optimistic bound, future information); **S** = A minus retrospective stockout days. Unless stated,
numbers are scenario A, all items, 39,565 item-origins, 1,104,775 open item-days.

## Key findings

| # | Finding | Implication |
|---|---|---|
| 1 | **No single winner across resolutions.** Daily: `ma28_dow` and `ets_ana` tie on wQL (0.455 / 0.454); `ma28_dow` has the best RMSSE (0.698) at **12 of 13 origins**. 14-day protection interval: **`ses`** is best (wQL 0.185 vs 0.192 `tsb`, 0.193 `ets_ana`, 0.205 `ma28_dow`) at **9 of 13 origins** and beats `ma28_dow` at all 13 | **Baselines to beat in Phase 5:** `ma28_dow` at daily resolution and `ses` on 7/14-day sums. A new model must beat both, per segment, not just overall |
| 2 | Weekday structure helps daily accuracy (`ma28_dow` vs `ma28`: wQL 0.455 vs 0.466, RMSSE 0.698 vs 0.706; largest on daily-smooth items, 0.266 vs 0.283) and is irrelevant for weekly sums (0.205 vs 0.204) | **Phase 5:** weekday features matter for daily diagnostics; the inventory decision (weekly sums) is driven by the **level**, so level estimation deserves the effort |
| 3 | **Window quantiles under-cover materially.** At 14 days even the upper coverage bound P(y ≤ q) is below τ for every model: q0.9 → 0.84–0.87, q0.95 → 0.89–0.91; at 28 days 0.79–0.84 (q0.9). In segments the q0.9 shortfall reaches 6.5 pp for `ses` (weekly-erratic items) and 12 pp for `ets_ana` (daily-erratic). Coverage falls with every 7-day block (`ses` q0.9: 0.903 → 0.876). Daily quantiles are calibrated up to q0.95; at q0.99 the NB1 models reach P(y ≤ q) = 0.983–0.985 (≤ 0.7 pp short) | **Must-fix before Phase 6 (D61):** the NB1-independence window head ignores level uncertainty shared by all days. Safety stock built on it would deliver ~85 % instead of 90 % cycle service. Candidate: empirical window-residual head (or level-uncertainty inflation), validated with this harness |
| 4 | **Croston/SBA over-forecast** (bias +11.9 % / +6.4 %; WAPE 0.86 / 0.84 vs 0.76–0.77) and trail TSB in every segment, *including intermittent and lumpy items*, at both resolutions — except HOBBIES, where they edge it by ≤ 0.003 wQL | Croston-type models are not the right default for this store. TSB (which decays during zero runs) is the intermittent-demand baseline to keep |
| 5 | **Retrospective dormant masking would have reversed the ranking.** Under C, Croston's 14-day wQL drops 31 % (0.223 → 0.153) vs 16 % for SES/TSB, and Croston becomes the *best* model (0.153 vs SES 0.155). The causal scenario B keeps SES first (0.163) | Confirms the challenge to the original D41: masking with future information is not just optimistic, it is **biased between models**. Scenario A stays primary; C is reported only as a bound |
| 6 | Causal dormant masking (B) excludes 3,144 item-origins (7.9 % of open item-days) that still carry **1.9 % of actual units** (items that return within the horizon), and bias under B is ~3–4 pp higher than under A (e.g. `ma28` +0.1 % → +4.1 %; training mask and excluded cells combined, see open issue 3) | Masking dormant days in training is not free: it removes real low-demand periods. Do **not** adopt B as primary; a causal "days since last sale" feature (Phase 5) is the better route |
| 7 | Over-dispersion matters: `tsb_poisson` has the same mean as `tsb` but daily wQL 0.489 vs 0.460 and 14-day q0.9 upper bound 0.81 vs 0.85 | Poisson is not an acceptable demand distribution here; Phase 6 needs at least NB-level dispersion |
| 8 | Seasonal naive is a weak benchmark (daily wQL 0.766, RMSSE 0.92; under-covers daily: q0.9 upper bound 0.81): one observation per weekday is too noisy for SKU data. Every other baseline beats it at all 13 origins (daily) | "Beats seasonal naive" is not evidence of skill in this data; report gains against `ma28_dow` / `ses` |
| 9 | Accuracy is stable across origins (daily wQL coefficient of variation 3–4 %); the hardest origin is **2016-01-03** (post-holiday, 14-day wQL 0.24–0.30 for all models) | One backtest window would have been misleading in January; the 13-origin design is justified. Holiday-aware features are a Phase 5 target |
| 10 | Accuracy degrades with horizon: 7-day WAPE 0.36 (days 1–7) → 0.44 (days 22–28) for `ses`/`tsb`/`ets_ana`/`ma28_dow` | Review-cycle forecasts should be refreshed weekly; Phase 4 uses block 1 |
| 11 | Long tail: daily wQL 0.38 (A items) vs 0.62 (B) vs 0.84 (C); RMSSE goes the other way (0.77 A, 0.60 C) because C items' naive scale is itself large relative to their volume | Report both volume-weighted (wQL, WAPE) and per-item scaled metrics (RMSSE) by ABC; the budget allocation (Phase 8) cannot ignore the tail |
| 12 | Smoothing-constant sensitivity: TSB with α = 0.05 is marginally better than 0.1 (daily wQL 0.456 vs 0.460), α = 0.2 clearly worse (0.478); SBA is insensitive (0.478–0.481) | Slower smoothing is better for this store; keep α = 0.1 as the documented baseline, no tuning on the backtest |

**Which baseline to beat (D62):** **`ses`** for the protection-interval decision (7/14-day sums, the
quantity Phase 4/6 order on) and **`ma28_dow`** for daily accuracy. `ets_ana` adds nothing over them
(ties `ma28_dow` daily, loses to `ses` at 14 days, is 5× slower and cannot run with dormant masks).
**Phase 4** should use `ses` as its forecaster, with the window head fixed first (finding 3).

## 1. Scoreboard (scenario A)

![scoreboard](figures/phase3_01_scoreboard.png)

### Daily (1,104,775 open item-days)

| model | WAPE | bias | wQL | RMSSE mean | RMSSE median | WRMSSE | P(y<q₀.₉) | P(y≤q₀.₉) |
|---|---|---|---|---|---|---|---|---|
| ets_ana | 0.755 | +0.006 | **0.454** | 0.702 | **0.679** | 0.828 | 0.708 | 0.927 |
| ma28_dow | 0.756 | +0.001 | 0.455 | **0.698** | 0.684 | **0.825** | 0.696 | 0.928 |
| tsb | 0.770 | +0.024 | 0.460 | 0.705 | 0.695 | 0.850 | 0.698 | 0.930 |
| ses | 0.773 | +0.034 | 0.462 | 0.704 | 0.688 | 0.856 | 0.716 | 0.932 |
| ma28 | 0.774 | +0.001 | 0.466 | 0.706 | 0.693 | 0.851 | 0.698 | 0.927 |
| sba | 0.844 | +0.064 | 0.478 | 0.746 | 0.701 | 0.854 | 0.792 | 0.933 |
| croston | 0.859 | +0.119 | 0.480 | 0.751 | 0.705 | 0.861 | 0.806 | 0.937 |
| tsb_poisson | 0.770 | +0.024 | 0.489 | 0.705 | 0.695 | 0.850 | 0.676 | 0.911 |
| snaive7 | 0.903 | −0.003 | 0.766 | 0.923 | 0.911 | 1.089 | 0.407 | 0.814 |
| naive | 1.040 | +0.260 | 0.787 | 0.935 | 0.848 | 1.193 | 0.454 | 0.838 |

wQL = mean over the 5 levels of 2·Σpinball/Σy. RMSSE is defined for all 39,565 item-origins (no zero
scales). WRMSSE weights = revenue of the 28 days before the origin. Daily WAPE ≈ 0.75 is expected at
SKU-day level with 55 % zero days: a zero forecast scores exactly 1.0 (finding 2 of Phase 2 / D53), so
WAPE alone cannot rank intermittent models — bias, wQL and RMSSE do.

### Protection interval: 14-day block 1 (R + L with L = 7)

| model | WAPE | bias | wQL | P(y<q₀.₉) | P(y≤q₀.₉) | P(y<q₀.₉₅) | P(y≤q₀.₉₅) |
|---|---|---|---|---|---|---|---|
| ses | **0.311** | +0.033 | **0.185** | 0.780 | 0.871 | 0.839 | 0.913 |
| tsb | 0.317 | +0.024 | 0.192 | 0.747 | 0.851 | 0.807 | 0.896 |
| ets_ana | 0.316 | +0.005 | 0.193 | 0.812 | 0.856 | 0.870 | 0.902 |
| ma28 | 0.325 | +0.000 | 0.204 | 0.731 | 0.845 | 0.787 | 0.889 |
| ma28_dow | 0.324 | +0.000 | 0.205 | 0.728 | 0.844 | 0.785 | 0.887 |
| tsb_poisson | 0.317 | +0.024 | 0.211 | 0.706 | 0.813 | 0.761 | 0.854 |
| croston | 0.413 | +0.119 | 0.223 | 0.832 | 0.871 | 0.886 | 0.913 |
| sba | 0.402 | +0.063 | 0.223 | 0.811 | 0.853 | 0.872 | 0.902 |
| snaive7 | 0.371 | −0.004 | 0.245 | 0.663 | 0.799 | 0.716 | 0.843 |
| naive | 0.828 | +0.259 | 0.615 | 0.438 | 0.574 | 0.451 | 0.586 |

7-day block 1 (L = 0): `ses` wQL 0.201, `ets_ana` 0.206, `tsb` 0.207, `ma28` 0.219, `ma28_dow` 0.220.
28-day block 1 (L = 21): `ses` 0.193, `tsb` 0.197, `ets_ana` 0.204, `ma28` 0.207, `ma28_dow` 0.209.
Full tables (all resolutions, scenarios and slices) are in `data/processed/backtest/scoreboard.parquet`.

**Implication:** the ranking at the decision resolution (sums) differs from the daily ranking.
Phase 5 model selection must be done on the 7/14-day blocks, with daily metrics as diagnostics.

## 2. By segment (scenario A)

wQL, lower is better; `best` = lowest among the eight listed models.

| daily wQL | snaive7 | ma28 | ma28_dow | ses | ets_ana | croston | sba | tsb | best |
|---|---|---|---|---|---|---|---|---|---|
| FOODS | 0.689 | 0.444 | 0.432 | 0.440 | 0.432 | 0.462 | 0.459 | 0.434 | ets_ana / ma28_dow |
| HOBBIES | 1.036 | 0.578 | 0.575 | 0.571 | 0.572 | 0.579 | 0.579 | 0.580 | ses |
| HOUSEHOLD | 0.844 | 0.471 | 0.457 | 0.466 | 0.456 | 0.480 | 0.479 | 0.471 | ets_ana |
| daily smooth | 0.398 | 0.283 | 0.266 | 0.285 | 0.272 | 0.282 | 0.280 | 0.279 | ma28_dow |
| daily erratic | 0.575 | 0.406 | 0.396 | 0.402 | 0.406 | 0.414 | 0.412 | 0.397 | ma28_dow |
| daily intermittent | 1.013 | 0.564 | 0.556 | 0.556 | 0.548 | 0.594 | 0.591 | 0.559 | ets_ana |
| daily lumpy | 0.974 | 0.599 | 0.593 | 0.592 | 0.588 | 0.611 | 0.608 | 0.591 | ets_ana |
| ABC A | 0.612 | 0.392 | 0.379 | 0.388 | 0.379 | 0.399 | 0.397 | 0.385 | ets_ana / ma28_dow |
| ABC B | 1.143 | 0.628 | 0.622 | 0.621 | 0.617 | 0.650 | 0.647 | 0.625 | ets_ana |
| ABC C | 1.433 | 0.842 | 0.838 | 0.832 | 0.839 | 0.910 | 0.905 | 0.836 | ses |

| 14-day wQL | snaive7 | ma28 | ma28_dow | ses | ets_ana | croston | sba | tsb | best |
|---|---|---|---|---|---|---|---|---|---|
| FOODS | 0.231 | 0.214 | 0.215 | 0.192 | 0.204 | 0.239 | 0.239 | 0.196 | ses |
| HOBBIES | 0.303 | 0.194 | 0.194 | 0.179 | 0.180 | 0.194 | 0.195 | 0.197 | ses |
| HOUSEHOLD | 0.253 | 0.182 | 0.183 | 0.168 | 0.171 | 0.191 | 0.191 | 0.180 | ses |
| weekly smooth | 0.213 | 0.177 | 0.178 | 0.160 | 0.169 | 0.184 | 0.184 | 0.167 | ses |
| weekly erratic | 0.293 | 0.256 | 0.256 | 0.240 | 0.260 | 0.257 | 0.256 | 0.233 | tsb |
| weekly intermittent | 0.383 | 0.322 | 0.323 | 0.290 | 0.288 | 0.423 | 0.421 | 0.304 | ets_ana |
| weekly lumpy | 0.480 | 0.388 | 0.389 | 0.369 | 0.373 | 0.412 | 0.412 | 0.368 | tsb |
| ABC A | 0.194 | 0.179 | 0.180 | 0.159 | 0.170 | 0.192 | 0.193 | 0.165 | ses |
| ABC B | 0.334 | 0.243 | 0.243 | 0.229 | 0.231 | 0.268 | 0.267 | 0.240 | ses |
| ABC C | 0.547 | 0.364 | 0.364 | 0.343 | 0.340 | 0.427 | 0.423 | 0.357 | ets_ana |

Daily RMSSE (per-item scaled): `ma28_dow` is best or tied in every category, every daily class and
every ABC class (e.g. A 0.771, B 0.695, C 0.596); `tsb` wins weekly-erratic (0.648) and weekly-lumpy
(0.692) by ≤ 0.001.

**Implications:** (a) differences among the top five are small within a segment (≤ 0.02 wQL), so
"per-segment model selection" among baselines would chase noise; (b) Croston/SBA lose most on
**weekly-intermittent** items (14-day wQL 0.42 vs 0.29) — exactly where they are meant to shine —
because they keep forecasting the last demand size through long zero runs; (c) the Phase 2 labels
are used for slicing only (D54).

## 3. Calibration

![calibration](figures/phase3_02_calibration.png)

A forecaster is calibrated at level τ if P(y < q_τ) ≤ τ ≤ P(y ≤ q_τ) (discrete demand, D53).

**Daily — calibrated up to q0.95.** For `ses`, `tsb`, `ma28`, `ma28_dow`, `ets_ana`, `croston`, `sba`
the band contains τ at levels 0.5–0.95 (e.g. `ses` q0.9: 0.72–0.93, q0.95: 0.82–0.96). At **q0.99** the
NB1 models fall slightly short (upper bound 0.983–0.985 for `ses`/`tsb`/`ma28_dow`/`ets_ana`); only
`croston`/`sba` reach it (0.992), helped by their positive bias. `tsb_poisson` under-covers at
q0.95–0.99 (upper bound 0.938 / 0.967); `naive` and `snaive7` under-cover at q ≥ 0.8 (0.81–0.86).

**Windows — material under-coverage (headline check, D57).**

![window calibration by segment](figures/phase3_03_window_calibration_segments.png)

| coverage band [P(y<q), P(y≤q)] | ses | tsb | ets_ana | ma28_dow | croston |
|---|---|---|---|---|---|
| 7d, τ = 0.90, all | 0.79–**0.90** | 0.76–0.89 | 0.83–0.89 | 0.74–0.89 | 0.85–0.90 |
| 7d, τ = 0.95, all | 0.85–0.94 | 0.82–0.93 | 0.90–0.93 | 0.80–0.92 | 0.91–0.94 |
| 14d, τ = 0.90, all | 0.78–0.87 | 0.75–0.85 | 0.81–0.86 | 0.73–0.84 | 0.83–0.87 |
| 14d, τ = 0.90, FOODS | 0.75–0.85 | 0.74–0.84 | 0.80–0.83 | 0.71–0.83 | 0.83–0.85 |
| 14d, τ = 0.90, ABC A | 0.80–0.86 | 0.80–0.85 | 0.81–0.84 | 0.77–0.84 | 0.83–0.86 |
| 14d, τ = 0.90, weekly smooth | 0.82–0.87 | 0.80–0.85 | 0.82–0.85 | 0.78–0.84 | 0.84–0.87 |
| 14d, τ = 0.90, weekly intermittent | 0.71–0.87 | 0.65–0.85 | 0.81–0.87 | 0.63–0.85 | 0.82–0.87 |
| 14d, τ = 0.95, all | 0.84–0.91 | 0.81–0.90 | 0.87–0.90 | 0.78–0.89 | 0.89–0.91 |
| 14d, τ = 0.95, FOODS | 0.81–0.89 | 0.80–0.88 | 0.85–0.88 | 0.77–0.87 | 0.88–0.90 |
| 14d, τ = 0.95, ABC A | 0.86–0.91 | 0.85–0.90 | 0.86–0.89 | 0.82–0.88 | 0.89–0.90 |
| 28d, τ = 0.90, all | 0.76–0.82 | 0.72–0.80 | 0.78–0.81 | 0.70–0.79 | 0.81–0.84 |

Largest shortfall τ − P(y ≤ q) over all slices at 14 days and τ = 0.9: `ses` 6.5 pp (weekly-erratic),
`tsb` 6.6 pp (weekly-lumpy), `croston` 5.9 pp, `ma28_dow` 8.9 pp, `ets_ana` 11.7 pp (all three: daily-erratic).

![horizon decay](figures/phase3_05_horizon_decay.png)

| 7-day block | 1 (days 1–7) | 2 | 3 | 4 (days 22–28) |
|---|---|---|---|---|
| `ses` P(y ≤ q₀.₉) | 0.903 | 0.892 | 0.885 | 0.876 |
| `tsb` P(y ≤ q₀.₉) | 0.892 | 0.881 | 0.875 | 0.865 |
| `ses` WAPE | 0.355 | 0.391 | 0.424 | 0.443 |

**Diagnosis.** The window head treats the days of a window as independent draws around a *known*
level. Two things it ignores grow with the window: (1) the **level estimate's own error**, common to
all days (a level that is 10 % too low makes every day of the window too low together), and (2)
genuine level drift over the horizon (coverage falls block by block). Under-coverage is worst where
volume is highest (FOODS, ABC A, weekly smooth), where discreteness gives no slack and
level error dominates; `croston` looks better calibrated only because its +12 % bias pushes all
quantiles up.

**Implication (D61, must-fix before Phase 6):** 14-day and 28-day quantiles fall more than 2 pp
below τ overall and in every ABC class for every model; 7-day quantiles are borderline (≤ 1 pp
overall for `ses`, up to 2–3 pp in FOODS / ABC A). Safety stock computed from these quantiles would
miss its service target. Candidate fix: an **empirical window-residual head** (quantiles of past
h-step window errors, scaled by the level) or an NB1 dispersion **inflated by the variance of the
level estimate**; it must pass this harness's 7/14-day calibration check before Phase 6.

## 4. Stability across origins

![stability](figures/phase3_04_stability.png)

| model | daily wQL mean (min–max) | mean rank | wins | 14-day wQL mean (min–max) | mean rank | wins | beats `ma28_dow` (14d) |
|---|---|---|---|---|---|---|---|
| ses | 0.462 (0.443–0.497) | 4.0 | 0 | **0.185** (0.160–0.243) | **1.46** | **9** | 13 / 13 |
| tsb | 0.461 (0.439–0.491) | 3.3 | 1 | 0.193 (0.178–0.242) | 2.54 | 2 | 12 / 13 |
| ets_ana | **0.455** (0.438–0.485) | **1.77** | **7** | 0.194 (0.169–0.250) | 3.08 | 1 | 10 / 13 |
| ma28_dow | 0.456 (0.433–0.491) | 2.08 | 5 | 0.205 (0.182–0.260) | 5.15 | 0 | — |
| ma28 | 0.467 (0.447–0.508) | 5.15 | 0 | 0.204 (0.181–0.259) | 4.38 | 0 | 11 / 13 |
| croston | 0.481 (0.458–0.514) | 6.54 | 0 | 0.223 (0.183–0.242) | 6.85 | 1 | 2 / 13 |
| snaive7 | 0.767 (0.733–0.805) | 9.0 | 0 | 0.245 (0.215–0.297) | 8.69 | 0 | 1 / 13 |

Means are over origins (unweighted), so they differ in the third decimal from the pooled scoreboard.
Daily RMSSE: `ma28_dow` wins 12 / 13 origins. The worst origin for every model is **2016-01-03**
(14-day wQL 0.24–0.30): the post-holiday weeks; Croston wins that one origin because its slow
update is briefly an advantage.

**Implication:** the top-3 ranking at 14 days (`ses` > `tsb` ≈ `ets_ana`) is consistent, not driven by
one origin; a Phase 5 model should win at a clear majority of origins, not just on the pooled mean.

## 5. Masking scenarios

![scenarios](figures/phase3_06_scenarios.png)

| scenario | fit mask | excluded from metrics | excluded open item-days | excluded units |
|---|---|---|---|---|
| A (primary) | base | — | 0 | 0 |
| B (causal) | causal | 3,144 item-origins dormant at the origin | 87,737 (7.9 %) | 30,610 (**1.9 %**) |
| C (retrospective) | causal | retrospective dormant days | 129,283 (11.7 %) | 0 (by definition) |
| S (stockouts) | base | retrospective stockout days | 14,128 (1.3 %) | 0 (by definition) |

| 14-day wQL | A | B | C | S | C vs A |
|---|---|---|---|---|---|
| ses | **0.185** | **0.163** | 0.155 | **0.177** | −16 % |
| tsb | 0.192 | 0.171 | 0.162 | 0.185 | −16 % |
| ets_ana | 0.193 | — | — | 0.186 | — |
| ma28_dow | 0.205 | 0.174 | 0.163 | 0.199 | −20 % |
| croston | 0.223 | 0.170 | **0.153** | 0.218 | **−31 %** |
| sba | 0.223 | 0.171 | 0.154 | 0.218 | −31 % |

**ETS is absent from B and C** (D55): Holt-Winters needs a gap-free series and dormant runs inside
the history cannot be imputed sensibly.

Daily bias moves from +0.1 % (A) to +4.1 % (B) for `ma28`/`ma28_dow` and from +3.4 % to +5.9 % for
`ses`, consistent with removing dormant zeros from training raising the level (the two B effects are
not separated, open issue 3). Scenario S changes little
(wQL −1 to −4 %), consistent with stockout days being only 1.3 % of open days.

**Implications:** (a) C changes the **ranking**, not just the level — retrospective masking would
have crowned Croston; (b) B is what a planner could know, but its gain partly comes from dropping
item-origins that still sold 30,610 units and its training mask adds positive bias; (c) scenario A
stays primary; stockout handling stays "keep as-is" (S shows no ranking change).

## 6. Sensitivity of smoothing constants (scenario A)

| model | α | daily wQL | daily bias | 14-day wQL | 14-day P(y ≤ q₀.₉) |
|---|---|---|---|---|---|
| tsb | 0.05 | 0.456 | +0.011 | 0.191 | 0.864 |
| tsb | **0.10** | 0.460 | +0.024 | 0.192 | 0.851 |
| tsb | 0.20 | 0.478 | +0.055 | 0.217 | 0.822 |
| sba | 0.05 | 0.478 | +0.060 | 0.224 | 0.857 |
| sba | **0.10** | 0.478 | +0.064 | 0.223 | 0.853 |
| sba | 0.20 | 0.481 | +0.050 | 0.229 | 0.835 |

**Implication:** results are not an artefact of α = 0.1; slower smoothing helps slightly (consistent
with `ses` selecting small α per item). The documented baselines keep α = 0.1 — tuning α on the
backtest would be model selection on the evaluation data.

## 7. Harness checks and runtime

| Check | Result |
|---|---|
| Leakage — structural | `History` holds read-only copies up to the origin (views refused); `History.at(date > origin)` raises `LeakageError`; holdout dropped at load (data ends 2016-04-24) |
| Leakage — behavioural | randomising sales after the origin leaves every baseline's forecast bit-identical (synthetic + real data for `snaive7`, `ma28_dow`, `tsb`); an oracle holding the full table is detected |
| Output contract | shapes, finite, ≥ 0, quantiles non-decreasing in τ, exactly 0 on closure days — enforced for every model × origin × fit mask |
| Reproducibility | re-running gives identical tables (all 6) and byte-identical forecast Parquet files; ETS with `n_jobs = 1` and `8` is identical |
| Runtime (10 models, 2 fit masks, 13 origins, 8 cores) | **382 s** (ETS 121 s, SES 34 s, other baselines 14–23 s each, incl. NB quantiles); with the 4 sensitivity variants 498 s |
| Peak memory | **2.56 GB** RSS (main process); ETS workers are separate processes |
| ETS fallbacks | 23 item-origins (short history after launch) fell back to the window mean |
| Output size | ≈ 66 MB Parquet (`data/processed/backtest/`, not committed) |

## Open issues

1. **Window-quantile under-coverage (must-fix before Phase 6, D61).** Build and validate a window head
   that accounts for level uncertainty; re-run this harness unchanged.
2. **Holdout not yet used.** It is reserved for the final model; the backtest numbers above are
   in-sample for model *selection* and will be optimistic for whatever is selected.
3. **Scenario B mixes two effects** (training mask and excluded item-origins); separating them
   (causal fit mask scored on A's cells) was not run.
4. **Segment labels use the whole history** (ABC includes the holdout weeks, D54); slicing only.
5. **Cold start** (13 items not yet sold at the first origin) is excluded, not forecast.
6. **Lead time L is still open (D07)**; 7/14/28-day blocks cover L = 0/7/21.
7. Calibration bounds are wide at low volume (daily q0.5: 0.18–0.70), so daily calibration is a weak
   test; a randomised PIT would need the full predictive distribution (not persisted).
