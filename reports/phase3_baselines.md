# Phase 3 — Evaluation harness & baselines (store CA_1)

Scope: 3,049 items, **13 rolling origins** (Sundays 2015-04-26 … 2016-03-27, step 28 days, expanding
window), horizon 28 days, scored days 2015-04-27 … 2016-04-24. The holdout d_1914–d_1941
(2016-04-25 … 2016-05-22) is dropped when the panel is loaded and is **not** scored here. The ABC labels in the gate of
section 3b do include those weeks (open issue 4).
Reproduce: `python -m dfio backtest --optional --comparison --sensitivity` (≈ 12.5 min, 17 models:
9 default + `ets_ana` + 3 old-head comparison variants + 4 sensitivity variants), figures with
`python -m dfio backtest --figures-only`. Logic: `src/dfio/forecasting/`, `src/dfio/evaluation/`.
Parameters: `configs/backtest.yaml`. Decisions: D45–D62, Phase 3b D63–D75 in
[`docs/decision_log.md`](../docs/decision_log.md).

> **Phase 3 closed 2026-12-19 (D75).** Phase 4 uses `ses` + `nb1_window`; read section 8 (caveats) first.
>
> **Phase 3b (2026-12-08) replaced the window quantile head** (section 3b, D63–D66). Every number
> and figure in this report comes from the Phase 3b run. Daily metrics, point metrics (WAPE, bias,
> RMSSE) and window *means* are identical to the Phase 3 run; only **window quantiles** (window wQL
> and coverage) changed. The Phase 3 independence-head results are kept as the comparison
> variants `ses_indep`, `ma28_dow_indep`, `tsb_indep`, plus `ets_ana`, which still uses the
> independence head. `ets_ana` is now an **optional** model (D67); its rows are reported for
> reference only.

Every model returns a daily **mean** (the point forecast), daily quantiles 0.5/0.8/0.9/0.95/0.99 and
quantiles of 7/14/28-day sums starting at origin + 1. Daily quantiles come from one shared **NB1
head** (Var = d · mean, d from the model's own one-step in-sample residuals), so differences between
models are differences in the **mean model**. Window quantiles are NB1 with a **window dispersion
d_W estimated from the model's own multi-step window errors at pseudo-origins inside the history**
(`nb1_window`, D63). `snaive7`, `tsb_poisson` and `ets_ana` keep the Phase 3 head: the exact sum of
NB1 days **assuming independent days** (D49).

Scenarios (D46): **A** = primary (no dormant masking); **B** = causal dormant mask (training + whole
item-origins dormant at the origin excluded); **C** = retrospective dormant days excluded
(optimistic bound, future information); **S** = A minus retrospective stockout days. Unless stated,
numbers are scenario A, all items, 39,565 item-origins, 1,104,775 open item-days.

## Key findings

| # | Finding | Implication |
|---|---|---|
| 1 | **No single winner across resolutions.** Daily: `ma28_dow` and `ets_ana` tie on wQL (0.455 / 0.454); `ma28_dow` has the best RMSSE (0.698) at **12 of 13 origins**. 14-day protection interval: **`ses`** is best (wQL 0.184 vs 0.189 `tsb`, 0.193 `ets_ana`, 0.198 `ma28_dow`) at **8 of 13 origins** and beats `ma28_dow` at all 13 | **Baselines to beat in Phase 5:** `ma28_dow` at daily resolution and `ses` on 7/14-day sums. A new model must beat both, per segment, not just overall |
| 2 | Weekday structure helps daily accuracy (`ma28_dow` vs `ma28`: wQL 0.455 vs 0.466, RMSSE 0.698 vs 0.706; largest on daily-smooth items, 0.266 vs 0.283) and is irrelevant for 14-day sums (0.198 vs 0.198) | **Phase 5:** weekday features matter for daily diagnostics; the inventory decision (weekly sums) is driven by the **level**, so level estimation deserves the effort |
| 3 | **Phase 3: window quantiles under-covered materially.** With the independence head, even the upper coverage bound P(y ≤ q) at 14 days was below τ for every model (q0.9 → 0.84–0.87, q0.95 → 0.89–0.91) and fell with every 7-day block. Daily quantiles are calibrated up to q0.95; at q0.99 the NB1 models reach P(y ≤ q) = 0.983–0.985 (≤ 0.7 pp short) | Cause: the head ignored level uncertainty shared by all days of a window. **Fixed in Phase 3b** (finding 13) |
| 4 | **Croston/SBA over-forecast** (bias +11.9 % / +6.4 %; WAPE 0.86 / 0.84 vs 0.76–0.77) and trail TSB in every segment, *including intermittent and lumpy items*, at both resolutions — except HOBBIES, where they edge it by ≤ 0.003 wQL | Croston-type models are not the right default for this store. TSB (which decays during zero runs) is the intermittent-demand baseline to keep |
| 5 | **Retrospective dormant masking would have reversed the ranking.** Under C, Croston's 14-day wQL drops 31 % (0.220 → 0.152) vs 16–17 % for SES/TSB, and the Croston-type models become the *best* (SBA 0.150, Croston 0.152 vs SES 0.153). The causal scenario B keeps SES first (0.162) | Confirms the challenge to the original D41: masking with future information is not just optimistic, it is **biased between models**. Scenario A stays primary; C is reported only as a bound |
| 6 | Causal dormant masking (B) excludes 3,144 item-origins (7.9 % of open item-days) that still carry **1.9 % of actual units** (items that return within the horizon), and bias under B is ~3–4 pp higher than under A (e.g. `ma28` +0.1 % → +4.1 %; training mask and excluded cells combined, see open issue 3) | Masking dormant days in training is not free: it removes real low-demand periods. Do **not** adopt B as primary; a causal "days since last sale" feature (Phase 5) is the better route |
| 7 | Over-dispersion matters: `tsb_poisson` has the same mean as `tsb` but daily wQL 0.489 vs 0.460 and 14-day q0.9 upper bound 0.81 vs 0.85 (NB1 independence head, `tsb_indep`) and 0.90 (`nb1_window`) | Poisson is not an acceptable demand distribution here; Phase 6 needs at least NB-level dispersion |
| 8 | Seasonal naive is a weak benchmark (daily wQL 0.766, RMSSE 0.92; under-covers daily: q0.9 upper bound 0.81): one observation per weekday is too noisy for SKU data. Every other baseline beats it at all 13 origins (daily) | "Beats seasonal naive" is not evidence of skill in this data; report gains against `ma28_dow` / `ses` |
| 9 | Accuracy is stable across origins (daily wQL coefficient of variation 3–4 %); the hardest origin is **2016-01-03** (post-holiday, 14-day wQL 0.23–0.30; worst origin for every model except Croston/SBA and `naive`) | One backtest window would have been misleading in January; the 13-origin design is justified. Holiday-aware features are a Phase 5 target |
| 10 | Accuracy degrades with horizon: 7-day WAPE 0.36 (days 1–7) → 0.44 (days 22–28) for `ses`/`tsb`/`ets_ana`/`ma28_dow` | Review-cycle forecasts should be refreshed weekly; Phase 4 uses block 1 |
| 11 | Long tail: daily wQL 0.38 (A items) vs 0.62 (B) vs 0.84 (C); RMSSE goes the other way (0.77 A, 0.60 C) because C items' naive scale is itself large relative to their volume | Report both volume-weighted (wQL, WAPE) and per-item scaled metrics (RMSSE) by ABC; the budget allocation (Phase 8) cannot ignore the tail |
| 12 | Smoothing-constant sensitivity: TSB with α = 0.05 is marginally better than 0.1 (daily wQL 0.456 vs 0.460), α = 0.2 clearly worse (0.478); SBA is insensitive (0.478–0.481) | Slower smoothing is better for this store; keep α = 0.1 as the documented baseline, no tuning on the backtest |
| 13 | **Phase 3b: the `nb1_window` head fixes most of it.** 14-day q0.9 upper bound: `ses` 0.871 → **0.907**, `tsb` 0.851 → 0.896, `ma28_dow` 0.844 → 0.891. Pre-registered gate (7d/14d, τ 0.9/0.95, all items + each ABC class, upper bound ≥ τ − 2 pp): **`ses` PASSES** (16 / 16 cells). **`tsb` and `ma28_dow` FAIL** (15 / 16): 14d q0.95 in ABC C is 0.927 / 0.922 against 0.93. The shortfall comes from items with a **near-zero forecast mean that sell again**: items dormant at the origin account for 48 % / 41 % of it, and low-mean items that are not (yet) dormant for the rest. No over-coverage. Window wQL: 14d −0.3 to −3.5 %, 28d −3.4 to −7.0 %, 7d −0.4 to +1.1 % (gate: ≤ +2 %) | **D61 is resolved for `ses` only**, the forecaster Phase 4 uses. `tsb` / `ma28_dow` failed the gate. The cause is the mean model (a mean ≈ 0 makes every quantile 0), so it goes to Phase 5 as a restart-probability problem (D72, D74). 28-day blocks remain 1–2 pp short (not gated) |

**Which baseline to beat (D62):** **`ses`** for the protection-interval decision (7/14-day sums, the
quantity Phase 4/6 order on) and **`ma28_dow`** for daily accuracy. `ets_ana` adds nothing over them
(ties `ma28_dow` daily, loses to `ses` at 14 days, is 5× slower and cannot run with dormant masks), so
it is now optional (D67). **Phase 4** should use `ses` with the `nb1_window` head, which passes the
pre-registered window calibration gate (finding 13, section 3b).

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
| ses | **0.311** | +0.033 | **0.184** | 0.822 | 0.907 | 0.878 | 0.945 |
| tsb | 0.317 | +0.024 | 0.189 | 0.798 | 0.896 | 0.857 | 0.936 |
| ets_ana ¹ | 0.316 | +0.005 | 0.193 | 0.812 | 0.856 | 0.870 | 0.902 |
| ma28_dow | 0.324 | +0.000 | 0.198 | 0.787 | 0.891 | 0.838 | 0.931 |
| ma28 | 0.325 | +0.000 | 0.198 | 0.787 | 0.892 | 0.838 | 0.932 |
| tsb_poisson ¹ | 0.317 | +0.024 | 0.211 | 0.706 | 0.813 | 0.761 | 0.854 |
| sba | 0.402 | +0.063 | 0.216 | 0.876 | 0.910 | 0.937 | 0.955 |
| croston | 0.413 | +0.119 | 0.220 | 0.892 | 0.922 | 0.946 | 0.962 |
| snaive7 ¹ | 0.371 | −0.004 | 0.245 | 0.663 | 0.799 | 0.716 | 0.843 |
| naive | 0.828 | +0.259 | 0.655 | 0.474 | 0.607 | 0.483 | 0.615 |

¹ Independence window head (no level path / Poisson diagnostic / optional model).
`naive` is the one model whose window wQL gets worse with `nb1_window` (0.615 → 0.655). Its window
errors inside the history are very large (one day's sales projected 14 days ahead), so the head widens
its quantiles a lot, which does not pay off when the point forecast is this poor (WAPE 0.83, bias +26 %).
It is a floor, not a candidate.

7-day block 1 (L = 0): `ses` wQL 0.203, `ets_ana` 0.206, `tsb` 0.208, `ma28` 0.219, `ma28_dow` 0.219.
28-day block 1 (L = 21): `ses` 0.186, `tsb` 0.187, `ma28` 0.194, `ma28_dow` 0.194, `ets_ana` 0.204.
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
| FOODS | 0.231 | 0.206 | 0.206 | 0.191 | 0.204 | 0.236 | 0.231 | 0.191 | ses / tsb |
| HOBBIES | 0.303 | 0.193 | 0.193 | 0.179 | 0.180 | 0.194 | 0.193 | 0.197 | ses |
| HOUSEHOLD | 0.253 | 0.178 | 0.178 | 0.168 | 0.171 | 0.189 | 0.186 | 0.179 | ses |
| weekly smooth | 0.213 | 0.171 | 0.171 | 0.159 | 0.169 | 0.182 | 0.178 | 0.164 | ses |
| weekly erratic | 0.293 | 0.253 | 0.253 | 0.237 | 0.260 | 0.259 | 0.256 | 0.234 | tsb |
| weekly intermittent | 0.383 | 0.317 | 0.317 | 0.291 | 0.288 | 0.418 | 0.410 | 0.303 | ets_ana |
| weekly lumpy | 0.480 | 0.376 | 0.376 | 0.366 | 0.373 | 0.397 | 0.393 | 0.359 | tsb |
| ABC A | 0.194 | 0.172 | 0.172 | 0.159 | 0.170 | 0.189 | 0.186 | 0.161 | ses |
| ABC B | 0.334 | 0.240 | 0.240 | 0.227 | 0.231 | 0.267 | 0.263 | 0.238 | ses |
| ABC C | 0.547 | 0.360 | 0.360 | 0.339 | 0.340 | 0.421 | 0.414 | 0.353 | ses |

`snaive7` and `ets_ana` keep the independence window head; the others use `nb1_window`. With the
new head `ses` also wins ABC C (0.339 vs `ets_ana` 0.340; Phase 3: 0.343 vs 0.340).

Daily RMSSE (per-item scaled): `ma28_dow` is best or tied in every category, every daily class and
every ABC class (e.g. A 0.771, B 0.695, C 0.596); `tsb` wins weekly-erratic (0.648) and weekly-lumpy
(0.692) by ≤ 0.001.

**Implications:** (a) differences among the top five are small within a segment (≤ 0.02 wQL), so
"per-segment model selection" among baselines would chase noise; (b) Croston/SBA lose most on
**weekly-intermittent** items (14-day wQL 0.42 vs 0.29) — exactly where they are meant to shine —
because they keep forecasting the last demand size through long zero runs; (c) the Phase 2 labels
are used here for slicing; ABC also enters the D61 rule and the D66 gate (open issue 4, D184).

## 3. Calibration

![calibration](figures/phase3_02_calibration.png)

A forecaster is calibrated at level τ if P(y < q_τ) ≤ τ ≤ P(y ≤ q_τ) (discrete demand, D53).

**Daily — calibrated up to q0.95.** For `ses`, `tsb`, `ma28`, `ma28_dow`, `ets_ana`, `croston`, `sba`
the band contains τ at levels 0.5–0.95 (e.g. `ses` q0.9: 0.72–0.93, q0.95: 0.82–0.96). At **q0.99** the
NB1 models fall slightly short (upper bound 0.983–0.985 for `ses`/`tsb`/`ma28_dow`/`ets_ana`); only
`croston`/`sba` reach it (0.992), helped by their positive bias. `tsb_poisson` under-covers at
q0.95–0.99 (upper bound 0.938 / 0.967); `naive` and `snaive7` under-cover at q ≥ 0.8 (0.81–0.86).

### 3a. Windows, Phase 3: independence head (historical, D57, D61)

These are the numbers from the Phase 3 run (commit `320dcea`). The `ses_indep`, `tsb_indep` and
`ma28_dow_indep` comparison variants reproduce the `ses`, `tsb` and `ma28_dow` columns exactly.
`ets_ana` still uses this head.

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

Coverage fell with every 7-day block (`ses` P(y ≤ q₀.₉) 0.903 → 0.892 → 0.885 → 0.876).

**Diagnosis.** The window head treats the days of a window as independent draws around a *known*
level. Two things it ignores grow with the window: (1) the **level estimate's own error**, common to
all days (a level that is 10 % too low makes every day of the window too low together), and (2)
genuine level drift over the horizon (coverage falls block by block). Under-coverage is worst where
volume is highest (FOODS, ABC A, weekly smooth), where discreteness gives no slack and
level error dominates; `croston` looks better calibrated only because its +12 % bias pushes all
quantiles up.

**Implication at the time (D61, must-fix before Phase 6):** 14-day and 28-day quantiles fall more than 2 pp
below τ overall and in every ABC class for every model; 7-day quantiles are borderline (≤ 1 pp
overall for `ses`, up to 2–3 pp in FOODS / ABC A). Safety stock computed from these quantiles would
miss its service target. The fix is section 3b.

### 3b. Windows, Phase 3b: `nb1_window` head (D63–D66)

![window head before / after](figures/phase3_07_window_head.png)

**Method.** Window quantiles stay NB1 (a gamma-mixed Poisson, the natural shape when the level is
uncertain), but each (item, window block) gets its own dispersion d_W, estimated from the model's own
**multi-step window errors at pseudo-origins inside the history**:

- Every day t of the last 364 history days whose block (t + start, t + end] still ends **on or
  before the origin** is a pseudo-origin. The model's forecast made after day t (its level path:
  `level[t] · shape[s]`, the same state the one-step forecasts already use) is compared with the
  realised block sum. Nothing after the origin is read: the head only sees `History`.
- d_W/d = Σ(Y − F)² / ΣF / d per item, floored at 1 (never narrower than independent days) and capped at 100.
- Evidence is counted in **independent windows**, n_eff = pseudo-origins / block length (28 daily
  pseudo-origins ≈ one independent 28-day window). log(d_W/d) is **partially pooled** toward the
  category median with weight n_eff / (n_eff + 10). Items with n_eff < 8 take the category median.
  k = 10 and the threshold 8 were fixed before the run and not tuned (D64, D65).
- Each of the 7 blocks (7d × 4, 14d × 2, 28d × 1) has its own d_W, so later blocks get the
  extra drift they need. Daily quantiles, the mean and window means are unchanged.

`snaive7` has no level × shape forecast path, `tsb_poisson` is the all-Poisson diagnostic and
`ets_ana` is optional; all three keep the independence head.

**Pre-registered acceptance (D66)** for `ses`, `ma28_dow` and `tsb` on block 1 of the 7d and 14d windows,
scenario A, at τ = 0.9 and 0.95, all items and each ABC class (16 cells per model):
- **Gate:** the upper bound P(y ≤ q) must be ≥ τ − 2 pp (✗ = fails).
- **Reported, not gated:** a lower bound P(y < q) > τ + 2 pp (⚠, too wide).
- **Accuracy:** mean window wQL must not get worse by more than 2 %.

| window, τ, slice | `ses` before | `ses` after | `ma28_dow` before | `ma28_dow` after | `tsb` before | `tsb` after |
|---|---|---|---|---|---|---|
| 7d, 0.9, all items | 0.787–0.903 | 0.809–0.921 | 0.744–0.885 | 0.777–0.908 | 0.761–0.892 | 0.785–0.913 |
| 7d, 0.9, ABC A | 0.817–0.896 | 0.846–0.921 | **0.790–0.877** ✗ | 0.832–0.908 | 0.815–0.891 | 0.847–0.919 |
| 7d, 0.9, ABC B | 0.797–0.900 | 0.818–0.917 | 0.757–0.886 | 0.788–0.907 | 0.773–0.889 | 0.796–0.909 |
| 7d, 0.9, ABC C | 0.732–0.915 | 0.748–0.926 | 0.663–0.896 | 0.687–0.911 | 0.670–0.897 | 0.684–0.908 |
| 7d, 0.95, all items | 0.852–0.941 | 0.873–0.956 | **0.804–0.925** ✗ | 0.835–0.947 | 0.825–0.932 | 0.851–0.951 |
| 7d, 0.95, ABC A | 0.877–0.939 | 0.902–0.958 | **0.853–0.922** ✗ | 0.888–0.950 | 0.876–0.934 | 0.905–0.956 |
| 7d, 0.95, ABC B | 0.861–0.939 | 0.883–0.954 | **0.821–0.926** ✗ | 0.851–0.947 | **0.837–0.929** ✗ | 0.865–0.948 |
| 7d, 0.95, ABC C | 0.808–0.947 | 0.821–0.955 | **0.717–0.927** ✗ | 0.743–0.942 | 0.738–0.932 | 0.758–0.945 |
| 14d, 0.9, all items | **0.780–0.871** ✗ | 0.822–0.907 | **0.728–0.844** ✗ | 0.787–0.891 | **0.747–0.851** ✗ | 0.798–0.896 |
| 14d, 0.9, ABC A | **0.801–0.863** ✗ | 0.854–0.911 | **0.769–0.836** ✗ | 0.837–0.896 | **0.796–0.851** ✗ | 0.857–0.908 |
| 14d, 0.9, ABC B | **0.790–0.867** ✗ | 0.830–0.902 | **0.746–0.842** ✗ | 0.803–0.890 | **0.761–0.848** ✗ | 0.813–0.893 |
| 14d, 0.9, ABC C | 0.740–0.885 | 0.766–0.907 | **0.651–0.856** ✗ | 0.697–0.886 | **0.664–0.854** ✗ | 0.697–0.884 |
| 14d, 0.95, all items | **0.839–0.913** ✗ | 0.878–0.945 | **0.785–0.887** ✗ | 0.838–0.931 | **0.807–0.896** ✗ | 0.857–0.936 |
| 14d, 0.95, ABC A | **0.858–0.908** ✗ | 0.905–0.948 | **0.823–0.883** ✗ | 0.886–0.937 | **0.851–0.897** ✗ | 0.907–0.945 |
| 14d, 0.95, ABC B | **0.849–0.910** ✗ | 0.887–0.942 | **0.803–0.890** ✗ | 0.856–0.932 | **0.823–0.894** ✗ | 0.872–0.933 |
| 14d, 0.95, ABC C | **0.802–0.922** ✗ | 0.831–0.946 | **0.710–0.891** ✗ | **0.750–0.922** ✗ | **0.725–0.895** ✗ | **0.767–0.927** ✗ |

**Result.** `ses` **passes all 16 cells**: the largest shortfall is 0.8 pp (14d, q0.95), there is no over-coverage, and over all slices
(category, demand classes) the worst 14d q0.9 shortfall is 1.6 pp (weekly-erratic, was 6.5 pp). **`ma28_dow` and `tsb`
FAIL the pre-registered gate**: they pass 15 of 16 cells and fail the same one, **14d q0.95 in ABC C**, with
upper bounds of 0.922 / 0.927 against 0.93. They are recorded as failed (D72). No cell of any model is
over-covered.

**Why ABC C at 14d q0.95 fails (diagnosis, not tuning).** The failing cell's own rows, split by state at
the origin. "Excess misses" are misses above the 5 % a calibrated q0.95 is allowed; shares are of the
total shortfall against 0.95.

| 14d q0.95, ABC C | cells (`tsb` / `ma28_dow`) | `tsb` P(y ≤ q) | `tsb` share of shortfall | `ma28_dow` P(y ≤ q) | `ma28_dow` share of shortfall |
|---|---|---|---|---|---|
| dormant at the origin (no sale > 28 days, D47) | 1,490 | 0.866 | **+1.11 pp (48 %)** | 0.861 | **+1.18 pp (41 %)** |
| not dormant, forecast mean ≤ 1 unit / 14 days | 1,578 / 1,748 | 0.788 | +2.26 pp (97 %) | 0.787 | +2.53 pp (89 %) |
| not dormant, mean > 1 | 8,204 / 8,034 | 0.964 | −1.05 pp (−45 %) | 0.962 | −0.88 pp (−31 %) |
| **cell** | 11,272 | **0.927** | 2.33 pp | **0.922** | 2.83 pp |

The shortfall is concentrated in items whose **forecast mean is near zero but that sell again**:
- **Items dormant at the origin** get a mean of almost zero, from `tsb` because its demand
  probability decays during the zero run and from `ma28_dow` because it averages 28 days of zeros. Their
  q0.95 is almost always 0 (q0.95 > 0 for 8 % of these item-origins under `tsb`, 0 % under
  `ma28_dow`), yet 14 % of them sell within the next 14 days. They explain 41–48 % of the shortfall.
- **Items on a shorter zero run** (below the 28-day dormant threshold) are the other half.
- Higher-volume items over-cover slightly and offset part of it.

Without the dormant item-origins the cell would pass, but only just (`tsb` 0.936, `ma28_dow` 0.931).
Scenario B, which excludes them, passes by the same margin (0.936 / 0.933).
`ses` keeps a higher level through zero runs (small α), which is why it passes.

A dispersion cannot widen a distribution whose mean is ≈ 0, so this is a **mean-model problem**:
the missing piece is the probability that an item restarts. An additive-residual head (option a) could
put a non-zero quantile on these items, but it would hide the problem, and choosing it after seeing
these results would be selecting on the backtest. It was not tried (D72). The fix belongs in Phase 5
(D74).

**Window accuracy (wQL) did not get materially worse anywhere** (gate +2 %): the worst case is `ses` 7d in ABC A, +1.8 %.

| window wQL (mean of 5 levels) | `ses` before → after | `ma28_dow` before → after | `tsb` before → after |
|---|---|---|---|
| 7d, all items | 0.201 → 0.203 (+1.1 %) | 0.220 → 0.219 (−0.4 %) | 0.207 → 0.208 (+0.3 %) |
| 7d, ABC A | 0.166 → 0.169 (+1.8 %) | 0.187 → 0.186 (−0.8 %) | 0.172 → 0.173 (+0.4 %) |
| 7d, ABC B | 0.266 → 0.266 (+0.3 %) | 0.278 → 0.278 (+0.2 %) | 0.275 → 0.275 (+0.1 %) |
| 7d, ABC C | 0.400 → 0.399 (−0.2 %) | 0.414 → 0.416 (+0.4 %) | 0.405 → 0.407 (+0.6 %) |
| 14d, all items | 0.185 → 0.184 (−0.3 %) | 0.205 → 0.198 (−3.5 %) | 0.192 → 0.189 (−1.7 %) |
| 14d, ABC A | 0.159 → 0.159 (+0.1 %) | 0.180 → 0.172 (−4.7 %) | 0.165 → 0.161 (−2.1 %) |
| 14d, ABC B | 0.229 → 0.227 (−0.7 %) | 0.243 → 0.240 (−1.2 %) | 0.240 → 0.238 (−0.9 %) |
| 14d, ABC C | 0.343 → 0.339 (−1.4 %) | 0.364 → 0.360 (−1.1 %) | 0.357 → 0.353 (−1.0 %) |
| 28d, all items | 0.193 → 0.186 (−3.4 %) | 0.209 → 0.194 (−7.0 %) | 0.197 → 0.187 (−4.7 %) |
| 28d, ABC A | 0.172 → 0.166 (−3.6 %) | 0.187 → 0.170 (−8.7 %) | 0.172 → 0.163 (−5.6 %) |
| 28d, ABC B | 0.223 → 0.217 (−3.0 %) | 0.241 → 0.232 (−3.6 %) | 0.238 → 0.231 (−3.2 %) |
| 28d, ABC C | 0.329 → 0.318 (−3.2 %) | 0.356 → 0.345 (−3.0 %) | 0.349 → 0.339 (−2.8 %) |

Per quantile level, all items (change in pinball-based wQL):

| per-level window wQL, all items | `ses` q0.5 | q0.9 | q0.95 | q0.99 | `ma28_dow` q0.5 | q0.9 | q0.95 | q0.99 | `tsb` q0.5 | q0.9 | q0.95 | q0.99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7d | −0.5 % | +3.1 % | +2.5 % | −4.9 % | +0.5 % | +1.1 % | −1.8 % | −16.9 % | −0.0 % | +1.8 % | +0.4 % | −10.9 % |
| 14d | −0.6 % | +1.9 % | −1.7 % | −14.6 % | +0.6 % | −2.4 % | −8.8 % | −27.3 % | −0.1 % | +0.1 % | −4.6 % | −21.9 % |

`ses` 7d quantiles were already almost calibrated (q0.9 upper bound 0.903), so widening them costs
a little at q0.9 (+3.1 %) and gains at q0.99. Overall 7d is +1.1 %. At 14 and 28 days the
tails improve strongly (q0.99 −15 to −33 %), and the median moves by less than 1 %.

**28-day blocks and later 7-day blocks (not gated).** 28d coverage improves by 7–9 pp but stays 1–2 pp
short at q0.9 (`ses` 0.892, `tsb` 0.879, `ma28_dow` 0.872). The decay across blocks is now flat:

| 7-day block | 1 (days 1–7) | 2 | 3 | 4 (days 22–28) |
|---|---|---|---|---|
| `ses` P(y ≤ q₀.₉), independence → `nb1_window` | 0.903 → 0.921 | 0.892 → 0.914 | 0.885 → 0.910 | 0.876 → 0.903 |
| `tsb` P(y ≤ q₀.₉), independence → `nb1_window` | 0.892 → 0.913 | 0.881 → 0.906 | 0.875 → 0.904 | 0.865 → 0.896 |
| `ses` WAPE | 0.355 | 0.391 | 0.424 | 0.443 |

![horizon decay](figures/phase3_05_horizon_decay.png)

![window calibration by segment](figures/phase3_03_window_calibration_segments.png)

**Caveats.**
- The SES α and the `ma28_dow` weekday index are fitted on the same history that contains the
  pseudo-origins. Everything stays ≤ origin, but this in-sample optimism shrinks d_W slightly.
- Under the `causal` fit mask, dormant days drop out of both the pseudo-origin actuals and the
  forecasts.
- `croston`/`sba` are now near the upper edge (14d q0.9 0.89–0.92, q0.95 0.95–0.96) because their
  +6 to +12 % bias adds to the wider head. They are not flagged as over-covered (lower bound
  ≤ τ + 2 pp) but are close to the limit.

**Implication.** D61 is **resolved for `ses`**, the forecaster Phase 4 uses: its 7- and 14-day quantiles
can drive safety stock. **`tsb` and `ma28_dow` failed the gate** and must not drive safety stock until a
Phase 5 model handles items that restart. Phase 5 must re-run this gate unchanged on any new model and
also report it split into dormant-at-origin vs other item-origins.

## 8. Caveats for Phase 4 (D73)

Phase 4 uses `ses` with `nb1_window`. `ses` passes the calibration gate, but **its level decays slowly
after an item stops selling** (it selects small α). Over the 3,144 item-origins that were dormant at the
origin (14-day block 1, all ABC classes):

| `ses`, items dormant at the origin | item-origins | what happens |
|---|---|---|
| no sale in the next 14 days | 2,549 (81 %) | mean 0.33 units / 14 days; q0.95 > 0 for **32 %** (Σ q0.95 = 3,013 units) |
| sell again (restart) | 595 (19 %) | sold 9,085 units against a forecast of 267; q0.95 covers only **16 %** |

A policy driven by `ses` will therefore **leave stock stranded on items that are off the shelf**
(holding and waste cost). It will also tend to **stock out when a dormant item restarts**, because its
quantile is far below the restart volume.

> **Correction (2026-12-23, D84).** This section first said that the policy would "keep ordering" for
> off-shelf items. An (R, S) policy does not: without sales the inventory position does not fall, so
> orders stop once it reaches S. The expected damage is stranded stock, not repeated orders. The
> forecast numbers above are unchanged; Phase 4 tests the claim by simulation.

Neither effect is visible in the pooled service level, because dormant items are 8 % of item-origins
and carry little volume. The Phase 4 simulation must therefore **report the dormant-at-origin group
separately**: cost, units on hand, orders placed and service level for that group next to the rest,
so that a weak policy for those items is not hidden by the average.



## 4. Stability across origins

![stability](figures/phase3_04_stability.png)

| model | daily wQL mean (min–max) | mean rank | wins | 14-day wQL mean (min–max) | mean rank | wins | beats `ma28_dow` (14d) |
|---|---|---|---|---|---|---|---|
| ses | 0.462 (0.443–0.497) | 4.0 | 0 | **0.185** (0.159–0.234) | **1.62** | **8** | 13 / 13 |
| tsb | 0.461 (0.439–0.491) | 3.3 | 1 | 0.189 (0.171–0.230) | 2.77 | 1 | 11 / 13 |
| ets_ana | **0.455** (0.438–0.485) | **1.77** | **7** | 0.194 (0.169–0.250) | 3.08 | 3 | 9 / 13 |
| ma28_dow | 0.456 (0.433–0.491) | 2.08 | 5 | 0.198 (0.173–0.248) | 4.31 | 0 | — |
| ma28 | 0.467 (0.447–0.508) | 5.15 | 0 | 0.198 (0.173–0.248) | 4.54 | 0 | 5 / 13 |
| croston | 0.481 (0.458–0.514) | 6.54 | 0 | 0.220 (0.187–0.241) | 7.23 | 0 | 2 / 13 |
| snaive7 | 0.767 (0.733–0.805) | 9.0 | 0 | 0.245 (0.215–0.297) | 8.85 | 0 | 0 / 13 |

Ranks and wins are among the 10 Phase 3 models (`sba` wins the remaining 14-day origin). Means are over
origins (unweighted), so they differ in the third decimal from the pooled scoreboard.
Daily RMSSE: `ma28_dow` wins 12 / 13 origins. The worst origin is **2016-01-03** (the post-holiday
weeks; 14-day wQL 0.23–0.30) for every model except Croston/SBA (2015-12-06) and `naive`. On
2016-01-03 SBA/Croston do best (0.222 / 0.225), because their slow update is briefly an advantage.
With the new head `ma28` and `ma28_dow` are tied at 14 days (weekday structure does not matter for
14-day sums).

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
| ses | **0.184** | **0.162** | 0.153 | **0.176** | −17 % |
| tsb | 0.189 | 0.168 | 0.160 | 0.182 | −16 % |
| ets_ana | 0.193 | — | — | 0.186 | — |
| ma28_dow | 0.198 | 0.169 | 0.158 | 0.191 | −20 % |
| croston | 0.220 | 0.170 | 0.152 | 0.214 | **−31 %** |
| sba | 0.216 | 0.167 | **0.150** | 0.211 | −31 % |

**ETS is absent from B and C** (D55): Holt-Winters needs a gap-free series and dormant runs inside
the history cannot be imputed sensibly.

Daily bias moves from +0.1 % (A) to +4.1 % (B) for `ma28`/`ma28_dow` and from +3.4 % to +5.9 % for
`ses`, consistent with removing dormant zeros from training raising the level (the two B effects are
not separated, open issue 3). Scenario S changes little
(wQL −1 to −4 %), consistent with stockout days being only 1.3 % of open days.

**Implications:** (a) C changes the **ranking**, not just the level — retrospective masking would
have crowned SBA/Croston; (b) B is what a planner could know, but its gain partly comes from dropping
item-origins that still sold 30,610 units and its training mask adds positive bias; (c) scenario A
stays primary; stockout handling stays "keep as-is" (S shows no ranking change).

## 6. Sensitivity of smoothing constants (scenario A)

| model | α | daily wQL | daily bias | 14-day wQL | 14-day P(y ≤ q₀.₉) |
|---|---|---|---|---|---|
| tsb | 0.05 | 0.456 | +0.011 | 0.184 | 0.905 |
| tsb | **0.10** | 0.460 | +0.024 | 0.189 | 0.896 |
| tsb | 0.20 | 0.478 | +0.055 | 0.216 | 0.876 |
| sba | 0.05 | 0.478 | +0.060 | 0.215 | 0.913 |
| sba | **0.10** | 0.478 | +0.064 | 0.216 | 0.910 |
| sba | 0.20 | 0.481 | +0.050 | 0.223 | 0.903 |

**Implication:** results are not an artefact of α = 0.1; slower smoothing helps slightly (consistent
with `ses` selecting small α per item). The documented baselines keep α = 0.1 — tuning α on the
backtest would be model selection on the evaluation data. This was confirmed in the Phase 3 review (D70): `tsb` with
α = 0.05 also passes the window gate (16 / 16), but choosing it now would be selecting on the backtest.

## 7. Harness checks and runtime

| Check | Result |
|---|---|
| Leakage — structural | `History` holds read-only copies up to the origin (views refused); `History.at(date > origin)` raises `LeakageError`; holdout dropped at load (data ends 2016-04-24) |
| Leakage — behavioural | randomising sales after the origin leaves every baseline's forecast bit-identical (synthetic + real data for `snaive7`, `ma28_dow`, `tsb`, `ses`, the last three with `nb1_window`); an oracle holding the full table is detected |
| Window head causality (3b) | shuffling or randomising sales after the origin leaves the window quantiles bit-identical; for every flat model the level path at day t equals the forecast of `mean_paths` re-run on the history truncated at t; no pseudo-origin block ends after the origin |
| Window head calibration (3b) | synthetic Poisson demand around a log random-walk level: independence head 14d q0.9 upper bound ≈ 0.80, `nb1_window` within ±2 pp of τ at q0.9 and q0.95 (`ma28`, `ses`) |
| Output contract | shapes, finite, ≥ 0, quantiles non-decreasing in τ, exactly 0 on closure days — enforced for every model × origin × fit mask |
| Reproducibility | re-running gives identical tables (all 7, incl. `calibration_check`) and byte-identical forecast Parquet files; ETS with `n_jobs = 1` and `8` is identical |
| Runtime (Phase 3b: 17 models, 2 fit masks, 13 origins, 8 cores) | **743 s** in total. The 9 default models take 287 s of fit time (SES 45 s, `ma28_dow` 46 s, others 17–34 s), plus ETS 133 s, 3 comparison variants 80 s and 4 sensitivity variants 129 s. The window head adds ≈ 0.4–0.9 s per model × origin × mask (`ses` 45 vs 34 s, `ma28_dow` 46 vs 24 s, `tsb` 32 vs 22 s) |
| Peak memory | **2.0 GB** RSS (main process; Phase 3: 2.56 GB); ETS workers are separate processes |
| ETS fallbacks | 23 item-origins (short history after launch) fell back to the window mean |
| Output size | ≈ 66 MB Parquet (`data/processed/backtest/`, not committed) |

## Open issues

1. **Window quantiles (D61 → D71, D72).** Resolved for `ses` by `nb1_window` (section 3b). Still open:
   (a) **`tsb` / `ma28_dow` FAILED the pre-registered gate** (14d q0.95, ABC C, 2.3 / 2.8 pp short against τ;
   the gate allows 2 pp). The cause is a near-zero mean for items that sell again (41–48 % from items
   dormant at the origin, the rest from shorter zero runs), see issue 8.
   (b) 28-day blocks are 1–2 pp short (not gated; relevant if L = 21). (c) `croston`/`sba` sit near the
   over-coverage edge. Every Phase 5 model must pass the same gate.
2. **No model was fitted or selected on holdout sales.** They are reserved for the final evaluation; the backtest numbers above are
   in-sample for model *selection* and will be optimistic for whatever is selected.
3. **Scenario B mixes two effects** (training mask and excluded item-origins); separating them
   (causal fit mask scored on A's cells) was not run. **Deferred to Phase 5** (D69).
4. **Segment labels use the whole history** (ABC includes the holdout weeks, D54). *Corrected 2026-12-24 (D184):* this line used to say
   "slicing only". The ABC labels also define 12 of the 16 cells of the D66 gate and the class part of the D61 rule, so they do enter
   pass/fail results ([list](phase7_simulation.md#where-labels-from-the-full-history-enter-a-rule)). The one failed cell of `tsb` and `ma28_dow` is an ABC C cell.
5. **Cold start** (13 items not yet sold at the first origin) is excluded, not forecast.
6. **Lead time L is still open (D07)**; 7/14/28-day blocks cover L = 0/7/21.
7. Calibration bounds are wide at low volume (daily q0.5: 0.18–0.70), so daily calibration is a weak
   test; a randomised PIT would need the full predictive distribution (not persisted).
8. **Phase 5: restart probability for dormant and near-zero items (D74).** Model the probability that an
   item on a zero run sells again, for example with a hurdle / zero-inflated model (P(restart) × size) or
   a causal "days since last sale" feature, so that the mean (and with it every quantile) is not ≈ 0 for
   items that come back, and decays properly for items that do not. Acceptance: the **same
   pre-registered D66 gate** (unchanged thresholds), reported for all items and split by
   dormant-at-origin. The two-sided check must also show no over-coverage for items that stay off the
   shelf.
9. **Phase 4 must report the dormant-at-origin group separately** (D73, section 8).
