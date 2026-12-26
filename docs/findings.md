# Findings by phase

The short version is in the [README](../README.md). Each phase has a full report in [`reports/`](../reports). Costs, lead times and budgets are hypothetical and marked **[H]**. The decisions behind every step
are in the [decision log](decision_log.md).

## Phase 2: demand ([details](../reports/phase2_eda.md))

- **Sparse at the day, smooth at the week:** 90 % of the 3,049 items are intermittent or lumpy at
  daily resolution, 61 % are smooth at weekly resolution — the weekly class drives the safety-stock
  distribution for the weekly (R = 7) review policy.
- **SNAP is a food effect:** SNAP days lift FOODS by +11.9 % vs ~+4 % elsewhere, i.e. ~8 pp
  attributable to SNAP if the early-month payday effect is similar across categories.
- **Off-shelf periods matter more than stockouts:** suspected stockouts cover 1.1–2.5 % of active
  days (depending on the detection threshold), but long "dormant" zero runs cover ~12 % and change the
  weekly demand class of 636 items — how to mask them is a Phase 3 decision.
- **Rule-based closure:** the store is closed every Dec 25 (5 days, zero sales) and is open every other day.

## Phase 3: baselines ([details](../reports/phase3_baselines.md))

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

## Phase 4: first end-to-end simulation ([details](../reports/phase4_vertical_slice.md))

- **Compare forecasts on the service-vs-stock curve, not at one target:** at τ = 0.95 the naive forecast has the
  best service of all, with four times the stock.
- **Hitting the service target does not prove a good forecast:** the seasonal naive covers only 84 % of 14-day
  windows but reaches 98 % cycle service, because unstable targets ratchet stock up and it can only sell off.
- **Calibrated is not the same as efficient:** at τ = 0.95 the calibrated window head covers 94.6 % (simpler head: 91.5 %) but
  needs 1–6 % more stock than the simpler head at equal fill rate.
- **Items that stop selling strand stock instead of triggering orders:** dormant items hold 11 % of stock value and
  generate 1.4 % of demand; their restarts cause 15 % of all lost units.

## Phase 5: LightGBM ([details](../reports/phase5_ml_forecasting.md))

- **LightGBM beats both baselines where orders are decided:** 14-day wQL 0.159 vs 0.184 for SES, better at 13 of 13 origins.
- **One pre-registered check failed:** daily RMSSE on the slowest items (class C) is worse than a 28-day moving average (0.603 vs 0.596).
- **Known future prices add almost nothing:** the variant without them saves the same stock.
- **Dormant items needed their own model:** a hurdle head (restart probability × size) fixes their calibration and serves 96.5 % of
  restart demand (SES: 85.3 %), but the policy now also orders some stock for items that stay off the shelf.

## Phase 6: inventory policy ([details](../reports/phase6_policy.md))

All costs are hypothetical **[H]**.

- **One target for all, but higher:** with costs proportional to price the best target is 99.2 % for every item. It costs less than
  95 % overall (−$7.2k), unless stock older than 91 days loses more than about 17 % of its cost (post-hoc break-even).
- **Different targets per item are suggested, not established:** in a post-hoc cut the gain comes from the best sellers, while
  class C costs 11 % more.
- **The better forecast is worth $7.3k (9.1 %)** against SES under the same cost-based rule (95 % CI $5.7k–9.0k, post-hoc).
- **Ordering less often saves more:** a reorder point cuts order lines by 35 % and cost by another 7.4 %, if a line costs $0.20.
- **Stock dormant items, but lightly:** a lower target for them is cheaper than the full target and than ordering nothing.
- **No gain from the one smoothing variant tested** (changes capped at 20 % a week), nor from a 98 % fill-rate target for lumpy items.

## Phase 7: stress test ([details](../reports/phase7_simulation.md))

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

## Phase 8: budget ([details](../reports/phase8_allocation.md))

Costs, lead times and budgets are hypothetical **[H]**; the demand year is the one of Phases 6 and 7. The budget covers stock on hand and on order, at 60–90 % of what the
cost-based target would hold ($363k).

- **The principle matters more than the optimiser.** At the 60 % budget one common service level costs 16 % less than cutting every target by the same percentage; the optimiser
  adds 0.7 %.
- **One common service level is good enough.** The optimiser beats it at 4 of 4 budgets (registered test), by $284–1,159 in 44 weeks. That is 0.4–0.8 % of cost, below the 1 % limit set in advance.
- **Filling class A completely before anything else costs 94–285 % more** than one common level. Only this extreme form was tested; it does not show that ABC prioritisation is wrong in general.
- **Hypothesis for Phase 10, not a recommendation (post-hoc):** a 90 % budget ties with no limit if stock keeps its value, and 80 % is the cheapest level tested if stock older
  than 91 days loses half its cost.
- **The formula's value of an extra dollar is too high** compared with the simulation, so it ranks weeks and budgets but is not an amount to expect.

## Phase 10: final audit ([details](../reports/phase10_final_audit.md))

Registered before any code or run ([registration](phase10_registration.md)); nothing was changed after the results. Costs are hypothetical **[H]**.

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
[full list](../reports/phase7_simulation.md#where-labels-from-the-full-history-enter-a-rule) is in the Phase 7 report. With labels that only look back, no decision changes; C4 would be a narrow pass instead of the
registered fail ([check](../reports/phase8_label_check.md)). From now on, any label
used for a decision must be built only from data available at that time. The holdout was used once, in Phase 10, behind a [lock file](../reports/phase10_holdout_lock.json).

## Phases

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
| 10 | Final audit ([report](../reports/phase10_final_audit.md)), documentation & publication ([live demo](https://demand-forecasting-inventory.streamlit.app)) | ✅ |
