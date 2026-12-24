# Phase 4 — Vertical slice: forecast → (R, S) policy → simulation (store CA_1)

> **Phase 4 closed 2026-12-23 (D94).** Reviewed and accepted. Phase 5 starts from the open issues at the end.

**Question: does a better forecast give better inventory outcomes, and by how much?**

**Answer: yes on volume, not clearly on item-level service.** To serve the same share of units, the SES
forecast needs **13 % less stock than the weekly seasonal naive** (95 % CI 11–15 %; 17 % less in retail
value, CI 15–19 %) and about 60 % less than the naive forecast. At equal cycle service level the
advantage disappears: SES needs **4.9 % more** units at τ = 0.95 (CI 2.3–7.5 %) and is roughly tied over
the higher targets.

> **Read this first: the service levels are optimistic.** Simulated demand is *observed sales*. On days when
> the real store was out of stock, true demand was higher than the sales we see (censored demand, D85).
> Use the numbers to compare drivers, not as forecasts of real service. Costs are not modelled yet, and all
> values marked **[H]** are hypothetical.

Scope: 3,049 items, 51 weekly reviews (2015-04-26 … 2016-04-10), simulated days 2015-04-27 …
2016-04-24. KPIs cover the 44 cycles after an 8-week warm-up (from 2015-06-22). Sales of the holdout
(d_1914–d_1941) are dropped before any fitting; the ABC and demand-class labels, used here only for the segment tables, include them (D184). Rules D76–D87 were committed before the first real run; results and closure are in D88–D94.
Reproduce: `python -m dfio simulate`, then `python -m dfio simulate --figures-only`.

## 1. Setup

- **Policy (R, S):** review every 7 days, fixed lead time 7 days [H]. S = q_τ of demand over the next 14
  days; order = max(0, S − inventory position). Unmet demand is lost.
- **Event order:** receipts → review/order → demand. An order placed on Monday morning arrives the next
  Monday morning, so S covers exactly the 14 days that the forecast quantile describes.
- **Drivers**, re-fit every week on data up to the review:

| Driver | Mean model | Window quantile head |
|---|---|---|
| `ses` | exponential smoothing | `nb1_window` (calibrated in Phase 3b) |
| `ses_indep` | exponential smoothing | `nb1` (independent days) |
| `snaive7` | same weekday last week | `nb1` (independent days) |
| `naive` | last day's sales | `nb1_window` |

## 2. Headline: τ = 0.95

| | `ses` | `ses_indep` | `snaive7` | `naive` |
|---|---|---|---|---|
| Fill rate, pooled | 98.6 % | 97.1 % | 97.9 % | 99.5 % |
| Fill rate, item mean ¹ | 97.9 % | 96.4 % | 98.3 % | 98.0 % |
| CSL, all cycles (**target 95 %**) | 97.5 % | 95.2 % | 97.9 % | 99.2 % |
| CSL, cycles with demand | 96.8 % | 94.0 % | 97.4 % | 99.0 % |
| Forecast coverage P(D₁₄ ≤ S) | 94.6 % | 91.5 % | 84.4 % | 62.4 % |
| Stockout days (share of open item-days) | 0.65 % | 1.26 % | 0.62 % | 0.27 % |
| Lost units (of 1,359,753) | 19,050 | 39,498 | 27,982 | 6,377 |
| Average on hand, units | 77,614 | 59,618 | 80,525 | 319,644 |
| Average on hand, retail value [H] | $251k | $196k | $272k | $1,110k |
| Inventory turnover (units, per year) | 20.5 | 26.2 | 19.6 | 5.0 |
| Orders placed | 88,971 | 90,253 | 59,822 | 27,597 |

¹ Over the 3,038 items with demand in the KPI window; 11 items had none.

No driver can be called best from this table: the ones with more service mostly hold more stock.
`naive` has the best service only because it holds four times the stock. The comparison needs the curves.

## 3. Trade-off curves

![trade-off curves](figures/phase4_01_tradeoff.png)

### Stock saved by `ses` at equal pooled fill rate (pre-registered comparison)

![savings](figures/phase4_03_savings.png)

| τ of the comparator | vs `snaive7`: units | vs `snaive7`: value [H] | vs `naive`: units | vs `ses_indep`: units |
|---|---|---|---|---|
| 0.50 ² | not comparable | not comparable | 60 % | −1.4 % |
| 0.70 ² | 16.0 % [14.7, 17.3] | 18.7 % [17.0, 20.3] | 61 % | −2.8 % |
| 0.80 | 14.8 % [13.4, 16.2] | 17.9 % [16.1, 19.7] | 61 % | −3.5 % |
| 0.90 | 12.4 % [10.7, 14.0] | 16.1 % [14.1, 18.0] | 60 % | −5.5 % |
| **0.95** | **12.9 % [11.1, 14.8]** | **16.8 % [14.6, 19.0]** | not comparable | −4.7 % |
| 0.99 | 13.1 % [10.6, 15.7] | 16.9 % [14.0, 19.8] | not comparable | −2.7 % |

² Auxiliary levels, used only for the curves. Brackets: 95 % item-bootstrap CI. "Not comparable": the
fill rate lies outside the `ses` curve, and the rule forbids extrapolation.

**Verdict by the pre-registered rule (D83):** `ses` vs `snaive7` → **better** (less stock at every
comparable point, in units and value); vs `naive` → **better**; vs `ses_indep` → **mixed**. In stock terms,
matching the 97.9 % fill rate of `snaive7` takes 70,136 units instead of 80,525 ($226k instead of $272k).

### The advantage depends on how service is measured

The CSL counts every item-cycle equally; the pooled fill rate is dominated by fast movers. At equal **CSL**
(secondary axis, not part of the rule):

| τ of `snaive7` | units saved by `ses` | value saved by `ses` [H] |
|---|---|---|
| 0.80 | 0.2 % [−1.8, 2.2] | 3.8 % [1.9, 5.7] |
| 0.90 | −1.2 % [−3.4, 1.0] | 3.0 % [0.9, 5.2] |
| **0.95** | **−4.9 % [−7.5, −2.3]** | **−0.4 % [−3.0, 2.2]** |
| 0.99 | 0.4 % [−2.2, 2.9] | 4.5 % [2.1, 7.0] |

At the headline level `ses` needs **4.9 % more units** than `snaive7` for the same CSL. Over τ ≥ 0.80 the
difference runs from +4.9 % to −0.4 %: roughly a tie, with no evidence of an advantage in units. (These are the
τ levels fixed before the run. Section 3a has an exploratory check of the interpolation.)

High-volume items drive the win on the fill rate, which weights units. The CSL weights every item-cycle equally,
so slow movers dominate it, and there the excess stock of `snaive7` helps. For a store manager, report the fill
rate together with inventory value.

**Implication.** State the service metric before claiming a benefit. For Phase 6, the choice between a CSL
and a fill-rate target changes which forecaster looks valuable.

### Mean model or quantile head?

- **Mean model** (`ses_indep` vs `snaive7`, same head): 14.7–18.2 % less stock at equal fill rate and
  5–8 % less at equal CSL, in units. The whole gain comes from the better mean forecast.
- **Calibrated window head** (`ses` vs `ses_indep`, same mean): it needs **1–6 % more** stock at equal fill
  rate, and 10–19 % more at equal CSL for τ ≥ 0.90. For example,
  `ses_indep` at τ = 0.99 holds 75,713 units with 95.7 % coverage; `ses` at τ = 0.95 holds 77,614 with 94.6 %.

This does not make the calibrated head useless. With it, a 95 % target gives 94.6 % coverage, whereas the
independence head gives 91.5 % and the "right" inflated τ is only known after simulating. But it spends its
extra stock less efficiently across items; section 3b records a hypothesis why.

**Implication.** Calibration per item is not the same as an efficient allocation of stock across items.
Phase 5 must judge models on the trade-off curve as well as on the D66 gate, and Phases 6 and 8 should set
service levels per item instead of one τ for all. The head is **not** changed on the basis of this result:
that would be selecting on the backtest.

### 3a. Post-hoc / exploratory: denser τ grid

> **Not pre-registered.** This run was added after the results above had been seen, to size the error of
> interpolating linearly between few τ points (D83 notes that it overstates the stock of `ses`). It replaces no
> headline number and does not enter the verdict (D91).

With 16 τ levels instead of 6, at the fill rate or CSL that `snaive7` reaches at τ = 0.95:

| `ses` vs `snaive7` | pre-registered grid (headline) | denser grid (exploratory) |
|---|---|---|
| equal CSL, units | **4.9 % more** | 0.9 % more |
| equal CSL, value [H] | **0.4 % more** | 3.5 % less |
| equal fill rate, units | **12.9 % less** | 14.4 % less |
| equal fill rate, value [H] | **16.8 % less** | 18.3 % less |

So part of the CSL gap is probably interpolation error. A finer grid should be fixed in advance in Phase 7.

### 3b. Hypothesis for Phase 6: calibration vs economics (D92)

**Hypothesis.** `nb1_window` widens the intervals most on high-volume items. A stockout there loses only a small
share of the demand, so one τ for all items over-invests in them when the goal is the pooled fill rate.

Descriptive evidence (post-hoc; items split into five equal groups by units sold in the KPI window):

| Volume group | S, `ses` / `ses_indep`, τ = 0.95 | stock, same ratio | demand lost in a stockout cycle, `ses` | coverage `ses_indep` 0.95 | coverage `ses` 0.95 | coverage `ses_indep` 0.99 | stock, `ses` 0.95 / `ses_indep` 0.99 |
|---|---|---|---|---|---|---|---|
| Q1 slowest | 1.13 | 1.23 | 44 % | 93.7 % | 95.1 % | 96.9 % | 0.92 |
| Q2 | 1.14 | 1.22 | 37 % | 91.8 % | 94.3 % | 95.9 % | 0.92 |
| Q3 | 1.14 | 1.25 | 33 % | 91.4 % | 94.5 % | 95.7 % | 0.94 |
| Q4 | 1.15 | 1.28 | 29 % | 90.7 % | 94.6 % | 95.4 % | 0.98 |
| Q5 fastest | 1.17 | 1.35 | 26 % | 89.8 % | 94.5 % | 94.5 % | 1.10 |

- **Consistent with the hypothesis:** both the widening and the extra stock are largest for the fastest items, where a
  stockout cycle loses the smallest share of demand. At the same τ, the independence head under-covers most
  exactly there, so it saves stock for the wrong reason: its quantiles are not what they claim.
- **Not explained by it:** at (almost) equal pooled fill rate (last two columns) both heads cover the fastest items
  equally (94.5 %), yet `ses` holds 10 % more stock on them. Moving stock *between* volume groups cannot account
  for that; something *within* the group must (for example noisy per-item dispersions). Phase 6 should test both.

**Proper fix:** item-level service targets or cost-based levels (Phase 6) and budget allocation (Phase 8), **not** a
different head. Quantiles stay honest; the allocation changes.

## 4. Achieved vs target CSL

![achieved CSL](figures/phase4_02_achieved_csl.png)

Each cycle of a driver either was covered by the forecast (D₁₄ ≤ S) or was saved by the policy mechanics:

| τ = 0.95 | coverage | + saved: position above S | + saved: earlier units were lost | = CSL |
|---|---|---|---|---|
| `ses` | 94.6 % | 2.5 pp | 0.3 pp | 97.5 % |
| `ses_indep` | 91.5 % | 3.0 pp | 0.7 pp | 95.2 % |
| `snaive7` | 84.4 % | **13.4 pp** | 0.1 pp | 97.9 % |
| `naive` | 62.4 % | **36.7 pp** | 0.2 pp | 99.2 % |

- **A CSL above target does not mean a good forecast.** `naive` covers 62 % of windows and still "achieves" 99 %.
- **Unstable targets act as a ratchet.** The policy buys when S jumps up and cannot return stock when S
  falls. The position is above S at 76 % of `naive` reviews and 51 % of `snaive7` reviews, against 26 % for `ses`.
  Forecast noise is therefore converted into stock, which also explains why these drivers order less often.
- For `ses`, coverage stays within 3 pp of the target at all four levels (0.829 / 0.909 / 0.946 / 0.976),
  consistent with the Phase 3 gate.

**Implication.** Phase 5 should report the week-to-week stability of S next to accuracy; Phase 7 must always show
coverage next to CSL.

## 5. By segment (τ = 0.95)

| | `ses` fill | `ses` CSL | `ses` avg units | `snaive7` fill | `snaive7` CSL | `snaive7` avg units |
|---|---|---|---|---|---|---|
| FOODS | 98.6 % | 97.6 % | 53,791 | 97.5 % | 97.2 % | 49,101 |
| HOBBIES | 98.2 % | 96.9 % | 8,465 | 99.2 % | 98.9 % | 12,774 |
| HOUSEHOLD | 98.7 % | 97.6 % | 15,358 | 98.5 % | 98.4 % | 18,650 |
| ABC A | 98.7 % | 97.1 % | 50,455 | 97.7 % | 96.5 % | 46,036 |
| ABC B | 98.4 % | 97.5 % | 16,530 | 98.9 % | 98.6 % | 19,856 |
| ABC C | 97.6 % | 97.9 % | 10,630 | 98.4 % | 99.2 % | 14,633 |
| weekly smooth | 98.8 % | 97.2 % | 53,775 | 98.1 % | 97.5 % | 55,504 |
| weekly erratic | 98.0 % | 97.5 % | 4,331 | 97.7 % | 97.8 % | 4,261 |
| weekly intermittent | 97.8 % | 97.9 % | 15,775 | 97.2 % | 98.6 % | 16,469 |
| weekly lumpy | 97.3 % | 97.4 % | 3,734 | 97.1 % | 98.5 % | 4,292 |

> **Correction (2026-12-23, D110):** the `ses` fill rate for FOODS was printed as 98.7 % (rounding slip); the value is 98.647 %, i.e. 98.6 %.

`ses` puts more stock on fast movers (A, FOODS), where `snaive7` loses the most units, and less on slow movers
(B, C, HOBBIES), where `snaive7` buys extra cycle service with the ratchet stock of section 4. That is why the two
service metrics disagree. Segment labels use the whole history and serve reporting only (D54).

**Implication.** One τ for all items hides opposite effects. Phase 6 should differentiate service levels by
segment or by item economics.

## 6. Dormant items (D73, D82)

A cycle is "dormant" when its item was dormant at the review that ordered its stock.

| `ses`, τ = 0.95 | item-cycles | demand | fill rate | CSL | coverage | avg units | avg value [H] |
|---|---|---|---|---|---|---|---|
| Not dormant | 122,889 | 1,340,051 | 98.8 % | 97.4 % | 95.5 % | 69,682 | $222k |
| Dormant, no sale in the next 14 days | 9,004 | 0 | – | 100 % | 100 % | 6,710 | $25k |
| Dormant, restarts | 1,989 | 19,702 | **85.3 %** | **87.9 %** | **15.3 %** | 1,222 | $4k |

- **Stranded stock, not repeated orders: supported.** During the 1,209 dormant spells measured from the KPI
  window on, the policy ordered **0 units**, against 43,935 units carried into them. The same holds for
  every driver at τ = 0.95. (In the warm-up `ses` ordered 30 units at dormant reviews.)
- **The cost is idle stock.** Dormant cycles hold 11 % of the average retail value and generate 1.4 % of demand.
- **Restarts are the weak spot, but milder than Phase 3 suggested.** S covers only 15 % of restart windows, yet
  85 % of restart demand is served, **because the stranded stock is still there**. Restarts still cause 15 % of all
  lost units.

### Value of the stranded stock (D87)

![stranded stock](figures/phase4_04_stranded_stock.png)

| Retail value [H], τ = 0.95 | at the start of the spells | sold by the end of the spell | sold later | still on hand |
|---|---|---|---|---|
| `ses` | $132.7k | $24.3k (18 %) | $77.2k (58 %) | $31.2k (24 %) |
| `ses_indep` | $105.7k | $24.0k (23 %) | $59.1k (56 %) | $22.7k (21 %) |
| `snaive7` | $127.6k | $22.9k (18 %) | $75.0k (59 %) | $29.7k (23 %) |
| `naive` | $396.1k | $22.5k (6 %) | $196.1k (49 %) | $177.5k (45 %) |

These are sums over spells, not stock at one moment. Of the $31.2k still on hand under `ses`, $25.3k belongs to
the 200 spells that were still running when the simulation ended, so its final fate is unknown. The top 10 % of
spells hold 45 % of the value.

**Caveat.** The data cannot say why an item stopped selling. If the real store had no stock, serving the restart from
leftover stock is an artefact of the simulation, so this benefit is likely overstated (limitation 2).

**Implication.** Phase 5 (D74) needs both sides: restart probability to protect restarts, and faster decay for items
that do not return. Phase 6 should charge holding or write-off cost on dormant stock, and Phase 9 should flag these
items to the planner.

## 7. Robustness and checks

| Check | Result |
|---|---|
| Ledger invariants | hold exactly on 26,636,064 policy-item-days; verified on every run |
| S vs saved Phase 3 quantiles, 13 shared origins | 0 mismatches in 791,300 quantiles |
| Independent plain-Python re-simulation, 150 items × 3 drivers | 0 mismatches in 163,002 item-days |
| Perfect-foresight targets (tests only) | exactly 0 lost units, synthetic and real demand |
| 4-week warm-up instead of 8 | same verdicts; saving vs `snaive7` at τ = 0.95: 12.8 % (8 weeks: 12.9 %) |
| Re-run on real data | targets, cycles, ledgers and KPI tables byte-identical; savings and CIs identical (two trade-off files gained columns between the runs) |
| Runtime, peak memory | 52 s (39 s of weekly fits on 6 workers); 1.9 GB in the main process |

## 8. Limitations

1. **Censored demand:** service is optimistic (see the top). Forecasters also learn from observed sales, so the
   spiral "stockout → lower sales → lower forecast → smaller order" is absent.
2. **Dormant spells may be real stockouts.** The simulated store then holds stock that the real store did not have, and
   its leftover stock serves restarts that began with a real delivery. The **benefit of stranded stock at restart
   (85 % of restart demand served) is likely overstated**. Spoilage, obsolescence, delisting and the holding cost of long
   spells are not modelled either.
3. **One year, one store.** The bootstrap answers one question: how much the saving depends on which items are in the
   store, given this year's demand. It does not cover year-to-year variation, the assumptions (L, censoring, costs),
   the holdout, other stores or monetary value.
4. **Fixed, known lead time**; no order costs, minimum order quantities, pack sizes or shelf capacity.
5. **No monetary costs.** Retail value [H] is a proxy; "less stock" is not yet "less cost".
6. **One τ for all items**, which is not an optimal allocation of stock (section 3b).
7. **Backtest period, not holdout.** `ses` was chosen on overlapping origins in Phase 3, so its advantage may
   be slightly optimistic.

## Open issues

1. **Phase 5:** judge new models on the equal-fill trade-off as well as on the D66 gate; report the stability of S.
2. **Phase 5:** restart probability and faster decay for dormant items (D74), checked on section 6.
3. **Phase 6:** test the calibration-vs-economics hypothesis (D92, section 3b), including the part it does not explain.
4. **Phase 6:** choose the service target (CSL or fill rate, per segment or item) and add costs, including
   write-off of dormant stock. **Phase 8:** allocate stock across items under a budget.
5. **Phase 7:** stochastic lead time (D07), a censored-demand sensitivity, and a finer τ grid fixed in advance.
