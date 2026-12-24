# Phase 8 — Splitting a limited stock budget (store CA_1)

**Question: when the money for stock is not enough, how should it be split over 3,049 items?**

**Answer: the allocation principle matters more than the optimiser.** At the 60 % budget, giving all items one common service level (UNI)
costs **16 % less** than cutting every target by the same percentage (PROP). A unit-by-unit optimiser (CYC) adds only another **0.7 %** [H].

| Budget | Right principle: UNI against PROP | Optimiser on top: CYC against UNI |
|---|---|---|
| 60 % | −15.9 % | −0.7 % |
| 70 % | −11.9 % | −0.8 % |
| 80 % | −6.2 % | −0.5 % |
| 90 % | −1.8 % | −0.4 % |

**The registered criterion A1 passes 4/4:** CYC is cheaper than UNI at every budget. The saving is below the 1 % limit set in advance at every
budget, so **the simple rule, UNI, is good enough in practice.**

> **Phase 8 closed 2026-12-24 (D209–D214).** Reporting changes only; no new simulation, A1 unchanged.

> **Read this first.** Costs, lead times and budgets are hypothetical **[H]**. The demand year is the one of Phases 6 and 7, so this is
> **not independent confirmation**. Demand is observed (censored) sales. The intervals cover items and lead-time seeds, not another year.
> The optimiser uses a formula that failed one of its two accuracy checks (M1, [section 6](#6-limitations)).

**Holdout.** The run did not read holdout sales (d_1914–d_1941). The calendar and prices up to d_1927 were read as known in advance [H], as in Phase 7.
Rules D193–D205 were committed before any allocation code. There was one real run and nothing was tuned afterwards.

## One page for a store manager

*All dollar figures are model results under assumed costs, not savings you can expect.*

- **What was tested.** A computer replayed 44 weeks of your store, with one delivery in five arriving late. The money in stock, on the
  shelf and on the road, was capped at 60, 70, 80 or 90 % of what the store would like to hold ($363k at cost).
- **If money is short, trim everywhere, a little.** Lower the service target of all items together until the order fits. A cleverer
  calculation saves less than 1 % on top of that.
- **Do not fill the best sellers completely before anything else gets money.** With 60 % of the money, about 1,480 of the 2,600 regular items
  would be empty at each weekly order, and only 70 % of units would be sold instead of 94 %. A milder priority for best sellers was not tested.
- **Do not cut every item by the same percentage either.** Items with irregular sales can give up more of their stock than steady ones.
  Ignoring that costs up to a fifth more.
- **Do not cut your stock because of this report.** In the replay, 90 % of the wished stock cost about the same as all of it. That was noticed
  afterwards, on one year. It must first hold on new data, and then in a small trial. Below 80 %, costs climbed quickly.
- **What this cannot tell you:** your real cost of an empty shelf, next year's demand, or how much you would save.

## 1. Registered criterion A1 (D200, D201)

CYC − UNI, write-off 0 %, USD over 308 days, mean of 30 lead-time seeds [H]. Two-way bootstrap over items and seeds, 2,000 resamples.

| Budget | Difference in cost (95 % interval) | A1 | Share of UNI's cost (95 % interval) | Saves at least 1 %? |
|---|---|---|---|---|
| 60 % | −1,159 (−1,830 to −448) | ✅ | −0.73 % (−1.15 to −0.28) | no |
| 70 % | −840 (−1,059 to −624) | ✅ | −0.78 % (−0.99 to −0.58) | no |
| 80 % | −449 (−573 to −320) | ✅ | −0.53 % (−0.67 to −0.38) | no |
| 90 % | −284 (−371 to −195) | ✅ | −0.36 % (−0.47 to −0.25) | no |

**A1: PASS (4/4). Practical limit: not reached at any budget (0/4), so the simple uniform τ is the recommendation.** CYC is cheaper in all 30 seeds at every
budget. The result matches the expectation written before the run: a saving of 0.2–0.8 %, with the interval closest to 0 at 60 % (D202).

![CYC against UNI](figures/phase8_02_cyc_uni.png)

## 2. Results by budget

Budgets are shares of **$362,676**, the average on-hand and on-order stock of the unconstrained aware NV at unit cost (D195). Mean of 30 seeds [H].

| Budget | Method | **Cost, write-off 0 %** | **Cost, write-off 50 %** | Fill rate | CSL | Budget used |
|---|---|---|---|---|---|---|
| 60 % ($217,606) | UNI | 158,968 | 180,381 | 93.51 % | 89.63 % | $217,604 |
| | PROP | 189,038 | 215,969 | 91.80 % | 88.55 % | $217,603 |
| | ABC-first | 479,136 | 504,157 | 70.04 % | 54.45 % | $217,603 |
| | CYC | 157,809 | 178,669 | 93.60 % | 89.52 % | $217,604 |
| | CYC-MIN | 157,824 | 178,702 | 93.59 % | 89.51 % | $217,604 |
| 70 % ($253,873) | UNI | 107,305 | 135,684 | 96.74 % | 95.04 % | $253,871 |
| | PROP | 121,830 | 155,554 | 95.96 % | 94.37 % | $253,871 |
| | ABC-first | 413,068 | 445,304 | 75.14 % | 58.43 % | $253,871 |
| | CYC | 106,464 | 134,256 | 96.79 % | 95.06 % | $253,871 |
| | CYC-MIN | 106,443 | 134,235 | 96.79 % | 95.06 % | $253,871 |
| 80 % ($290,141) | UNI | 85,392 | 122,228 | 98.34 % | 97.69 % | $290,139 |
| | PROP | 91,061 | 132,390 | 98.06 % | 97.36 % | $290,139 |
| | ABC-first | 229,785 | 267,537 | 87.25 % | 75.74 % | $290,139 |
| | CYC | 84,943 | 121,131 | 98.37 % | 97.71 % | $290,139 |
| | CYC-MIN | 84,943 | 121,131 | 98.37 % | 97.71 % | $290,139 |
| 90 % ($326,408) | UNI | 78,505 | 125,721 | 99.13 % | 98.88 % | $326,406 |
| | PROP | 79,961 | 129,624 | 99.07 % | 98.78 % | $326,407 |
| | ABC-first | 152,672 | 199,721 | 93.39 % | 86.96 % | $326,407 |
| | CYC | 78,221 | 124,757 | 99.15 % | 98.90 % | $326,406 |
| | CYC-MIN | 78,221 | 124,757 | 99.15 % | 98.90 % | $326,406 |
| none | UNI = NV | 78,863 | 137,106 | 99.53 % | 99.44 % | $362,676 |
| | CYC | 78,614 | 135,457 | 99.52 % | 99.43 % | $360,501 |

- **Every method spent the same money.** On average $1.4–2.3 of the budget stayed unused per review, at most about $20. No method looks cheaper because it bought less.
- **The budget was never exceeded** by an order in 36,720 budget-limited weekly orders (six methods, four budgets, 30 seeds, 51 reviews). Existing stock was never above the budget either, so the "order nothing" rule was
  not used. It would matter if the budget were cut during the year, which was not tested.
- **PROP costs 18.9 / 13.5 / 6.6 / 1.9 % more than UNI; ABC-first costs 201 / 285 / 169 / 94 % more.** Both are clear at every budget (intervals far from 0). ABC-first
  fails **in the extreme form tested here**: class B gets nothing before every A item has its full target. **This does not show that ABC
  prioritisation is wrong in general.** A milder form, such as a somewhat higher service level for class A, was not tested.
- **At a 50 % write-off CYC saves more** (−$965 to −$1,712, or 0.8–1.1 %), although the optimiser ignores write-off. Report-only; it does not change the practical verdict.

![cost by budget](figures/phase8_01_cost.png)

*ABC-first is left out (off the scale). CYC-MIN would hide CYC. PROP without a budget is UNI by construction.*

## 3. Where the gain comes from

With the old cost formula, UNI is already the best split (tested). Any gain of CYC therefore comes from its new formula, which counts lost units per order cycle.

| Budget | CYC − UNI, write-off 0 % | CYC − UNI, write-off 50 % |
|---|---|---|
| none (the formula alone) | −249 (−326 to −178), −0.32 % | −1,649 (−1,901 to −1,430), −1.20 % |
| 90 % | −284 (−371 to −195), −0.36 % | −965 (−1,188 to −763), −0.77 % |
| 80 % | −449 (−573 to −320), −0.53 % | −1,097 (−1,376 to −867), −0.90 % |
| 70 % | −840 (−1,059 to −624), −0.78 % | −1,428 (−1,689 to −1,174), −1.05 % |
| 60 % | −1,159 (−1,830 to −448), −0.73 % | −1,712 (−2,261 to −1,179), −0.95 % |

- **The formula alone is worth $249 without a budget**, because it asks for slightly less stock. At 90 % the gain is about the same. Below
  that the split itself starts to matter, but the total stays near $1k in 44 weeks.
- **Why so little:** nearly all items face the same trade-off per dollar, because holding and shortage costs are both proportional to price. The common τ is therefore already close to the best split.

## 4. What one more dollar of budget is worth

The shadow price is the weekly saving the formula expects from one more dollar of budget (CYC, mean over reviews and seeds). The last column is
**post-hoc**: the cost difference between two budgets in the simulation, per dollar and week.

| Budget | Shadow price (cents per dollar and week) | Range over reviews and seeds | Common τ of UNI | Saved in the simulation, up to the next budget |
|---|---|---|---|---|
| 60 % | 8.3 | 5.3–11.3 | 0.832 | **3.2** (60 → 70 %) |
| 70 % | 3.9 | 2.2–5.9 | 0.918 | **1.3** (70 → 80 %) |
| 80 % | 1.6 | 0.7–2.7 | 0.961 | **0.4** (80 → 90 %) |
| 90 % | 0.5 | 0.1–1.1 | 0.982 | **0.0** (90 % → none) |

- **The shadow price promises too much.** The real saving lies below even the lower of the two shadow prices around it, in all four steps.
  One known reason is the formula: it overstates the value of most units by 0–33 % (D193). Other possible reasons, such as forecasts with too much weight on high demand, were not separated.
- **So use it to compare weeks or budgets, not as an amount of money.** The split hardly suffers, because an error shared by all items cancels out.
- **Money is tightest in August, not December.** With a fixed budget the shadow price at 60 % peaks at 11 cents in early August and is lowest, 5 cents, in mid-December.
- **Hypothesis for Phase 10, not a recommendation (post-hoc, D210): a somewhat smaller budget costs nothing.** Figures of CYC; UNI gives the same picture (D247). No limit against 90 %: **+$393 (−439 to +1,206)** without write-off, a tie; **+$10,700 (+9,369 to +11,941)** at 50 %.
  With 50 % write-off, 80 % is the cheapest level tested and beats 90 % by $3,626 (1,816 to 5,348). This echoes Phases 6 and 7: NV holds too much when old stock loses value.

![shadow price and stock](figures/phase8_04_shift.png)

## 5. Who loses stock as the budget shrinks

Stock on hand and in transit at 60 %, as a share of UNI without a budget:

| Weekly demand class (causal labels) | UNI | CYC | Fill rate UNI | Fill rate CYC |
|---|---|---|---|---|
| Smooth | 58.3 % | 58.7 % | 93.86 % | 94.06 % |
| Intermittent | 52.7 % | 52.1 % | 92.37 % | 92.20 % |
| Erratic | 49.2 % | 48.4 % | 93.01 % | 92.46 % |
| Lumpy | 45.4 % | 43.6 % | 90.69 % | 89.82 % |

- **Irregular items give up the most under both rules.** Their high targets are mostly buffer for rare peaks. CYC moves a little more: at 60 % it takes $520 from class C
  and $329 from class B and gives $837 to class A. As expected (D202), slow, lumpy and dormant items pay for it.
- **Service per category stays close.** At 60 %, UNI serves 93.7 % of units in FOODS, 92.9 % in HOBBIES and 93.3 % in HOUSEHOLD; CYC 93.8 / 92.8 / 93.4 %. From 70 % on
  UNI and CYC differ by less than 0.1 points in every category.

![service per category](figures/phase8_03_service.png)

### Regular items left without stock

Average number of items per review that end the review with nothing on hand or on order, among about 2,600 non-dormant items with an expected demand of at least one unit a week:

| Budget | UNI | PROP | ABC-first | CYC | CYC-MIN |
|---|---|---|---|---|---|
| 60 % | 0 | 0 | 1,481 | 0.9 | 0.9 |
| 70 % | 0 | 0 | 1,015 | 0 | 0 |
| 80 % | 0 | 0 | 675 | 0 | 0 |
| 90 % | 0 | 0 | 230 | 0 | 0 |

**The feared drawback of the optimiser, giving up whole items, does not appear.** At 60 % it affects at most three items in any review.

### CYC-MIN: a 95 % floor for every category

| Budget | Reviews where 95 % did not fit | Floor applied, mean (lowest) | CYC-MIN − CYC, write-off 0 % (post-hoc interval) |
|---|---|---|---|
| 60 % | 100 % | 91.0 % (87.7 %) | +15 (−104 to +137) |
| 70 % | 15 % | 94.9 % (93.8 %) | −21 (−60 to +13) |
| 80 %, 90 % | 0 % | 95.0 % | 0, identical to CYC |

**The floor costs nothing and changes almost nothing,** because CYC already treats the categories alike. At 60 % it cannot be promised in any week.
The floor is an *expected* share of value by the formula; the fill rates above are units served in the simulation.

### A deliberately wrong solver (teaching only)

**CYC-greedy is not a competitor and says nothing about the value of optimisation (D199).** It uses the same costs as CYC but looks only one unit ahead and stops at an item whose next unit has no
gain. Fast items that start at zero never get their first unit, because one unit cannot protect against a whole week of demand. Its cost is 110–346 % above CYC, and 52 % above even without a budget.
The lesson: with this cost, a solver must be able to buy several units at once.

## 6. Limitations

1. **The formula is an approximation.** On synthetic items it is over the M1 limit (32.6 % error of a unit's value, limit 20 %) and within M2 (0.51 % of extra cost, limit 1 %). No
   third formula was tried (D193). Section 4 shows the consequence for the shadow price.
2. **Same demand year as Phases 6 and 7.** With another year, cost structure or lead-time distribution the 0.4–0.8 % could differ.
3. **Holding and shortage costs are proportional to price.** With real margins per item, shelf-life or goodwill, items would differ more and an optimiser could gain more. This was not tested.
4. **A fixed budget for the whole year,** on hand and on order at the last known price. Payment terms, seasonal budgets, supplier minimums and pack sizes are not modelled.
5. **Order lines ($0.20) are charged but not optimised.** All methods use plain (R, S); the reorder point of Phase 6 was left out on purpose.
6. **The optimiser looks one cycle ahead** and does not plan for the season.
7. **Observed sales, not demand.** Service levels are optimistic.

## 7. For the app (Phase 9)

- Offer a **budget slider that moves one common service level** (UNI). It can be explained in one sentence and recomputed at once.
- Show the resulting τ, the fill rate per category and the cost next to it. Show the shadow price at most as low / medium / high, not in dollars.
- Do not suggest a budget level. The 90 % and 80 % observations are untested hypotheses (D210).
- Do not offer ABC-first in the strict form tested. CYC can stay in the reports.

## 8. Review answers (D212–D214)

1. **Why recommend UNI although A1 passes?** The interval asks whether the difference is non-zero. The 1 % rule asks whether it is worth acting on.
2. **Why is UNI close to optimal?** Price cancels, so one τ is optimal for all items: exactly with the old cost formula, nearly with the new one. Different margins, write-off per
   category, line costs or shelf limits would break this.
3. **Why is the split good although the shadow price is too high?** The split needs only the right ranking of the units. An inflation that is roughly common to all items is absorbed by the multiplier.
4. **Why does ABC-first fail so badly?** The last unit of an A item is almost never needed, while the first unit of a C item often sells.
5. **Should the store cut 10 % of its stock?** Not yet. Test it on unseen data first, then pilot it on a small group of items.

## 9. Checks, deviations and reproduction

**Regression gates, all exact (D203):** S of the aware NV on 155,225 item-reviews; coverage of 14 / 17 / 21 days against Phase 7 (72 cells) and of 7 / 14 days against Phase 6 (36 cells);
197,825 seven-day quantiles against Phase 5; all 11 item quantities of unconstrained UNI against Phase 7 for 3,049 items and 30 seeds. 840 simulations with 932 million item-days passed the
ledger and cost checks. The A1 numbers were recomputed from the item table with separate code and another bootstrap seed: same differences, intervals within $31.

**Deviations and fixes, none changes a rule or a value:**

1. *Before the run:* the trace first stored the ordering key of UNI, PROP and ABC as a "shadow price". It is not money for them. The column is now filled only for the cost-based methods, and UNI's key is reported as its common τ. Found by the integration test.
2. *After the run:* figures 1, 3 and 4 were redrawn from the saved tables, because ABC-first and CYC-MIN hid the other lines. Figure 4 gained the post-hoc line of section 4.
3. The post-hoc intervals in sections 4 and 5 are not in the saved tables. Section 4 uses the registered bootstrap, section 5 the separate one.
4. Negative marginal losses, set to 0 (D194): about 3 in 10 million unit steps.

```bash
python -m dfio allocate                 # ~10 min with 2 workers; needs the outputs of Phases 5-7
python -m dfio allocate --figures-only  # redraw the figures
python -m dfio check-loss               # the check of the formula
```
