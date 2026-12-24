# Phase 6 — Cost-based inventory policy (store CA_1)

**Questions: should service targets differ by item, should dormant items be stocked, and does damping the targets pay off?**

**Answer: a cost-based target beats the uniform 95 % under the base costs, but not under all of them.** Total hypothetical
cost falls by **9.0 %** (−$7.2k, 95 % CI −$8.5k to −$5.7k): **P1 passes**. The direction holds in only five of six cost
scenarios: **P2 fails**, on the low-margin one. **P1 also reverses if old stock loses value:** NV stops being cheaper once stock older
than 91 days loses about **17 %** of its cost (post-hoc, section 1). NV ties up **$223k of stock at cost instead of $153k**.
The largest further saving comes from ordering less often (−7.4 %).

> **Read this first.** Every cost is hypothetical **[H]** (`configs/costs.yaml`); the dataset has prices but no costs.
> Service is measured on observed (censored) sales, so it is optimistic (D85). One store, 44 weekly cycles (308 days).
> No forecast or policy was fitted or selected on holdout sales. The ABC and demand-class labels in the segment tables include them, but P1 and P2 do not use
> labels, and the lumpy items of FR98 are chosen with a causal label (D131, D184). The confidence intervals resample items, not years.

Rules D127–D144 were committed before any code and D145 before the first real run. Nothing was tuned afterwards.

## 1. Pre-registered criteria (D135)

| Criterion | Result |
|---|---|
| **P1** cost-based target cheaper than uniform τ = 0.95, CI entirely below 0 | ✅ **PASS**: −$7,163 (CI −8,487 to −5,706) |
| **P2** same direction in all six ± 50 % scenarios, τ\* recomputed | ❌ **FAIL: 5 of 6**. Margin − 50 %: +$263 (CI −428 to +943) |

**What P1 leaves out: write-off and working capital.** P1 was pre-registered without write-off. With it, the result reverses:

| Stock older than 91 days loses [H] | 0 % (P1) | 50 % | 100 % |
|---|---|---|---|
| NV minus U95 | **−$7,163** | **+$14,166** | **+$35,495** |

*Post-hoc, computed after the results were known:* for fixed policies the cost is linear in the share w that is lost, so NV and U95
break even at one value of w.

| | NV − U95 at w = 0 | Break-even w | 95 % CI |
|---|---|---|---|
| **All items** | −$7,163 | **16.8 %** | 13.4–20.5 % |
| FOODS | −$2,846 | 9.8 % | 6.4–13.6 % |
| HOUSEHOLD | −$2,071 | 20.1 % | 14.3–26.5 % |
| HOBBIES | −$2,246 | 65.9 % | 40.4–99.2 % |

FOODS has the least room, and food is also where old stock is most likely to lose value. The one 91-day rule is the same for all
categories; real shelf lives are not in the data. Neither policy reacts to w here.

**Working capital:** average stock at unit cost is **$153.0k for U95 and $223.0k for NV [H]**, +$70.0k or +46 %. The 25 % holding rate
already charges for it, but the store must be able to fund it.

- **P1 was partly predictable.** The Phase 5 tables already suggested it, and D136 recorded that before the run, together with
  the warning that margin − 50 % could reverse.
- **P1 is not a test of item-specific targets.** All costs in the ratio are proportional to price, so price cancels and
  τ\* = 0.9917 for every item (D129). P1 compares a uniform 0.9917 with a uniform 0.95.

## 2. Cost and service per policy

USD over 308 days [H]. All rows use the `lgbm` forecast except the last two.

| Policy | Holding | Stockout | Ordering | **Total** | Fill rate | CSL | Stock value (retail) |
|---|---|---|---|---|---|---|---|
| U95: uniform τ = 0.95 | 32,284 | 28,903 | 18,498 | **79,684** | 98.40 % | 97.31 % | $218.6k |
| **NV: cost-based τ\* = 0.9917** | 47,052 | 7,298 | 18,171 | **72,521** | 99.57 % | 99.49 % | $318.6k |
| RSS: NV with a reorder point | 44,320 | 10,961 | 11,883 | **67,164** | 99.33 % | 98.87 % | $300.1k |
| FR98: 98 % fill-rate target for lumpy items | 46,783 | 7,683 | 18,228 | **72,693** | 99.55 % | 99.45 % | $316.8k |
| DZ: nothing ordered while dormant | 44,206 | 11,173 | 18,027 | **73,405** | 99.40 % | 99.33 % | $299.4k |
| WO50: lower τ (0.930) for dormant items | 44,897 | 8,117 | 18,079 | **71,093** | 99.54 % | 99.44 % | $304.0k |
| WO100: lower τ (0.875) for dormant items | 44,660 | 8,441 | 18,070 | **71,172** | 99.52 % | 99.42 % | $302.4k |
| SM: NV with changes capped at 20 % a week | 45,904 | 11,117 | 18,431 | **75,452** | 99.42 % | 99.37 % | $310.9k |
| `ses` U95 | 37,020 | 26,428 | 17,794 | **81,242** | 98.60 % | 97.47 % | $250.7k |
| `ses` NV | 53,277 | 9,215 | 17,308 | **79,801** | 99.53 % | 99.39 % | $360.8k |

![costs](figures/phase6_01_costs.png)
![service and cost](figures/phase6_02_service_cost.png)

- **NV buys service with stock:** 46 % more stock value than U95, 73 % fewer lost units. It pays because a lost unit costs
  0.40 of its price and an extra unit held for one week only 0.0034.
- **Value of the forecast in money (post-hoc):** with the same NV rule, `lgbm` costs **$7,279 less than `ses` (−9.1 %, 95 % CI
  $5,737 to $9,006)**, from the same paired item bootstrap as P1. At τ = 0.95 the gap is $1,558 (CI 61 to 3,099). Part of the gap at
  τ\* reflects the weak tail of `ses`, mainly on dormant items (section 7).

## 3. Should targets differ by item?

Total cost [H] by segment:

| Segment | U95 | NV | RSS |
|---|---|---|---|
| ABC class A (1,248 items) | 54,022 | 46,252 | **45,101** |
| ABC class B (932) | 16,824 | 16,476 | **14,258** |
| ABC class C (869) | 8,839 | 9,793 | **7,804** |
| FOODS | 42,760 | 39,913 | **37,029** |
| HOBBIES | 13,335 | 11,090 | **10,320** |
| HOUSEHOLD | 23,589 | 21,518 | **19,814** |
| Weekly smooth (1,846) | 53,784 | 47,266 | **44,334** |
| Weekly intermittent (900) | 18,869 | 18,635 | **16,804** |
| Weekly erratic (127) | 3,656 | 3,549 | **3,262** |
| Weekly lumpy (176) | 3,374 | 3,072 | **2,763** |

- **Suggested, not established.** The gain of NV comes almost entirely from class A, and on class C it costs 11 % *more* than U95.
  This is a post-hoc cut by segment: no policy with targets per segment was pre-registered or run. The
  price-proportional ratio cannot produce such differences by itself.
- **The cost per order line separates the items.** The reorder point waits longer for cheap items. RSS is the cheapest of the three in every
  segment, with 35 % fewer order lines (19 per item against 30). Its price is service: fill rate −0.24 pp, and
  −0.96 pp on class C.
- **The fill-rate target does not pay.** On the 170 targeted items it costs 5.8 % more than NV and serves less
  (98.4 % against 99.3 %); in total +$172 (CI 28 to 359).
- **EOQ, reference only:** the median lot covers 18 days of demand (12 for class A, 30 for C), and for 96 % of the items more
  than the 7-day review period. Weekly top-ups are too frequent for most items at K = $0.20.

## 4. Should dormant items be stocked?

Cost of the item-weeks that start dormant [H]:

| Policy | Units ordered | Restart fill rate | Cost without write-off |
|---|---|---|---|
| DZ: order nothing | 0 | 87.7 % | 8,616 |
| NV: τ 0.992 | 12,919 | 99.3 % | 7,594 |
| **WO50: τ 0.930** | 2,249 | 97.5 % | **6,268** |
| WO100: τ 0.875 | 1,547 | 96.4 % | 6,340 |

Total cost of the store when stock older than 91 days loses part of its cost [H]:

| Policy | No write-off | 50 % lost | 100 % lost |
|---|---|---|---|
| U95 | 79,684 | **109,966** | **140,247** |
| NV | 72,521 | 124,132 | 175,742 |
| DZ | 73,405 | 113,568 | 153,730 |
| WO50 | **71,093** | 114,466 | 157,839 |
| WO100 | 71,172 | 113,573 | 155,974 |

- **Yes, but lightly.** Ordering nothing is not clearly worse than NV (+$0.9k, CI −0.02k to +2.0k). A lower target for dormant
  items is cheaper than both, **even without any write-off** (WO50 −$1.4k against NV, CI −1.7k to −1.1k).
- **Likely reason, not tested:** Co charges an excess unit for one cycle, because it normally shrinks next week's order. A dormant
  item places no next order, so its excess stays for many cycles.
- **With write-off, P1's conclusion reverses:** NV costs $14.2k (50 %) and $35.5k (100 %) more than U95, because NV does not
  account for the loss and only the dormant rules react to it.
- **Most stranded stock was bought before the item stopped selling.** With no dormant orders at all (DZ), 78 % of NV's
  write-off in dormant weeks remains.

## 5. Does damping the targets pay off?

**Not in the one variant tested.** Capping weekly changes at 20 % in both directions cuts the volatility of S from 0.102 to 0.086 and stock value by 2.4 %, but lost units rise
by 36 % and total cost by **$2.9k (CI 1.0k to 6.0k)**. With a shortage about 119 times as expensive as a week of
holding, slow reactions to real increases cost more here than the excess stock they avoid. Other caps, or a cap on increases or
decreases only, were not tested.

## 6. Sensitivity

Cost of NV minus cost of U95 [H], USD:

| Scenario | τ\* | P2: τ\* recomputed (95 % CI) | Planner keeps 0.9917 (95 % CI) |
|---|---|---|---|
| Margin − 50 % | 0.9840 | **+263** (−428 to +943) | **+4,104** (+3,198 to +5,004) |
| Margin + 50 % | 0.995 (clipped) | −17,993 (−20,137 to −15,710) | −18,430 (−20,414 to −16,353) |
| Holding rate − 50 % | 0.995 (clipped) | −14,561 (−16,157 to −12,867) | −14,547 (−16,002 to −13,050) |
| Holding rate + 50 % | 0.9876 | −2,339 (−3,552 to −1,107) | **+221** (−1,140 to +1,593) |
| Goodwill − 50 % | 0.9905 | −4,901 (−6,017 to −3,685) | −4,462 (−5,616 to −3,200) |
| Goodwill + 50 % | 0.9926 | −9,562 (−11,136 to −7,829) | −9,864 (−11,380 to −8,219) |

![tornado](figures/phase6_03_tornado.png)

- **Wrong cost estimates (D142): NV is still cheaper in 4 of 6 scenarios.** The risk is one-sided: overestimating the margin costs
  $4.1k (true margin half the assumed one); a true holding rate 50 % above the assumed one is about break-even.
- **Cost per order line (D141):**

| K [H] | NV | RSS | RSS − NV (95 % CI) | RSS fill rate | RSS order lines |
|---|---|---|---|---|---|
| $0.00 | 54,350 | 54,350 | 0 (identical policies) | 99.57 % | 90,855 |
| $0.20 | 72,521 | 67,164 | −5,358 (−5,675 to −5,025) | 99.33 % | 59,413 |
| $0.40 | 90,692 | 78,901 | −11,791 (−12,294 to −11,282) | 99.07 % | 52,948 |

The case for a reorder point rests on K, the least supported number in this phase.

## 7. Is τ\* = 0.992 credible? Tail coverage of `lgbm` (D139)

P(y ≤ q), on 13 backtest origins / 51 weekly reviews:

| Group | 7d, 0.99 | 7d, 0.992 | 14d, 0.99 | 14d, 0.992 |
|---|---|---|---|---|
| All items | 99.03 / 99.03 | 99.18 / 99.20 | 98.85 / 98.88 | 99.00 / 99.04 |
| ABC A | 98.85 / 98.81 | 99.09 / 99.00 | 98.52 / 98.44 | **98.72 / 98.63** |
| ABC B | 99.01 / 99.12 | 99.09 / 99.27 | 98.90 / 99.08 | 99.05 / 99.24 |
| ABC C | 99.30 / 99.27 | 99.42 / 99.40 | 99.26 / 99.29 | 99.36 / 99.41 |
| Not dormant | 99.00 / 99.02 | 99.17 / 99.18 | 98.80 / 98.84 | 98.97 / 99.01 |
| Dormant | 99.33 / 99.19 | 99.40 / 99.32 | 99.36 / 99.27 | 99.40 / 99.34 |

- **No `lgbm` cell is materially below τ** (more than twice the nominal exceedance); the worst is class A, 14d, at 1.7 times.
- **Reading P1:** the policy effectively runs at about 0.990 instead of 0.992, and at about 0.987 on class A. The gap is small.
- **`ses` is not reliable in this tail:** 14d coverage at 0.992 is 97.8 % overall and 86–87 % for dormant items. Its NV row
  therefore runs well below its nominal target.

## 8. Limitations

- **Costs are assumptions.** The results compare policies under one set of numbers and are not savings for a real store.
- **Spreading the write-off as w·c·7/91 per cycle is an [H] approximation.** It assumes that every excess unit runs the same risk
  of being stranded in every cycle; a dormant item's unit is more likely to be (D143).
- **The write-off is charged on all items, but only dormant targets react to it.** A target that accounts for ageing on slow
  movers was not tested.
- **The newsvendor ratio is approximate** with lost sales and a positive lead time, and leans towards a high S (D128).
- **The reorder-point rule looks one cycle ahead** and does not raise S to compensate. It is one rule, not an optimum.
- **RSS and the lower dormant target were not combined.** Doing so after seeing these results would need new data to confirm it.
- **Lead time is fixed** at 7 days [H].

## 9. Implications

- **When to use NV:** when stock loses little value, margins are not thin and working capital is available. Otherwise stay near U95.
- **Phase 7:** carry U95, NV, RSS and **RSS + WO50** forward. The last one is **selected after seeing Phase 6** and must be labelled so.
  Phase 7 reuses the same demand, so it is a stress test, not an independent confirmation.
- **Hypothesis, untested:** the critical ratio ignores that lost demand does not deplete stock, which biases S upward. The bias is
  probably worst for slow and lumpy class C items, where NV loses to U95.
- **Phase 8:** show the cost inputs and let the planner change them. Always show service next to cost, and flag class C and
  dormant items, where a high target pays least.

## 10. Checks and reproduction

- U95 reproduces the Phase 5 daily ledger exactly for `lgbm` and `ses` (1,107,918 item-days each). 1,862,700 saved quantiles are
  reproduced from the stored distribution parameters.
- Ledger invariants hold and daily and per-cycle costs reconcile in all 18 simulations (19,977,048 item-days).
- D145 corrects a formula in D130; a unit test found it before the first real run.

```bash
python -m dfio optimize --jobs 3               # targets, reorder points, tail coverage, EOQ: about 3 min with the Phase 5 model cache
python -m dfio simulate --policy-config        # 18 simulations, costs, comparisons: about 35 s
python -m dfio simulate --policy-config --figures-only
```
