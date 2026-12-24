# Phase 7 — Business simulation and stress test (store CA_1)

**Question: do the Phase 6 policy conclusions survive late deliveries and demand shocks?**

**Answer: yes for the two registered comparisons, when old stock keeps its value.** With random lead times and a planner who does not
expect them, the cost-based target (NV) costs less than the uniform 95 % target (U95), and a reorder point (RSS) costs less than NV,
in all three demand scenarios. **R1 passes 3/3 and R2 passes 3/3.**

**The size of R1 depends on the planner, and its sign on the write-off.** NV − U95, base demand, 95 % interval [H]:

| | Write-off 0 % | Write-off 50 % |
|---|---|---|
| Both unaware of late deliveries (R1 as registered) | **−$25.6k** (−29.5 to −21.8) | −$4.5k (−8.7 to −0.3) |
| Both aware (report-only) | **−$12.2k** (−15.5 to −9.0) | **+$13.0k** (+9.0 to +16.8) |

Once both plan for late deliveries, less than half of the gap remains, and **it reverses when stock older than 91 days loses half its cost**.

> **Phase 7 closed 2026-12-24 (D183–D189).** Reporting changes only; no new simulation, R1 and R2 unchanged.

> **Read this first.** This is a **stress test on the demand year already used in Phase 6, not independent confirmation**. Lead times,
> shocks and costs are hypothetical **[H]**. Demand is observed (censored) sales, so service is optimistic. RSS+WO50 was **selected after
> seeing Phase 6**. The intervals resample items and lead-time seeds. They do **not** cover another year, a wrong lead-time distribution, or
> the shock draw: **each shock is a single fixed random path** (D173).

**Holdout.** The Phase 7 run did **not read** holdout sales (d_1914–d_1941). The calendar and prices up to **d_1927** were read as known in advance [H],
because the last two reviews forecast up to 28 days ahead. No forecast or policy was fitted or selected on holdout sales in any phase, but the Phase 2 analysis
and the ABC and demand-class labels used the full history, and some earlier pass/fail checks use those labels
([list](#where-labels-from-the-full-history-enter-a-rule)). R1 and R2 do not.

Rules D157–D175 were committed before any code, D176 before the run. There was one real run and nothing was tuned afterwards.

## One page for a store manager

*All dollar figures are model results under assumed costs, not savings you can expect.*

- **What was tested.** A computer replayed 44 weeks of your store with four ways of ordering. One delivery in five came late (3 or 7
  days). In two of the replays, demand jumped or dropped by 30 % for four weeks.
- **Late deliveries hurt more than the demand jump.** With the usual 95 % target, late trucks doubled the cost of empty shelves. The
  four-week jump added about a quarter as much cost as the late trucks.
- **A deeper buffer is the better protection, if the goods keep.** It cut lost sales by two thirds, and needs about $69k more stock on hand.
  Its cost advantage is about half as large once both ways of ordering plan for late trucks.
- **For goods that lose value with age, a deep buffer is not a safe choice.** If your deliveries are often late, first plan the order
  for late trucks. With that done, the leaner 95 % target was cheaper than the deep buffer when old stock lost half its value.
- **Do not place an order line for every small top-up.** Waiting until stock reaches a trigger level cut order lines by a third and was
  cheaper in every case tested. It leaves slightly more empty shelves.
- **Order lightly for items that have stopped selling.** This helped most when old stock loses value.
- **What this cannot tell you:** how often your trucks are really late, what next year looks like, or how much you would save.

## 1. Registered criteria (D165)

Unaware planner, random lead time, write-off 0 %, USD over 308 days [H]. Two-way bootstrap over items and seeds, 2,000 resamples.

| Criterion | Demand | Difference in cost (95 % interval) | Result |
|---|---|---|---|
| **R1**: NV − U95 | Base | −25,566 (−29,548 to −21,847) | ✅ |
| **R1**: NV − U95 | +30 % | −28,801 (−32,705 to −25,016) | ✅ |
| **R1**: NV − U95 | −30 % | −25,506 (−29,443 to −21,681) | ✅ |
| **R2**: RSS − NV | Base | −3,229 (−3,717 to −2,718) | ✅ |
| **R2**: RSS − NV | +30 % | −2,904 (−3,372 to −2,423) | ✅ |
| **R2**: RSS − NV | −30 % | −3,191 (−3,682 to −2,677) | ✅ |

**R1: PASS (3/3). R2: PASS (3/3).** In every scenario the difference is below 0 in all 30 seeds.

- **Neither was a blind test.** D168 expected R1 to pass and called R2 less certain.
- **R1 is large partly because U95 is badly prepared here.** The gap is $7.2k with a fixed lead time, $25.6k with an unaware
  planner, and $12.2k when both plan for late deliveries. NV's deep buffer covers late deliveries by accident. Once both plan for them, its extra stock
  mostly attracts write-off: at 50 %, NV pays $25.2k more write-off than U95, which turns −$12.2k into +$13.0k.

The same comparison when both planners are aware (report-only, not part of R1):

| NV − U95, both aware | Write-off 0 % | Write-off 50 % |
|---|---|---|
| Base | −12,193 (−15,492 to −8,989) | +13,037 (+8,977 to +16,806) |
| +30 % | −15,236 (−18,635 to −12,029) | +10,953 (+6,896 to +14,990) |
| −30 % | −12,633 (−16,058 to −9,279) | +12,550 (+8,597 to +16,267) |

- **R2 got narrower, as feared:** $5.4k with a fixed lead time, $3.2k with late deliveries. RSS postpones orders, so a late delivery finds
  it with less stock. For an aware planner the gap is back to $5.8k.

![criteria](figures/phase7_01_criteria.png)

## 2. Scenario results, unaware planner

Mean of 30 lead-time seeds, USD over 308 days [H]. In-transit stock is reported separately and is not charged holding (D172).

| Demand | Policy | **Cost, write-off 0 %** | **Cost, write-off 50 %** | Fill rate | CSL | Turnover | On hand at cost | In transit at cost |
|---|---|---|---|---|---|---|---|---|
| Base | U95 | 107,842 | 137,898 | 96.69 % | 95.45 % | 23.6 | $147.2k | $72.9k |
| Base | NV | 82,275 | 133,437 | 98.90 % | 98.83 % | 16.5 | $215.8k | $74.6k |
| Base | RSS | 79,046 | 125,672 | 98.51 % | 97.90 % | 17.5 | $203.0k | $74.3k |
| Base | RSS+WO50 | 78,510 | 118,438 | 98.46 % | 97.82 % | 18.2 | $194.8k | $74.4k |
| +30 % | U95 | 115,126 | 146,166 | 96.39 % | 95.15 % | 23.4 | $152.2k | $74.9k |
| +30 % | NV | 86,324 | 139,582 | 98.77 % | 98.66 % | 16.3 | $223.7k | $76.8k |
| +30 % | RSS | 83,420 | 131,928 | 98.37 % | 97.72 % | 17.3 | $210.6k | $76.5k |
| +30 % | RSS+WO50 | 82,957 | 124,305 | 98.31 % | 97.64 % | 18.0 | $201.8k | $76.6k |
| −30 % | U95 | 107,373 | 137,215 | 96.62 % | 95.47 % | 23.0 | $146.6k | $70.8k |
| −30 % | NV | 81,867 | 132,895 | 98.88 % | 98.82 % | 16.1 | $215.0k | $72.4k |
| −30 % | RSS | 78,676 | 124,978 | 98.46 % | 97.87 % | 17.1 | $201.8k | $72.1k |
| −30 % | RSS+WO50 | 78,104 | 117,939 | 98.41 % | 97.80 % | 17.7 | $194.0k | $72.2k |

### Late deliveries flatter the stock on hand

| Policy | Lead time | Holding | Stockout | Ordering | On hand | In transit | On hand + in transit |
|---|---|---|---|---|---|---|---|
| U95 | always 7 days | 32,284 | 28,903 | 18,498 | $153.0k | $66.2k | $219.3k |
| U95 | random | 31,051 | 58,364 | 18,426 | $147.2k | $72.9k | $220.1k |
| NV | always 7 days | 47,052 | 7,298 | 18,171 | $223.0k | $67.0k | $290.1k |
| NV | random | 45,520 | 18,601 | 18,155 | $215.8k | $74.6k | $290.3k |
| RSS | always 7 days | 44,320 | 10,961 | 11,883 | $210.1k | $66.9k | $276.9k |
| RSS | random | 42,815 | 24,400 | 11,832 | $203.0k | $74.3k | $277.2k |
| RSS+WO50 | always 7 days | 42,597 | 11,844 | 11,934 | $201.9k | $66.9k | $268.8k |
| RSS+WO50 | random | 41,095 | 25,534 | 11,881 | $194.8k | $74.4k | $269.2k |

Late deliveries appear to free $6–7k of stock for every policy. **They do not:** the stock is on the road instead of in the store, and
the sum of both is almost unchanged. Cash moves from the shelf to the truck; working capital that is paid at ordering does not fall.

### Lead time and shock, separately

Change in total cost against Phase 6, write-off 0 % [H]:

| Policy | Phase 6 (L = 7, base) | Random lead time | +30 % only | +30 % and random | −30 % only | −30 % and random |
|---|---|---|---|---|---|---|
| U95 | 79,684 | +28,157 | +6,828 | +35,441 | +32 | +27,688 |
| NV | 72,521 | +9,754 | +3,456 | +13,803 | −327 | +9,346 |
| RSS | 67,164 | +11,883 | +3,774 | +16,257 | −303 | +11,513 |
| RSS+WO50 | 66,374 | +12,135 | +3,888 | +16,582 | −270 | +11,729 |

- **Late deliveries cost more than the +30 % shock** for every policy: about 4 times as much for U95 and 3 times for the others.
- **Little amplification.** Both together cost roughly the sum of the two. The strong amplification expected for a single fast item does not
  show in the store total over 308 days; the shock covers only four of the 44 weeks.
- **The −30 % shock is nearly free at store level.** Lower sales save about as much as the later shortages cost. After the shock the
  forecasts are too low, and the share of lost units stays above the base scenario for about nine weeks (figure below).

![shock path](figures/phase7_04_shock_path.png)

## 3. Write-off at 50 %

Difference in total cost when stock older than 91 days loses half its cost [H], with 95 % intervals. Report-only.

| Demand | Planner | NV − U95 | RSS − NV | RSS+WO50 − RSS | RSS+WO50 − U95 |
|---|---|---|---|---|---|
| Base | unaware | −4,461 (−8,716 to −298) | −7,766 (−8,423 to −7,057) | −7,234 (−8,544 to −5,911) | −19,460 (−23,201 to −15,719) |
| +30 % | unaware | −6,583 (−11,109 to −2,352) | −7,654 (−8,316 to −6,924) | −7,623 (−9,012 to −6,244) | −21,860 (−25,696 to −18,096) |
| −30 % | unaware | −4,320 (−8,624 to −150) | −7,917 (−8,600 to −7,196) | −7,040 (−8,324 to −5,683) | −19,277 (−23,047 to −15,517) |
| Base | aware | +13,037 (+8,977 to +16,806) | −11,058 (−11,707 to −10,352) | −8,747 (−10,316 to −7,164) | −6,768 (−10,179 to −3,350) |
| +30 % | aware | +10,953 (+6,896 to +14,990) | −10,737 (−11,398 to −10,047) | −9,187 (−10,758 to −7,605) | −8,970 (−12,383 to −5,561) |
| −30 % | aware | +12,550 (+8,597 to +16,267) | −11,335 (−12,021 to −10,660) | −8,399 (−9,892 to −6,840) | −7,184 (−10,728 to −3,767) |

- **The expectation written before the run was wrong for the unaware planner (D185).** D168 expected NV to lose to U95 at 50 %. It does with a fixed lead time (+$14.2k) and
  with an aware planner (+$11.0k to +$13.0k), **but not with an unaware one** (−$4.3k to −$6.6k). There U95 loses
  so many sales to late deliveries that its smaller write-off no longer compensates.
- **The suggested wider gap with −30 % demand did not appear:** NV loses by $13.9k instead of $14.2k with a fixed lead time, and by $12.6k instead of
  $13.0k with an aware planner.
- **The unaware result is fragile.** In the base and −30 % scenarios the intervals almost touch 0, and NV is cheaper in only 18 of 30 seeds.
- *Post-hoc:* NV and U95 break even at a write-off of about 17 % with a fixed lead time (Phase 6), 61 % for an unaware planner and 24 % for an
  aware one (base demand, point estimates).
- **RSS+WO50 is the cheapest policy in every row at both write-off rates.** It was chosen after seeing Phase 6 on the same demand, so this
  is not evidence that it would win on new data. Without write-off its lead over RSS is small, $0.5–0.9k, and for +30 % with an unaware
  planner the interval includes 0 (−$891 to +$77).

## 4. Aware against unaware

Aware minus unaware, 95 % intervals. The extra stock is shown next to every gain (D174).

| Demand | Policy | Extra on hand at cost | Extra in transit | Fill rate | CSL | Cost, write-off 0 % | Cost, write-off 50 % |
|---|---|---|---|---|---|---|---|
| Base | U95 | +$18.1k (17.0 to 19.3) | +$0.9k | +1.20 pp | +1.56 pp | −16,785 (−19,177 to −14,602) | −13,829 (−16,197 to −11,590) |
| Base | NV | +$33.5k (31.4 to 35.8) | +$0.4k | +0.63 pp | +0.61 pp | −3,412 (−5,197 to −1,778) | +3,669 (+1,752 to +5,513) |
| Base | RSS | +$31.2k (29.1 to 33.4) | +$0.5k | +0.74 pp | +0.86 pp | −5,945 (−7,757 to −4,234) | +377 (−1,594 to +2,286) |
| Base | RSS+WO50 | +$30.0k (27.9 to 32.3) | +$0.5k | +0.74 pp | +0.86 pp | −6,316 (−8,148 to −4,590) | −1,136 (−3,069 to +778) |
| +30 % | U95 | +$18.5k (17.3 to 19.7) | +$0.9k | +1.26 pp | +1.58 pp | −18,042 (−20,373 to −15,882) | −14,953 (−17,316 to −12,725) |
| +30 % | NV | +$34.2k (32.0 to 36.5) | +$0.5k | +0.69 pp | +0.68 pp | −4,477 (−6,284 to −2,864) | +2,584 (+657 to +4,386) |
| +30 % | RSS | +$31.9k (29.8 to 34.1) | +$0.6k | +0.78 pp | +0.91 pp | −6,910 (−8,751 to −5,222) | −499 (−2,503 to +1,332) |
| +30 % | RSS+WO50 | +$30.8k (28.6 to 33.1) | +$0.6k | +0.79 pp | +0.93 pp | −7,340 (−9,184 to −5,664) | −2,063 (−4,059 to −228) |
| −30 % | U95 | +$17.7k (16.7 to 18.9) | +$0.8k | +1.19 pp | +1.51 pp | −16,220 (−18,505 to −14,058) | −13,222 (−15,544 to −10,988) |
| −30 % | NV | +$32.9k (30.8 to 35.0) | +$0.4k | +0.63 pp | +0.61 pp | −3,347 (−5,109 to −1,739) | +3,648 (+1,791 to +5,434) |
| −30 % | RSS | +$30.6k (28.6 to 32.8) | +$0.5k | +0.75 pp | +0.88 pp | −5,965 (−7,779 to −4,325) | +230 (−1,709 to +2,048) |
| −30 % | RSS+WO50 | +$29.5k (27.5 to 31.7) | +$0.5k | +0.76 pp | +0.89 pp | −6,322 (−8,136 to −4,693) | −1,129 (−3,055 to +717) |

- **Without write-off, planning for late deliveries pays for every policy.** It is worth most for U95 (−$16k to −$18k, for about $18k more stock)
  and least for NV (−$3.3k to −$4.5k, for $33–34k more stock), which already had a deep buffer.
- **With 50 % write-off it pays clearly only for U95.** For NV it costs $2.6–3.7k *more*; for RSS there is no clear difference. RSS+WO50
  gains $1–2k, clearly only with +30 %.
- **An aware planner knows the true lead-time distribution.** A real one would have to estimate it, so these gains are an upper reference.

| Demand | Policy | **Cost, write-off 0 %** | **Cost, write-off 50 %** | Fill rate | CSL | Turnover | On hand at cost | In transit at cost |
|---|---|---|---|---|---|---|---|---|
| Base | U95 | 91,057 | 124,069 | 97.89 % | 97.02 % | 21.3 | $165.3k | $73.8k |
| Base | NV | 78,863 | 137,106 | 99.53 % | 99.44 % | 14.3 | $249.3k | $75.0k |
| Base | RSS | 73,101 | 126,048 | 99.25 % | 98.76 % | 15.2 | $234.2k | $74.8k |
| Base | RSS+WO50 | 72,194 | 117,301 | 99.20 % | 98.69 % | 15.9 | $224.8k | $74.9k |
| +30 % | U95 | 97,083 | 131,213 | 97.65 % | 96.73 % | 21.1 | $170.7k | $75.9k |
| +30 % | NV | 81,847 | 142,166 | 99.46 % | 99.34 % | 14.2 | $257.9k | $77.3k |
| +30 % | RSS | 76,510 | 131,429 | 99.15 % | 98.64 % | 15.1 | $242.5k | $77.1k |
| +30 % | RSS+WO50 | 75,617 | 122,243 | 99.10 % | 98.56 % | 15.7 | $232.6k | $77.2k |
| −30 % | U95 | 91,153 | 123,994 | 97.81 % | 96.98 % | 20.8 | $164.4k | $71.6k |
| −30 % | NV | 78,520 | 136,544 | 99.51 % | 99.43 % | 14.0 | $247.8k | $72.8k |
| −30 % | RSS | 72,711 | 125,209 | 99.21 % | 98.75 % | 14.9 | $232.5k | $72.6k |
| −30 % | RSS+WO50 | 71,782 | 116,810 | 99.17 % | 98.69 % | 15.5 | $223.5k | $72.7k |

![frontier](figures/phase7_02_frontier.png)

## 5. Worst seeds (descriptive only)

Mean of the 3 most expensive of 30 seeds (D167). The common set is the same for all policies in a demand scenario: seeds 7, 10, 15 for base and
−30 %, seeds 7, 11, 15 for +30 %.

| Planner | Demand | Policy | Mean, 0 % | Own worst 3, 0 % (seeds) | Common worst 3, 0 % | Mean, 50 % | Common worst 3, 50 % | Fill rate, common worst 3 |
|---|---|---|---|---|---|---|---|---|
| unaware | Base | U95 | 107,842 | 135,095 (7, 15, 10) | 135,095 | 137,898 | 165,161 | 95.02 % |
| unaware | Base | NV | 82,275 | 93,852 (7, 15, 10) | 93,852 | 133,437 | 144,958 | 98.12 % |
| unaware | Base | RSS | 79,046 | 92,803 (7, 15, 10) | 92,803 | 125,672 | 139,378 | 97.58 % |
| unaware | Base | RSS+WO50 | 78,510 | 92,368 (7, 15, 10) | 92,368 | 118,438 | 132,242 | 97.52 % |
| unaware | +30 % | U95 | 115,126 | 139,422 (7, 15, 10) | 139,246 | 146,166 | 170,292 | 94.95 % |
| unaware | +30 % | NV | 86,324 | 97,984 (7, 11, 21) | 97,392 | 139,582 | 150,594 | 98.05 % |
| unaware | +30 % | RSS | 83,420 | 96,205 (7, 11, 15) | 96,205 | 131,928 | 144,671 | 97.54 % |
| unaware | +30 % | RSS+WO50 | 82,957 | 95,791 (7, 11, 15) | 95,791 | 124,305 | 137,097 | 97.48 % |
| unaware | −30 % | U95 | 107,373 | 135,453 (7, 15, 10) | 135,453 | 137,215 | 165,288 | 94.86 % |
| unaware | −30 % | NV | 81,867 | 94,009 (15, 7, 10) | 94,009 | 132,895 | 144,962 | 98.06 % |
| unaware | −30 % | RSS | 78,676 | 93,144 (15, 7, 10) | 93,144 | 124,978 | 139,378 | 97.47 % |
| unaware | −30 % | RSS+WO50 | 78,104 | 92,700 (15, 7, 10) | 92,700 | 117,939 | 132,469 | 97.41 % |
| aware | Base | U95 | 91,057 | 110,192 (7, 15, 10) | 110,192 | 124,069 | 143,187 | 96.71 % |
| aware | Base | NV | 78,863 | 83,381 (7, 15, 25) | 83,183 | 137,106 | 141,350 | 99.22 % |
| aware | Base | RSS | 73,101 | 79,193 (7, 15, 10) | 79,193 | 126,048 | 132,091 | 98.82 % |
| aware | Base | RSS+WO50 | 72,194 | 78,366 (7, 15, 10) | 78,366 | 117,301 | 123,432 | 98.77 % |
| aware | +30 % | U95 | 97,083 | 114,833 (7, 11, 15) | 114,833 | 131,213 | 148,942 | 96.59 % |
| aware | +30 % | NV | 81,847 | 88,044 (7, 11, 21) | 86,864 | 142,166 | 147,072 | 99.13 % |
| aware | +30 % | RSS | 76,510 | 83,908 (7, 11, 21) | 83,039 | 131,429 | 137,856 | 98.72 % |
| aware | +30 % | RSS+WO50 | 75,617 | 82,889 (7, 11, 21) | 82,143 | 122,243 | 128,673 | 98.67 % |
| aware | −30 % | U95 | 91,153 | 111,326 (7, 15, 10) | 111,326 | 123,994 | 144,143 | 96.55 % |
| aware | −30 % | NV | 78,520 | 83,376 (7, 15, 25) | 83,257 | 136,544 | 141,210 | 99.18 % |
| aware | −30 % | RSS | 72,711 | 79,415 (7, 15, 10) | 79,415 | 125,209 | 131,860 | 98.74 % |
| aware | −30 % | RSS+WO50 | 71,782 | 78,616 (7, 15, 10) | 78,616 | 116,810 | 123,594 | 98.69 % |

- **A bad year hurts U95 most:** base demand, unaware, +25 % against its own mean. NV rises by 14 % and RSS by 17 %.
- **RSS loses most of its lead over NV in bad years:** about $1k instead of $3k.
- Three seeds are too few to say more. Seed 7, among the worst three in every scenario, has eight 14-day deliveries; the mean is about 2.6.

![seeds](figures/phase7_03_seeds.png)

**One draw per department instead of per delivery** (base demand, unaware, report-only; worst seeds ranked per policy):

| Lead time | Policy | Mean, 0 % | Worst 3 seeds, 0 % | Mean, 50 % | Worst 3 seeds, 50 % |
|---|---|---|---|---|---|
| one draw per delivery | U95 | 107,842 | 135,095 | 137,898 | 165,161 |
| one draw per delivery | NV | 82,275 | 93,852 | 133,437 | 144,958 |
| one draw per delivery | RSS | 79,046 | 92,803 | 125,672 | 139,378 |
| one draw per delivery | RSS+WO50 | 78,510 | 92,368 | 118,438 | 132,242 |
| one draw per department | U95 | 106,219 | 116,508 | 136,306 | 146,569 |
| one draw per department | NV | 81,814 | 86,732 | 133,023 | 137,824 |
| one draw per department | RSS | 78,550 | 84,178 | 125,210 | 130,722 |
| one draw per department | RSS+WO50 | 78,006 | 83,697 | 117,959 | 123,576 |

The means barely move, but the bad years look much milder because departments are not all late together. How trucks are really shared
matters for the tail, not for the ranking of the policies.

## 6. Is demand over 17 and 21 days forecast well enough?

P(demand ≤ quantile) in %, weekly reviews. 14 days: 51 reviews; 17 and 21 days: 50, because later windows would reach into the holdout.
These numbers were not used to adjust anything.

| Demand | Group | τ = 0.95: 14 / 17 / 21 days | τ = 0.99 | τ = 0.992 |
|---|---|---|---|---|
| Base | All | 95.69 / 95.55 / 95.41 | 98.88 / 98.80 / 98.75 | 99.04 / 98.98 / 98.92 |
| Base | ABC A | 94.78 / 94.37 / 93.99 | 98.44 / 98.28 / 98.12 | 98.63 / 98.49 / 98.35 |
| Base | ABC B | 95.86 / 95.83 / 95.92 | 99.08 / 99.03 / 99.01 | 99.24 / 99.19 / 99.16 |
| Base | ABC C | 96.83 / 96.95 / 96.89 | 99.29 / 99.31 / 99.37 | 99.41 / 99.45 / 99.47 |
| Base | Dormant | 96.32 / 96.38 / 96.65 | 99.27 / 99.19 / 99.18 | 99.34 / 99.31 / 99.29 |
| Base | Window touches the shock weeks | 95.62 / 95.74 / 95.47 | 98.84 / 98.79 / 98.83 | 99.02 / 98.95 / 98.98 |
| +30 % | All | 95.41 / 95.21 / 95.00 | 98.70 / 98.64 / 98.53 | 98.89 / 98.83 / 98.75 |
| +30 % | ABC A | 94.34 / 93.83 / 93.43 | 98.20 / 98.04 / 97.81 | 98.43 / 98.27 / 98.11 |
| +30 % | ABC B | 95.63 / 95.53 / 95.52 | 98.94 / 98.91 / 98.82 | 99.12 / 99.08 / 99.02 |
| +30 % | ABC C | 96.71 / 96.85 / 96.72 | 99.17 / 99.21 / 99.26 | 99.30 / 99.37 / 99.38 |
| +30 % | Dormant | 96.34 / 96.45 / 96.72 | 99.16 / 99.14 / 99.16 | 99.32 / 99.28 / 99.23 |
| +30 % | Window touches the shock weeks | 88.83 / 89.45 / 88.54 | 95.96 / 96.39 / 95.88 | 96.44 / 96.86 / 96.47 |
| −30 % | All | 95.67 / 95.55 / 95.42 | 98.88 / 98.81 / 98.75 | 99.04 / 98.98 / 98.93 |
| −30 % | ABC A | 94.71 / 94.35 / 93.98 | 98.44 / 98.29 / 98.14 | 98.62 / 98.49 / 98.38 |
| −30 % | ABC B | 95.86 / 95.80 / 95.95 | 99.09 / 99.04 / 99.01 | 99.25 / 99.21 / 99.17 |
| −30 % | ABC C | 96.85 / 97.00 / 96.94 | 99.27 / 99.30 / 99.35 | 99.40 / 99.44 / 99.47 |
| −30 % | Dormant | 96.32 / 96.37 / 96.69 | 99.24 / 99.19 / 99.18 | 99.37 / 99.28 / 99.26 |
| −30 % | Window touches the shock weeks | 97.80 / 97.72 / 97.75 | 99.54 / 99.35 / 99.46 | 99.59 / 99.45 / 99.50 |

- **Overall coverage holds up:** 98.98 % and 98.92 % at τ = 0.992 for 17 and 21 days, against 99.04 % for 14 days.
- **Class A is weaker at 21 days.** At τ = 0.992 the misses are 2.06 times the nominal rate, just over the factor of two that Phase 6 called
  "materially below" (D139). With +30 % demand it is 2.17 times at 17 days and 2.36 at 21. The aware planner therefore runs slightly below its target
  on the best sellers. This is accepted as a limitation; nothing is recalibrated (D188).
- **During the +30 % shock coverage drops to about 96–97 %** at τ = 0.992, four times the nominal misses. No planner here anticipates the shock.

## 7. Segments

Cost in thousand USD [H], base demand, unaware planner: **write-off 0 % / 50 %**.

| Segment | U95 | NV | RSS | RSS+WO50 |
|---|---|---|---|---|
| ABC A | 79.1 / 94.9 | 55.5 / 79.7 | 55.5 / 78.9 | 55.7 / 76.5 |
| ABC B | 19.4 / 26.9 | 17.0 / 30.2 | 15.4 / 27.2 | 15.3 / 25.8 |
| ABC C | 9.4 / 16.2 | 9.9 / 23.5 | 8.1 / 19.6 | 7.5 / 16.2 |
| FOODS | 57.6 / 77.1 | 45.1 / 78.9 | 43.3 / 74.4 | 42.7 / 68.0 |
| HOBBIES | 18.6 / 20.9 | 13.0 / 16.9 | 12.5 / 16.0 | 12.6 / 15.7 |
| HOUSEHOLD | 31.6 / 39.9 | 24.2 / 37.6 | 23.2 / 35.3 | 23.2 / 34.8 |
| Weekly smooth | 76.1 / 86.1 | 55.3 / 71.2 | 54.0 / 68.7 | 53.8 / 67.1 |
| Weekly intermittent | 23.7 / 39.8 | 20.0 / 47.0 | 18.6 / 43.1 | 18.3 / 38.3 |
| Weekly erratic | 4.2 / 6.0 | 3.7 / 7.7 | 3.5 / 7.1 | 3.6 / 7.0 |
| Weekly lumpy | 3.8 / 5.9 | 3.2 / 7.5 | 2.9 / 6.7 | 2.9 / 6.0 |
| Item-weeks dormant at review | 5.8 / 29.6 | 7.6 / 42.2 | 6.9 / 39.3 | 6.1 / 34.6 |

- **Class C still does not reward NV:** it costs more than U95 at both write-off rates, as in Phase 6.
- **Dormant items drive the write-off:** at 50 % they carry about a third of NV's total cost. RSS+WO50 reduces that, but U95 stays cheaper on them.
- These are post-hoc cuts. ABC and weekly class labels include holdout weeks; in Phase 7 they are used only for tables like this one.

## 8. Limitations

- **Not independent.** Same store, same 44 weeks, same costs as Phase 6.
- **Scenario values are assumptions,** and nothing here says how likely they are. Lead times are drawn independently from week to week; a supplier
  with a bad month would be worse.
- **One path per shock.** The shock only scales days that already had sales and creates no new selling days (D163).
- **Too optimistic about reactions.** Forecasts see the full shocked demand, including units the store failed to sell (D169).
- **Frozen models.** Models after the shock were trained on the original series, so they never learned the shock (D164).
- **Shock residuals stay in the calibration window** until the end of the simulation and keep targets up after +30 %.
- **The cost model ignores** money tied up in transit, and Co still charges one week of holding whatever the lead time.
- **Class A is covered less well at 21 days** (section 6): 2.06 times the nominal misses at τ = 0.992. Accepted, not recalibrated (D188).
- **The holdout is not fully unseen,** see the next list.

### Where labels from the full history enter a rule

Phase 2 computed ABC classes from revenue over the last 52 full weeks of the table, and the daily and weekly demand classes (SBC) from the whole
history. Both include the holdout. No forecast or policy was fitted or selected on holdout sales, but these rules use the ABC labels:

| Rule | Phase | Checks that depend on ABC | Outcome |
|---|---|---|---|
| D61, "material" under-coverage | 3 | overall **or** any ABC class | failed at 14 days, also overall |
| D66, window calibration gate | 3b | 12 of 16 cells per model | `ses` passes; `tsb` and `ma28_dow` fail on one ABC C cell |
| **C2a** (the D66 gate for `lgbm`) | 5 | 12 of 16 cells | pass, 16/16 |
| **C4** (from D62) | 5 | 9 of 15 checks | fail, 14/15; the failed check is class C |
| D104, rehearsal stop rule | 5 | 12 of 24 cells | fired on dormant items only, not on an ABC cell |
| D119, choice of the hurdle head, condition 2 | 5 | 12 of the 20 cells | condition met; the only *selection* step the labels touch |

- **Not affected:** C1, C2b, C3, the Phase 4 comparison rule (D83), P1, P2, R1 and R2. They use all items or the dormant state, which only looks back.
  The lumpy items of FR98 in Phase 6 have their own causal label (D131).
- **SBC labels** are in no pass/fail rule. They and ABC appear in the segment tables of Phases 3 to 7.
- **Softer influence:** the Phase 2 findings that guided features and baselines came from the full history as well.
- **Measured later (D190, [label check](phase8_label_check.md)):** with causal labels only C4 would change, from FAIL to a narrow pass. The registered result stands.
- **Rule from now on (D184):** any label used for a decision must be causal, built only from data available at that time.

## 9. Implications for Phase 8

- **Budget:** it applies to stock on hand **plus on order, at cost** (D186). On-hand stock alone looks smaller exactly when deliveries are late.
- **Candidate policy: RSS with a lower target for dormant items, planned with the mixed lead-time demand.** It is not
  confirmed: that needs data not used for selection (D187). The holdout is used once, in Phase 10; a second store with everything frozen would be stronger evidence.
- **The write-off rate per category is a planner input in the app** (D189), because it can reverse the choice between NV and U95. Reports keep the uniform 0 % and 50 %.
- **Class C and dormant items first** when the budget is short: a high target pays least there. If ABC classes steer the budget, they must be rebuilt causally (D184).

## 10. Checks and reproduction

- With constant L = 7, targets, reorder points and dormant states equal Phase 6 (465,675 policy-item-reviews), as do the daily ledgers of U95 and NV
  against the saved files (1,107,918 item-days each). For RSS, Phase 6 saved no daily ledger: its ledger was compared cell by cell with the saved Phase 6 targets
  run at a fixed lead time, and its costs per item with the saved table.
- Inventory balance, arrival dates, units in transit and costs were checked in all 852 simulations.
- A separate throw-away simulator, written without pipeline code, reproduced the total cost to the cent in 16 of 16 cases tried (base demand, both planners, four
  policies, seeds 0 and 7, both write-off rates).
- The real run took about 16 minutes with 2 workers on a machine short of memory, against 7–9 estimated for 3.

```bash
python -m dfio stress                  # about 8-16 min, needs the Phase 5 model cache and the Phase 6 outputs
python -m dfio stress --figures-only
```
