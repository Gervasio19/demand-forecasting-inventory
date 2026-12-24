# Phase 10 — Final audit: the holdout and a second store

**Question.** Do the main results of this project repeat on data that were never used to build it? Two checks, registered before any of the code was
written ([registration](../docs/phase10_registration.md), D239–D250): the last 28 days of store CA_1, opened once, and store TX_1, never analysed before.

**Answer.** The forecast result repeats, the stock result does not, and most of the policy results do.

| Primary claim | Result | 95 % interval | Verdict |
|---|---|---|---|
| **H1** — CA_1 holdout: LightGBM has a lower 14-day error (wQL) than SES | 0.1562 against 0.1789: −0.0227 (−12.7 %) | −0.0296 to −0.0162 | **PASS** |
| **T1** — TX_1: the same | 0.1851 against 0.2108: −0.0256 (−12.2 %) | −0.0300 to −0.0215 | **PASS** |
| **T2** — TX_1: LightGBM needs less stock than SES at equal fill rate | τ 0.95, units: 2.3 % less; τ 0.95, value: **0.1 % more** | −3.6 % to +6.8 % (units) | **FAIL** |

- **T2 fails.** On CA_1 the saving at τ 0.95 was 7.8 % (5.7–10.3). On TX_1 it is 2.3 % with an interval that contains 0, and in value it is just below 0. The saving of CA_1
  must not be quoted as a general result.
- **Secondary tests:** S1, S2a, S2b, S3a, S3b, S4, S5 and S7 are confirmed. **S6 is not:** on TX_1 a 90 % budget is not equivalent to no budget, it is slightly cheaper.
- **Nothing was changed after the results:** no model, policy, threshold or app rule.

All costs, lead times and budgets are hypothetical **[H]**. Every difference is A minus B; for errors and costs a negative value means that A is better. PASS = the interval lies on
the registered side of 0. A tie is not a pass.

## 1. Before the holdout was opened

- **CA_1 reproduces.** After the code changes every table of Phases 3 to 8 was computed again and is identical to the saved one. Six models trained again from
  scratch are byte for byte identical. TX_1 needs fewer runs than CA_1 did; that smaller set gives CA_1 the same 23 test rows.
- **Rehearsal.** The holdout code ran first on d_1886 to d_1913. Its forecasts of d_1885 are identical to the saved backtest for all three models, and its 67,072 stock targets to the
  saved simulation.
- **One opening.** The [lock file](phase10_holdout_lock.json) was written before the first holdout sale was read. A second call is refused.

## 2. Holdout of CA_1 (d_1914 to d_1941)

Models retrained at d_1913; reviews on d_1913, d_1920 and d_1927; 3,049 items.

| 14-day wQL per review | LightGBM | SES | Difference |
|---|---|---|---|
| d_1913 | 0.1574 | 0.1903 | −17 % |
| d_1920 | 0.1597 | 0.1872 | −15 % |
| d_1927 | 0.1513 | 0.1594 | −5 % |

LightGBM is better at all three reviews, but the advantage is much smaller at the last one. The windows overlap, so these are not three independent results.

**Report-only, no pass or fail:**

- **Daily accuracy.** RMSSE (item mean): LightGBM 0.719, `ma28_dow` 0.730, SES 0.734.
- **Calibration, 14 days, all items.** P(y ≤ q) of LightGBM is 0.907 at τ 0.90 and 0.953 at τ 0.95. Over the three ABC classes and both windows (7 and 14 days) it lies between
  0.900 and 0.924, and between 0.947 and 0.961. SES is too low in class C (0.839 and 0.898 for 14 days).
- **Dormant items are the weak spot.** Of the item-reviews judged dormant (297, 155 items), 63 % sold something in the next 14 days, against 24 % in the rehearsal. LightGBM expected
  932 units; 2,519 were sold. Its coverage there is 0.73 at τ 0.90 and 0.92 at τ 0.95. SES expected 70 units.
- **Short simulation (3 weeks, lead time 7 days) [H].** Stock saved by LightGBM at equal fill rate, τ 0.95: 16.3 % (8.1–23.4) in units, 15.2 % (6.3–22.5) in value. Total cost:
  U95 $6,172, NV $5,274, RSS $4,907; NV − U95 = −$898 (−1,340 to −567), RSS − NV = −$368 (−445 to −285). Three weeks are too short to say more, and nothing can be said about old
  stock losing value.

## 3. Second store, TX_1

Same 3,049 items, same period (13 origins, 51 weekly reviews), models retrained with the frozen settings, no tuning. Only 25 December counts as closed, no other closure was
found, and 2 units sold on those days were set to 0.

**T1.** LightGBM is better than SES at 13 of 13 origins. For comparison, CA_1: 0.1589 against 0.1842.

**T2.** Stock saved by LightGBM at the fill rate that SES reaches:

| τ of SES | Fill rate | Units | Value | CA_1, units | CA_1, value |
|---|---|---|---|---|---|
| 0.50 | 81.2 % | 6.7 % (5.3–8.3) | 4.5 % (2.7–6.3) | 7.0 % | 6.3 % |
| 0.70 | 90.0 % | 7.2 % (5.6–8.7) | 5.1 % (3.3–7.1) | 7.6 % | 6.7 % |
| 0.80 | 93.7 % | 5.9 % (4.1–7.7) | 3.9 % (1.6–6.1) | 7.1 % | 6.0 % |
| 0.90 | 96.9 % | 5.9 % (3.4–8.1) | 3.8 % (0.6–6.5) | 8.4 % | 7.2 % |
| **0.95** | 98.3 % | **2.3 % (−3.6 to +6.8)** | **−0.1 % (−6.8 to +4.8)** | 7.8 % | 6.4 % |
| 0.99 | 99.3 % | not comparable | not comparable | 13.6 % | 12.5 % |

"Not comparable": LightGBM at its highest level (99.2 %) does not reach the fill rate of SES (99.3 %).

### Why T2 fails (looked at afterwards, does not change the verdict)

The calculation is the one that reproduces CA_1. Two things explain most of the difference:

1. **One item.** At τ 0.95 LightGBM loses 4,291 more units than SES. A single best seller accounts for 1,094 of them. Twice it sold nothing for three or four weeks
   and then returned at its old level. After the second break SES was back at its old target within two weeks; the target of LightGBM stayed below its old level for about three months. Without this item the saving would be 4.7 % in units and 2.7 % in value.
2. **Straight lines between few points.** The protocol joins the levels τ 0.95 and 0.99 of LightGBM with a straight line, which overstates its stock on a curve that bends upwards. A curve
   that assumes exponential growth gives 7.3 % and 5.0 %. This assumption was not tested by simulation.

Both numbers were computed after seeing the result, so **they are explanations to test, not results**. The first points to a real weakness, also visible in the holdout: **items that return after a
break in sales.** Good calibration did not reveal it, because calibration counts every item once and lost units follow volume.

### Secondary tests

Driver LightGBM, random lead time, lead-time-aware planner. S5–S7: base policy NV under a budget, allocation method UNI.

| Test | A − B | Write-off | TX_1 | 95 % interval | Verdict | CA_1 |
|---|---|---|---|---|---|---|
| **S1** | calibration gate | – | 16/16 and 8/8 cells | – | confirmed | 16/16, 8/8 |
| **S2a** | NV − U95 | 0 % | −$8,516 (−11.8 %) | −11,015 to −6,153 | confirmed | −13.4 % |
| **S2b** | NV − U95 | 50 % | +$15,833 (+16.5 %) | +12,655 to +19,070 | confirmed: the reversal repeats | +10.5 % |
| **S3a** | RSS − NV | 0 % | −$5,778 (−9.1 %) | −6,164 to −5,383 | confirmed | −7.3 % |
| **S3b** | RSS − NV | 50 % | −$12,223 (−10.9 %) | −12,894 to −11,561 | confirmed | −8.1 % |
| **S4** | RSS+WO50 − RSS | 50 % | −$8,732 (−8.8 %) | −10,152 to −7,379 | confirmed | −6.9 % |
| **S5** | UNI − PROP, 60 % budget | 0 % | −$22,855 (−17.4 %) | −27,531 to −18,822 | confirmed, 4 of 4 | −15.9 % |
| | 70 % | 0 % | −$10,777 (−12.0 %) | −12,739 to −9,091 | | |
| | 80 % | 0 % | −$4,117 (−5.8 %) | −4,900 to −3,445 | | |
| | 90 % | 0 % | −$1,087 (−1.7 %) | −1,301 to −877 | | |
| **S6** | UNI at 90 % − UNI, no budget | 0 % | −$731 (−1.15 %) | −2.05 % to −0.22 % | **not confirmed: "different"** | −0.45 % (−1.57 to +0.69) |
| **S7** | UNI at 80 % − at 60 % | 50 % | −$28,189 (−22.7 %) | −32,611 to −23,884 | confirmed, all four | −$58,153 |
| | − at 70 % | 50 % | −$4,692 (−4.7 %) | −6,482 to −2,936 | | −$13,456 |
| | − at 90 % | 50 % | −$4,999 (−4.9 %) | −6,299 to −3,730 | | −$3,493 |
| | − no budget | 50 % | −$15,872 (−14.2 %) | −18,147 to −13,601 | | −$14,878 |

- **S6** misses the ±2 % margin by 0.05 points, and the interval does not contain 0. The registered verdict is "different", in favour of the 90 % budget. CYC, shown for information,
  stays inside the margin (−1.96 % to −0.30 %); it does not decide.
- **S4 without write-off** (report-only): −$861 (−1,234 to −440), −1.5 %.
- No confirmed cost difference is below the 1 % limit "too small to matter".

## 4. Expectation against outcome

| | Expected | Probability given | Outcome |
|---|---|---|---|
| H1 | −0.012 to −0.040 | 96 % | PASS, −0.0227: in range |
| T1 | wQL 7–18 % lower | 96 % | PASS, 12.2 %: in range |
| T2 | 4–11 % | 87 % | **FAIL, 2.3 %: below the range. The expectation was wrong** |
| S1 | 15–16 of 16, 7–8 of 8 | 60 % | confirmed, 16 and 8 |
| S2a | 7–18 % cheaper | 93 % | confirmed, 11.8 % |
| S2b | U95 cheaper by 3–14 % of its cost | 85 % | confirmed, 16.5 %: stronger than expected |
| S3a / S3b | −5 to −10 % | 95 % | confirmed, −9.1 % / −10.9 %: S3b slightly outside |
| S4 | −4 to −10 % | 95 % | confirmed, −8.8 % |
| S5 | 4 of 4; 9–20 % at 60 % | 90 % | confirmed, 17.4 % |
| S6 | within ±2 % | 65 % | **not confirmed**, −2.05 to −0.22 % |
| S7 | 80 % lowest, 90 % the closest rival | 65 % | confirmed; the closest rival is 70 %, not 90 % |
| Holdout coverage | 0.90–0.93 and 0.945–0.970 | – | 0.907 and 0.953 for 14 days: in range |

"At least one secondary test will probably not be confirmed" came true (S6). The failure of a primary one was not expected.

## 5. Bugs and deviations

- **No bug that violates the registration was found after the opening.** The holdout and TX_1 were each run once.
- **Before the opening,** a crash in the new table code was fixed: it asked for PROP without a budget, which was never run.
- **Slip in the registration:** it quotes the backtest interval of CA_1 as −0.0299 to −0.0211. That came from an exploratory seed; the registered seed gives −0.0300 to −0.0210. No verdict depends on it,
  and the registration was not edited.
- **Second store only through one command.** The separate Phase 3–8 commands have no store option; TX_1 runs only through `external-check`, so no fixed path of CA_1 can be used.
- **CA_1 files.** Checksums before and after: no earlier file changed. The holdout run added its own entries to the model cache.
- **Beyond the registration:** the two explanations of T2 in section 3, marked as post-hoc.

## 6. What the results show, and what they do not

**They show**

- LightGBM forecasts 14-day demand better than SES in a later month of the same store and in a second store, by about 12 % in both.
- The order of the inventory policies repeats in a second store, including the reversal: the cost-based target is cheaper if old stock keeps its value, and dearer if stock older than 91 days loses
  half its cost.
- Under a tight budget one common service level beats an equal percentage cut in both stores.
- A better forecast error does not guarantee less stock at a high service level.

**They do not show**

- That LightGBM saves stock in other stores. That claim failed in the only other store tested.
- Anything about other years or retailers: TX_1 has the same items, years and retailer as CA_1.
- Real savings. Costs, lead times and write-offs are assumed, and sales lost to empty shelves are invisible in the data.
- Behaviour over a year on the holdout: it has 28 days, one season and three overlapping windows.
- A fully untouched holdout: the exploratory analysis of Phase 2 and some labels had used it ([registration, section 0](../docs/phase10_registration.md)). No model or policy was fitted or selected on it.

## 7. Reproduce

```bash
python -m dfio reproduce                 # CA_1 again, compared with every saved table
python -m dfio final-holdout --rehearsal # the holdout code on earlier days
python -m dfio final-holdout             # refused: the holdout has been opened
python -m dfio external-check            # TX_1, all steps (about 1 h)
```

Results: `data/processed/phase10/` and `data/processed/TX_1/audit/` (not committed).
