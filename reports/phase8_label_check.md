# Phase 8, step 0 — Do causal ABC labels change earlier results?

**Question.** Some Phase 3 and 5 checks used ABC labels built from revenue up to the end of the table, holdout included (D184). Would labels
that only look back have changed a result?

**Answer: no decision changes, but one criterion would.** The hurdle head is still selected (D119) and `ses` still passes its gate. **C4, a registered
FAIL, would be a narrow pass.** Registered outcomes stay as they are: **C4 remains FAIL (14/15)**.

Labels rebuilt from the 52 full weeks up to **d_1549** (the first backtest origin). 820 of 3,049 items (27 %) change class. Holdout sales were not read.
All forecasts are the original ones. With the old labels the command first reproduced every saved value of D66, C2a, C4, D104 and D119.
Reproduce: `python -m dfio check-labels` (about 4 min). Decision D190.

## Result per rule

| Rule | ABC checks | Pass, registered labels | Pass, causal labels | Outcome of the rule |
|---|---|---|---|---|
| D61, first window head, 3 models | 54 | 14 | 13 | unchanged: 14 and 28 days fail for every model, also over all items |
| D66, `ses` | 12 | 12 | 12 | unchanged: PASS |
| D66, `tsb` and `ma28_dow` | 24 | 22 | 22 | unchanged: both FAIL, on the same cell (14d q0.95, class C) |
| C2a, `lgbm` | 12 | 12 | 12 | unchanged: PASS |
| **C4, `lgbm`** | 9 | 8 | **9** | **registered FAIL; would be 15/15** |
| D104, rehearsal stop rule | 12 | 12 | 12 | unchanged: it fired on dormant cells |
| D119, choice of the head | 12 | 12 | 12 | unchanged: hurdle selected |

The rehearsal origins of D104 and D119 (d_1465 to d_1521) lie before d_1549, so those labels still look ahead there. Labels up to **d_1465** give the same result.

## Checks that change

| Rule | Check | Registered | Causal | Limit |
|---|---|---|---|---|
| **C4** | daily RMSSE, class C: `lgbm` against `ma28_dow` | 0.6033 against 0.5962, fail | 0.6966 against 0.6978, pass | lower is better |
| D61 | `ses`, 14d q0.9, class C | 0.885, pass | 0.873, fail | 0.88 |
| D61 | `tsb`, 7d q0.95, class B | 0.929, fail | 0.931, pass | 0.93 |
| D61 | `tsb`, 7d q0.95, class C | 0.932, pass | 0.930, fail | 0.93 |

## Why C4 moves

The registered class C is defined by low revenue in weeks that include the test period. It therefore collects items **whose sales were about to
fall**. LightGBM forecasts those too high for a while; a 28-day average adapts sooner. Difference in daily RMSSE, `lgbm` − `ma28_dow`:

| Items | Item-origins | Difference |
|---|---|---|
| C with registered labels, A or B with causal labels | 2,626 | +0.019 (`lgbm` worse) |
| C with both | 8,646 | +0.004 |
| A or B with registered labels, C with causal labels | 3,112 | −0.014 (`lgbm` better) |

**The pass is a tie, not a win.** *Post-hoc*, item bootstrap: −0.001 (95 % interval −0.003 to +0.001) with causal labels, +0.007 (+0.005 to +0.009) with the registered ones.
The honest reading of Phase 5 becomes: on slow items `lgbm` is about as good as the simple average at daily resolution, and worse on items that are fading.

## Notes

- The Phase 3 report says that 14-day quantiles were more than 2 pp short in every ABC class for every model. For `ses`, class C at q0.9 the shortfall was 1.5 pp.
  The conclusion of D61 does not depend on it.
- 25 items without sales in the 52 weeks before d_1549, 13 of them never sold by then, are class C by rule.
- `lgbm_noprice`, an ablation that never counted towards the criteria, was not re-checked.
