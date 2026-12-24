# Phase 5 — ML forecasting: global LightGBM (store CA_1)

**Question: does a global LightGBM beat the best simple forecasts, and does that save stock?**

**Answer: yes on the order decision, with one failed check.** At the same share of units served, `lgbm` needs
**7.8 % less stock than `ses`** (95 % CI 5.7–10.2 %) and 21.7 % less than the seasonal naive (CI 20.6–22.9 %).
It passes C1, C2a, C2b and C3. It **fails C4**: daily RMSSE on ABC class C is worse than `ma28_dow`.

> **Read this first.** Service is measured on observed (censored) sales, so it is optimistic (D85). These are backtest
> numbers for one store and one year. No model was fitted or selected on holdout sales, but the ABC labels include the holdout weeks and define
> some of the checks below (note under the table). Values marked **[H]** are hypothetical.

Scope: 3,049 items, 13 origins, 51 weekly reviews, same harness and simulator as Phases 3 and 4. Rules D95–D109 and
D116–D121 were committed before the results they judge. All runs on one Windows machine (D111).

## 1. Success criteria (D106)

| Criterion | `lgbm` (primary candidate) | `lgbm_noprice` (ablation) |
|---|---|---|
| **C1** 14d wQL below `ses` | ✅ 0.159 vs 0.184 | ✅ 0.159 |
| **C2a** calibration gate, 16 cells | ✅ 16 / 16, worst shortfall 0.04 pp | ✅ 16 / 16 |
| **C2b** same, split by dormant state, 8 cells | ✅ 8 / 8, no cell below τ | ✅ 8 / 8 |
| **C3** less stock than `ses` at equal fill rate | ✅ 12 / 12 points, CI lower bound 5.7 % | ✅ 12 / 12, 5.8 % |
| **C4** beats `ses` and `ma28_dow` everywhere | ❌ **14 / 15** | ❌ **14 / 15** |

**The C4 failure.** Daily RMSSE on class C is 0.603 against 0.596 for `ma28_dow` (`lgbm_noprice`: 0.605). `ses` (0.598) also
beats `lgbm` there. The other 14 checks pass, including 13 of 13 origins on all three metrics. On the same class C items
`lgbm` has the better daily wQL (0.797 vs 0.838) and 14d wQL (0.299 vs 0.339 for `ses`). C2c (over-coverage): no cell flagged.

**Labels that include holdout weeks (added 2026-12-24, D184).** ABC classes come from revenue over the last 52 full weeks of the whole table, so
they include holdout sales. They define **12 of the 16 cells of C2a** and **9 of the 15 checks of C4**, including the failed one. They also define 12 of the 24
cells of the rehearsal stop rule (D104), and so 12 of the 20 cells in condition 2 of the head selection (D119). In the rehearsal every ABC cell was within 2 pp
of its target against a limit of 5 pp (D114). C1, C2b and C3 do not use them. *Update, D190:* recomputed with causal labels, C2a is unchanged and
**C4 would be a narrow 15/15** instead of the registered FAIL ([label check](phase8_label_check.md)). The registered result stands.
Full list: [Phase 7 report](phase7_simulation.md#where-labels-from-the-full-history-enter-a-rule).

## 2. Accuracy (scenario A, all items)

| | `lgbm` | `lgbm_noprice` | `ses` | `ma28_dow` | `snaive7` |
|---|---|---|---|---|---|
| Daily RMSSE | **0.691** | 0.692 | 0.704 | 0.698 | 0.923 |
| Daily wQL | **0.422** | 0.423 | 0.462 | 0.455 | 0.766 |
| 7d wQL | **0.186** | 0.186 | 0.203 | 0.219 | 0.253 |
| 14d wQL | **0.159** | 0.159 | 0.184 | 0.198 | 0.245 |
| 14d bias | −0.9 % | −1.1 % | +3.3 % | 0.0 % | −0.4 % |

![origins](figures/phase5_04_origins.png)

The largest gain is at the hardest origin, 2016-01-03 (14d wQL 0.173 vs 0.234).

## 3. Inventory (τ = 0.95 unless stated)

| | `ses` | `lgbm` | `lgbm_noprice` | `snaive7` |
|---|---|---|---|---|
| Fill rate, pooled | 98.6 % | 98.4 % | 98.4 % | 97.9 % |
| CSL, all cycles | 97.5 % | 97.3 % | 97.3 % | 97.9 % |
| Average on hand, units | 77,614 | 66,761 | 66,743 | 80,525 |
| Average on hand, retail value [H] | $251k | $219k | $219k | $272k |
| Volatility of S | 0.133 | 0.113 | 0.113 | 0.352 |

![trade-off](figures/phase5_01_tradeoff.png)

Stock saved by `lgbm` against `ses`, 95 % item-bootstrap CI:

| τ of `ses` | equal fill rate, units | equal fill rate, value [H] | equal CSL, units (not gated) |
|---|---|---|---|
| 0.80 | 7.1 % [5.8, 8.3] | 6.0 % [4.8, 7.3] | 11.1 % [9.6, 12.7] |
| 0.90 | 8.4 % [7.2, 9.7] | 7.2 % [5.8, 8.8] | 11.6 % [10.0, 13.1] |
| **0.95** | **7.8 % [5.7, 10.2]** | **6.4 % [3.9, 9.3]** | 11.2 % [9.5, 13.1] |
| 0.99 ¹ | 13.6 % [12.1, 15.5] | 12.5 % [11.0, 14.8] | 13.9 % [12.2, 15.5] |

¹ 16 % of the resamples were not comparable on the fill-rate axis.

![savings](figures/phase5_03_savings.png)

Unlike `ses` in Phase 4, the advantage over `snaive7` holds on both service metrics: 7.7 % fewer units at equal CSL (CI 6.1–9.2 %).

## 4. Are future prices needed? No

`lgbm_noprice` ignores the prices of the forecast days, which `lgbm` assumes are known [H]. At equal fill rate the
two need the same stock (−0.2 % to +0.03 % in units, CIs include 0). The gain over `ses` therefore does **not** depend on that
assumption. Prices known at the origin are still used by both.

![importance](figures/phase5_05_importance.png)

The model is mostly a better level estimate: sales-level features carry 57 % of SHAP, zero runs 18 %, season and weekday 18 %.
SHAP describes the model, not the causes of demand.

## 5. Dormant items and the hurdle head

**What happened.** The first rehearsal triggered the stop rule (D114): the original head was 5–11 pp short in 3 of 4 cells for items dormant at the
origin. A hurdle head (restart probability × size) was specified, approved and committed before it was coded (D116–D121),
then selected by a one-shot rule (D122). The original head ran as the diagnostic `lgbm_diag_base`.

| Dormant at the origin, P(y ≤ q), backtest | 7d, 0.9 | 7d, 0.95 | 14d, 0.9 | 14d, 0.95 |
|---|---|---|---|---|
| `lgbm` (hurdle) | 0.938 | 0.962 | 0.923 | 0.963 |
| `lgbm_diag_base` | 0.921 | 0.941 | **0.866** ✗ | **0.907** ✗ |
| `ses` | 0.912 | **0.914** ✗ | **0.835** ✗ | **0.842** ✗ |

With the original head C2b would have failed (6 / 8).

![dormant calibration](figures/phase5_02_dormant_calibration.png)

**Side effects (D120), τ = 0.95:**

| | `lgbm` (hurdle) | `lgbm_diag_base` | `ses` |
|---|---|---|---|
| Restart fill rate | **96.5 %** | 95.0 % | 85.3 % |
| Units lost at restarts | 688 | 989 | 2,896 |
| Average stock on dormant items [H] | $29.8k | $27.5k | $28.5k |
| Stock at the start of dormant spells [H] | $123.7k | $118.3k | $132.7k |
| … still on hand at the end [H] | $24.4k | $24.2k | $31.2k |
| Units ordered **during** dormant spells | 4,362 | 10,466 | **0** |
| Items that stay off: share with 14d q0.95 > 0 | **90 %** | 57 % | 32 % |
| Items that stay off: Σ 14d q0.95, units | **36,189** | 14,403 | 3,013 |
| Dormant wQL, 14d / 7d | 0.905 / 1.096 | 0.948 / 1.060 | 1.600 / 1.654 |

7d quantiles above 14d ones: 0 cells (`lgbm_noprice`: 1). Largest q0.99: 718 units per 14 days (`lgbm_diag_base` 895, `ses` 65).

- **The hurdle protects restarts and costs some stock.** Dormant stock is 8 % higher than with the original head, 5 % above `ses`.
- **Over all items it is not a stock saving at the usual levels:** 0.8–1.0 % *more* units than the original head at equal fill rate for
  τ 0.70–0.90 and no difference at 0.95. Its value is honest quantiles for dormant items.
- **The policy now orders for items that are off the shelf.** Finding D90 (no orders during dormant spells) holds for `ses`,
  not for `lgbm`: its S can rise during a spell.
- **It is not better on every metric:** dormant 7d wQL is worse than with the original head.

**Classifier.** Before the backtest the checks showed restarts predicted too rarely (14d: 21.4 % vs 26.5 % at the rehearsal
origins, 15.7 % vs 19.8 % in the walk-forward), partly offset by sizes predicted too large (D123).

## 6. Checks

| Check | Result |
|---|---|
| S in the simulator vs saved backtest quantiles | 0 mismatches in 989,125 |
| Ledger invariants | hold on 33,295,080 policy-item-days |
| Future sales randomised, `lgbm` and `lgbm_noprice` on real data | saved window forecasts reproduced bit for bit |
| Base head in the repeated rehearsal | identical to the first rehearsal |
| Runtime (4-core i3) | tuning 55 min, backtest 53 min, simulation 4 min |

## 7. Limitations

1. **C4 failed.** `lgbm` is not the best daily point forecast for the slowest class.
2. **The hurdle was motivated by the rehearsal data** and selected on them (D119). The backtest is the independent test of it, on one store.
3. **Backtest, not holdout.** Two offsetting errors in the hurdle may not offset elsewhere.
4. **Dormant spells may be real stockouts**, so the benefit at restarts is likely overstated (Phase 4, limitation 2).
5. Inherited from Phase 4: censored demand, fixed lead time, no costs, one τ for all items.

## Open issues

1. **Phase 6:** charge holding or write-off cost for dormant items and decide whether to order for them at all; one τ buys stock for items
   that stay off.
2. **Phase 6:** the restart probability is now available per item and can feed that decision.
3. **Class C:** the daily RMSSE gap is recorded, not tuned (D106).

Reproduce:

```bash
python -m dfio tune-lgbm --select-head
python -m dfio backtest --models ses,ma28_dow,snaive7,lgbm,lgbm_noprice,lgbm_diag_base --output-dir data/processed/phase5/backtest
python -m dfio simulate --drivers ses,snaive7,lgbm,lgbm_noprice,lgbm_diag_base --output-dir data/processed/phase5/simulation --backtest-dir data/processed/phase5/backtest
python -m dfio evaluate-ml
```

The simulation was run with 3 worker processes instead of the configured 6 to limit memory; results do not depend on it.
