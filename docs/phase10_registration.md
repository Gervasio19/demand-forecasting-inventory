# Phase 10 — Registration: final audit on the holdout and on a second store

Approved by the owner on 2026-12-24, **before** any Phase 10 code was written, before any holdout sale was read in this phase, and before any sale or
price of store TX_1 was read. Nothing about the models, policies, thresholds or app rules may change afterwards, whatever the results are.
Machine-readable copy of the constants: `configs/final_audit.yaml`. Decisions D239–D250.

## 0. Disclosed beforehand

- **The CA_1 holdout is not fully untouched.** The Phase 1 table contains it, and the Phase 2 analysis and the ABC / SBC labels used the full history (D184).
  No model or policy was fitted or selected on holdout sales. Phase 10 uses only labels built from sales up to d_1549.
- **TX_1 was never analysed in this project.** It was chosen by name; in the repository the name appears only in synthetic test data.
- `sales_train_validation.csv` and `sales_train_evaluation.csv` were compared for the CA_1 rows, d_1 to d_1913 only: identical (3,049 items x 1,913 days).

## 1. Conventions

- **Sign.** Every difference is **A minus B**, with A named first. For errors and costs a negative value means that A is better. All costs are hypothetical [H], in USD
  over the KPI window, means over the 30 lead-time seeds.
- **Verdicts.** Unless a test has its own rule: **PASS** = the 95 % interval lies entirely on the registered side of 0. **TIE** = it contains 0; a tie is **not** a pass.
  **FAIL** = it lies entirely on the other side.
- **Intervals.** wQL and stock: items resampled, 1,000 times, seed 20261223, every item with all its windows. Costs: two-way, items and seeds, 2,000 times, seed 20261223 (D166).
- **Size.** A cost difference below 1 % of the cost of B is called "real but too small to matter in practice" (D201). This does not change the verdict.
- **Independence.** H1, T1 and T2 are three separate claims. All of them are run and reported even if an earlier one fails. No correction for multiple tests. The
  secondary tests are always labelled secondary and never replace a primary one.

## 2. Holdout of CA_1, d_1914 to d_1941, opened once

- Models retrained at d_1913 with the frozen hyperparameters. Reviews d_1913, d_1920 and d_1927, windows d_1914–1927, d_1921–1934 and d_1928–1941. A later review sees the
  sales up to its own day, as in practice; the model is not retrained, because the 28-day cutoff grid (D100) has only d_1913 there.
- **H1 (primary): the 14-day wQL of `lgbm` is lower than that of `ses`.** Statistic: wQL(`lgbm`) − wQL(`ses`); wQL = mean over the quantiles 0.5, 0.8, 0.9, 0.95, 0.99 of
  2 Σ pinball / Σ actual, pooled over all items and the three windows. Expected side: below 0.
- **Report-only, no pass or fail:** coverage at 0.90 and 0.95, overall and per causal ABC class; daily RMSSE (item mean) of the first 14 days of each review against `ses` and
  `ma28_dow`; items dormant at the review; and a **short simulation**:
  constant lead time of 7 days, weekly reviews d_1857 to d_1927, the first eight are warm-up, KPI days d_1921–d_1941 = the three weeks governed by the three holdout reviews.
  Reported: stock saved by `lgbm` against `ses` at equal fill rate, and the cost of U95, NV and RSS (driver `lgbm`, no write-off).
- **Limits.** 28 days cannot test a write-off after 91 days, so nothing is concluded about RSS+WO50 or about the 50 % write-off case. The three windows overlap and cover one
  season. The interval describes differences between items, not between years.
- **Opened once.** The command runs only if this registration is committed and the working tree is clean. It writes a lock file (`reports/phase10_holdout_lock.json`) before it reads
  any holdout sale and refuses to run while a lock exists. Before that, the same code is rehearsed on the reviews d_1885, d_1892 and d_1899, which end on d_1913.
  If a bug that violates this registration appears after the opening, it is logged and both results are kept.

## 3. Second store: TX_1

- Same pipeline and same period as CA_1: 13 backtest origins d_1549–d_1885, weekly reviews d_1549–d_1899, sales up to d_1913. Models retrained on TX_1 with the frozen
  hyperparameters, rounds and hurdle head. **No tuning.** Critical ratios, reorder rule, lead times (7 / 10 / 14 days with 0.80 / 0.15 / 0.05), 30 seeds, budget levels and cost rates are unchanged.
- **Its sales of d_1914–d_1941 cannot be read:** the only sales file used is `sales_train_validation.csv`, which ends on d_1913. If the file is missing, stop.
- Calendar and shelf prices up to d_1927 count as known in advance [H], as for CA_1 (D171).
- **Labels are causal:** ABC and demand classes come from sales up to d_1549 only.
- **Closure days.** 25 December is known in advance if every 25 December up to d_1549 was a detected closure (store total below 5 % of the median day). Any other detected closure up to
  d_1549 is masked in fitting, as in the pipeline; after d_1549 it is treated as an ordinary day by every model and reported. Units sold on a day that counts as closed are set to 0
  (the shared simulator assumes no demand on a closure day) and their number is reported.
- Models: `ses`, `ma28_dow`, `lgbm`. Allocation methods: UNI and PROP, plus CYC for information. Demand as observed only; the demand shocks and the department sensitivity of Phase 7 are not repeated.

### Primary tests

| | Claim | PASS | TIE | FAIL |
|---|---|---|---|---|
| **T1** | 14-day wQL(`lgbm`) − wQL(`ses`) < 0, first 14 days of the 13 origins pooled | interval below 0 | interval contains 0 | interval above 0 |
| **T2** | `lgbm` needs less stock than `ses` at equal pooled fill rate. Saving = 1 − stock(`lgbm`) / stock(`ses`), positive = `lgbm` better. Order-up-to policy, constant 7-day lead time, protocol of C3 (D83, D106) | every comparable point of the six τ, in units and in value, is above 0 **and** the lower limit at τ 0.95 in units is above 0 | every comparable point is above 0, but the interval at τ 0.95 in units contains 0 | any comparable point is 0 or less, or τ 0.95 is not comparable |

T1 is stricter than C1 of Phase 5, which compared point estimates only.

### Secondary tests

Setting of S2–S7: driver `lgbm`, random lead time, **lead-time-aware planner**, demand as observed. S2–S4: **no budget**, all items follow the named policy. S5–S7: base policy NV under a budget;
**the allocation method is UNI** (the recommended rule and the default of the app) unless another one is named. CYC may be shown next to it but never decides a test.
A budget of x % means x % of the average stock (on hand + on order, at cost) of unconstrained UNI **of the same store**.

| | A minus B | Write-off | Confirmed if |
|---|---|---|---|
| **S1** | Calibration gate of `lgbm`: P(y ≤ q) of the first 7- and 14-day window at τ 0.90 and 0.95 | – | all 16 cells (all, A, B, C) and all 8 cells (dormant / not dormant) reach τ − 2 points; the number of cells is reported; no tie |
| **S2a** | NV − U95 | 0 % | interval below 0 (NV cheaper) |
| **S2b** | NV − U95 | 50 % | interval **above** 0 (U95 cheaper: the reversal repeats) |
| **S3a, S3b** | RSS − NV | 0 % and 50 %, separate verdicts | interval below 0 |
| **S4** | RSS+WO50 − RSS | 50 % (0 % report-only) | interval below 0 |
| **S5** | UNI − PROP at the 60, 70, 80 and 90 % budgets | 0 % | interval below 0 at all four; otherwise "partly, x of 4" |
| **S6** | UNI at 90 % − UNI without a budget, as a share of the cost of UNI without a budget | 0 % | **equivalent:** the whole interval lies within ±2 %. If it leaves ±2 %: "not settled" if it contains 0, "different" if not |
| **S7** | UNI at 80 % − UNI at each of 60 %, 70 %, 90 % and no budget | 50 % | all four intervals below 0. TIE: 80 % has the lowest cost, but an interval contains 0. FAIL: another level is cheaper |

- S6 needs its own rule because "the interval contains 0" is missing evidence, not evidence of equality. **The ±2 % margin was chosen after seeing CA_1**, whose interval (UNI) lies within ±2 % but not within ±1 %.
- **Corrected before registration:** the CA_1 figures of D210 for these two hypotheses (+$393 and $3,626) belong to **CYC**, which the Phase 8 report did not say. The UNI values were computed from the stored Phase 8 results and are in the table below; the margin was kept.
- **Limits.** Same items, same years, same retailer, same assumed costs: this tests another store, not other years or other retailers. Observed sales are not true demand: sales lost to empty shelves are invisible.

## 4. Expectations, logged before any run

| | CA_1, stored results | Expected | Probability of PASS / confirmed |
|---|---|---|---|
| H1 | backtest: 0.159 against 0.184, −0.0253 (−0.0299 to −0.0211) | −0.012 to −0.040 | 96 % |
| T1 | same; better at 13 of 13 origins | wQL 7–18 % lower | 96 % |
| T2 | 7.8 % (5.7–10.3) fewer units at τ 0.95 | 4–11 % | 87 % |
| S1 | 16/16 and 8/8 | 15–16 of 16 and 7–8 of 8 | 60 % |
| S2a | −$12,193 (−15,492 to −8,989), −13.4 % | NV 7–18 % cheaper | 93 % |
| S2b | +$13,037 (+8,977 to +16,806), +10.5 % | U95 cheaper by 3–14 % | 85 % |
| S3a / S3b | −$5,762 (−6,189 to −5,317), −7.3 % / −$11,058 (−11,707 to −10,352), −8.1 % | −5 to −10 % | 95 % |
| S4 | −$8,747 (−10,316 to −7,164), −6.9 % | −4 to −10 % | 95 % |
| S5 | 4 of 4; UNI 15.9 % cheaper at 60 % | 4 of 4; UNI 9–20 % cheaper at 60 % | 90 % |
| S6 (UNI) | −0.45 % (−1.57 to +0.69); −$359 (−1,235 to +545) | within ±2 % | 65 % |
| S7 (UNI) | 80 % − 60 %: −$58,153 (−64,770 to −51,667); − 70 %: −$13,456 (−16,093 to −10,827); − 90 %: −$3,493 (−5,259 to −1,666); − none: −$14,878 (−17,828 to −11,758) | 80 % lowest, 90 % the closest rival | 65 % |

Holdout coverage: 0.90–0.93 at 0.90 and 0.945–0.970 at 0.95. Basis for H1: at single origins of the old backtest the interval was below 0 at 12 of 13; the other one reached −0.0154 to +0.0002.
At least one secondary test will probably not be confirmed.

## 5. Code changes allowed

1. One bundle of settings per store: `configs/stores/TX_1.yaml` holds only the store, the sales file, the number of days, the label day and the folders. Model and policy settings always come from the shared files; a test forbids overriding them.
2. TX_1 writes only to `data/interim/TX_1`, `data/processed/TX_1` (model cache included) and `reports/figures/TX_1`. The program stops if a TX_1 path is a CA_1 path.
3. Hard-coded CA_1 paths are removed from the commands that TX_1 runs; commands that must not run on a second store (tuning, label check) refuse it.
4. Calendar and prices after d_1913 are read without a sales column.
5. Causal labels, the closure rule above, and checks between phases against the results of the same store.
6. New commands for the holdout (with the lock) and for the tests T1, T2 and S1–S7.

**Gate:** CA_1 must reproduce unchanged after the code changes (backtest, simulation, policies, stress test, allocation: every table against the stored one; a few models retrained with an empty cache). Otherwise stop and do not open the holdout.

**Order:** this commit → code and tests → CA_1 reproduction → rehearsal → holdout once → TX_1 → `reports/phase10_final_audit.md` → stop.
**Stop early** if CA_1 does not reproduce, if this registration would have to change, if the lock misbehaves, or if TX_1 would write to a CA_1 path. Only bugs that violate this registration may be fixed, and each is logged.

## 6. Part C, only after the owner's review

T1 and S6 settings above were approved together with: MIT licence for the code (M5 data excluded), and a GitHub noreply author address in the rewritten history. Nothing is published or deployed before the owner confirms each step.
