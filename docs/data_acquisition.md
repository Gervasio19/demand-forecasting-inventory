# Data Acquisition

This project uses the **M5 Forecasting – Accuracy** dataset (Walmart unit sales, 2011–2016),
published on Kaggle under competition rules. The data **cannot be redistributed**, so it is not
included in this repository. Each user downloads it personally.

## 1. Accept the competition rules

1. Sign in to Kaggle (free account).
2. Open <https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules>.
3. Click **I Understand and Accept**. Downloads are blocked until you do this.

## 2. Download

**Option A — browser:** open the
[Data tab](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and click
**Download All**, then unzip.

**Option B — Kaggle CLI** (requires an API token in `~/.kaggle/kaggle.json`; never commit it):

```bash
pip install kaggle
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
cd data/raw && unzip m5-forecasting-accuracy.zip && cd ../..
```

## 3. Place the files

Three of the five files are needed; a fourth only for the second store:

| File | Used | Content |
|---|---|---|
| `calendar.csv` | ✅ | Maps `d_1 … d_1969` to dates, Walmart week (`wm_yr_wk`), events, SNAP days |
| `sell_prices.csv` | ✅ | Weekly sell price per `store_id × item_id × wm_yr_wk` |
| `sales_train_evaluation.csv` | ✅ | Daily unit sales, wide format, `d_1 … d_1941`, 30,490 series |
| `sales_train_validation.csv` | Phase 10 only | Ends at `d_1913`; the only sales file read for store TX_1 (`python -m dfio external-check`) |
| `sample_submission.csv` | ❌ | Kaggle submission template |

Expected layout:

```
data/raw/
├── calendar.csv
├── sell_prices.csv
├── sales_train_evaluation.csv
└── sales_train_validation.csv      # only for external-check
```

## 4. Verify

```bash
python -m dfio prepare
```

This checks that the first three files are present (a missing file fails with a pointer back to this page),
validates them against the data contract and builds `data/interim/ca1_sales_long.parquet`.
See [`data_dictionary.md`](data_dictionary.md) for the columns and rules.
