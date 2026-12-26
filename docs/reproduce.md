# Run and reproduce

The demo of the app needs no M5 files. The study needs the [M5 files](data_acquisition.md), about 1 h for LightGBM and 1 h more for the second store on 4 cores.

## Set up

Python 3.13 is the tested version.

**Windows (PowerShell or Command Prompt)**

```bat
git clone https://github.com/Gervasio19/demand-forecasting-inventory.git
cd demand-forecasting-inventory
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address localhost
```

**macOS (Apple silicon or Intel)**

```bash
xcode-select --install                      # git; skip if already installed
brew install python@3.13 libomp             # libomp: LightGBM needs it on macOS only
git clone https://github.com/Gervasio19/demand-forecasting-inventory.git
cd demand-forecasting-inventory
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
streamlit run app/streamlit_app.py --server.address localhost
```

The app opens at <http://localhost:8501>. Stop it with Ctrl+C. Tests that need M5 files are skipped without them. The Windows steps were checked from a fresh clone;
the macOS steps were not run again after Phase 4.

**App only:** `pip install -r app/requirements.txt` is enough, without LightGBM.

## Run the pipeline

Put the M5 files into `data/raw/` ([how](data_acquisition.md)), then:

```bash
python -m dfio prepare             # Phase 1: validate raw files -> data/interim/ca1_sales_long.parquet
python -m dfio segment             # Phase 2: closure days, stockout runs, item segments -> data/processed/
python -m dfio backtest            # Phase 3: 13-origin backtest of 9 baselines -> data/processed/backtest/ (~6 min)
python -m dfio backtest --optional --comparison --sensitivity  # ... plus ETS, old-window-head variants, smoothing-constant variants (~12.5 min)
python -m dfio backtest --figures-only  # regenerate reports/figures/phase3_*.png from the saved tables
python -m dfio simulate            # Phase 4: weekly re-fit, (R, S) policy, daily simulation -> data/processed/simulation/ (~1 min)
python -m dfio simulate --figures-only  # regenerate reports/figures/phase4_*.png from the saved tables
# Phase 5 (LightGBM, about 1 h on 4 cores): commands at the end of reports/phase5_ml_forecasting.md
python -m dfio optimize            # Phase 6: cost-based targets and reorder points (needs the Phase 5 model cache) -> data/processed/phase6/policy/ (~3 min)
python -m dfio simulate --policy-config  # Phase 6: simulate and cost every policy -> data/processed/phase6/simulation/ (~35 s)

python -m dfio stress              # Phase 7: random lead times and demand shocks, 852 simulations -> data/processed/phase7/ (~8-16 min; --jobs 2 with little memory)
python -m dfio allocate            # Phase 8: split a stock budget six ways, 840 simulations -> data/processed/phase8/allocation/ (~10 min)
python -m dfio build-app-data      # Phase 9: files of the app in full mode -> artifacts/app/ (~4 min)
python -m dfio build-demo          # Phase 9: the synthetic demo -> app/demo_data/ (~1 min, needs no M5 files)
python -m dfio external-check      # Phase 10: the frozen pipeline on store TX_1, then the registered tests -> data/processed/TX_1/ (~1 h)
python -m dfio reproduce           # Phase 10: CA_1 again, compared with every saved table -> data/processed/phase10/reproduction/

# Re-run the EDA notebook (writes reports/figures/phase2_*.png)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/02_eda.ipynb
```

**Reproduced on Windows.** Phases 1–4 were built on macOS (arm64) and rebuilt from the raw files on Windows 11
(x86-64) with the lock file: counts match exactly and the reported metrics agree at their printed precision
(details and one report rounding slip: D110). All Phase 5 results come from the Windows machine (D111).

**Dependency files.** `requirements.txt` lists the direct dependencies with exact pins — edit this
one when adding a library. `requirements-lock.txt` is the full `pip freeze` of a clean venv built
from it (Python 3.13, macOS) and pins every transitive package too; regenerate it after changing
`requirements.txt` (fresh venv → `pip install -r requirements.txt` → `pip freeze --exclude-editable`,
then keep the trailing `-e .`).

**Figures and notebook.** The committed `reports/figures/phase2_*.png` are **pixel-identical across
environments, but their bytes depend on the Pillow version** (the PNG encoder). They were generated with
Pillow 11.3; the lock file pins Pillow 13.0, so re-running the notebook there may show binary diffs on the
PNGs with no visual change. The notebook has **no automated test**: verify it with the `nbconvert`
command above, which must finish without errors and leave `notebooks/02_eda.ipynb` unchanged.

`prepare` validates every input against the data contract, writes the long daily table
(5,918,109 rows = 3,049 items × 1,941 days, ~17 MB Parquet) and a validation summary to
[`reports/phase1_data_validation.md`](../reports/phase1_data_validation.md). It fails loudly on a missing
raw file or any contract violation. Columns and semantics: [`data_dictionary.md`](data_dictionary.md).

## Project structure

```
demand-forecasting-inventory/
├── configs/            # YAML configs: data subset, backtest windows, cost & lead-time assumptions [H]
├── data/
│   ├── raw/            # original M5 CSVs (you download these — git-ignored)
│   ├── interim/        # validated Parquet tables (generated)
│   └── processed/      # feature tables (generated)
├── src/dfio/
│   ├── data/           # load, validate, reshape
│   ├── features/       # calendar, price, lag/rolling features
│   ├── forecasting/    # baselines, statistical & ML models (quantile output)
│   ├── evaluation/     # metrics, rolling-origin backtesting
│   ├── inventory/      # safety stock, reorder policies, allocation
│   ├── simulation/     # inventory simulator & KPIs
│   ├── app/            # calculations of the app, build commands, demo generator
│   └── stores.py       # settings of the second store
├── app/                # Streamlit app (reads artifacts only) and its synthetic demo data
├── artifacts/          # forecasts, policy parameters, simulation results (generated)
├── notebooks/          # narrative analysis & EDA (logic lives in src/)
├── reports/            # evaluation reports and figures
├── tests/              # pytest
└── docs/               # data acquisition, data dictionary, methodology, decision log
```
