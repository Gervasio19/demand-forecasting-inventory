# app/

Weekly order planner (Streamlit, Phase 9). It only **reads** prepared files; it never trains a model or runs a simulation.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py --server.address localhost
```

| Path | Content |
|---|---|
| `streamlit_app.py`, `ui.py`, `views/` | entry point, shared parts, one file per page |
| `i18n/en.json`, `i18n/vi.json` | all texts, same keys |
| `study_results.json` | criteria and headline totals of the M5 study, written by `python -m dfio build-app-data` |
| `demo_data/` | **synthetic** shop, written by `python -m dfio build-demo` |

The calculations are in `src/dfio/app/`. Full mode: [`docs/deployment.md`](../docs/deployment.md#the-full-mode-is-for-your-computer).
