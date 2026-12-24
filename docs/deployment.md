# Deploying the app (demo mode only)

Nothing has been deployed yet. This guide is for the owner of the project.

**Two rules first (D215, D216, D228):**

1. Only the synthetic demo may be published. The full mode holds M5 data and runs on your own computer only.
2. This repository must stay **private** until its git history is handled in Phase 10: old commits contain a few M5 rows. A deployed app does not need a public repository.

## 1. Check on your computer

```bash
python -m pytest tests/test_app_core.py tests/test_app_build.py tests/test_app_pages.py tests/test_app_demo.py tests/test_no_m5_rows.py
git status                       # nothing below artifacts/ or data/ may be staged
git ls-files artifacts data      # may list only .gitkeep files and data/raw/README.md
```

Then see what a visitor would see, in a fresh environment without the pipeline:

```bash
git clone . ../app-check
cd ../app-check
python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Every page must show the yellow **DEMO: SYNTHETIC DATA** banner, and "Demo (synthetic)" must be the only data choice.

## 2. Choose where the code comes from

- **From this private repository.** Push the app commits, then give Streamlit Community Cloud access to private repositories when it asks. Check the current limits for private
  apps on Streamlit's site, and who may open the app in its sharing settings.
- **From a new, separate repository without the old history.** Copy only `app/`, `src/`, `.streamlit/` and `.gitattributes` from a fresh clone, and commit them as a first commit.
  Do not push branches of this repository there: that would copy the history.

## 3. Deploy on Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
2. Repository and branch: as chosen above. **Main file path: `app/streamlit_app.py`**.
3. Open **Advanced settings** and choose **Python 3.13**. The default is another version, for which the pinned packages were not tested.
4. No secrets are needed. Choose **Deploy**.

The service installs `app/requirements.txt`, because it looks next to the main file first ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)).
The app needs about 250 MB of memory; the limit is about 2.7 GB. An app without visitors sleeps after 12 hours and wakes up on the next visit
([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)).

## 4. After deploying

- Open all six pages in both languages. The demo banner must be there on each.
- Download the order list: item codes start with `DEMO_`.
- Stop the app at once if you ever see an item code of M5 (`FOODS_…`, `HOBBIES_…`, `HOUSEHOLD_…`).

## The full mode is for your computer

```bash
python -m dfio build-app-data                                        # about 4 minutes; needs the results of Phases 5-8
streamlit run app/streamlit_app.py --server.address localhost
```

Without `--server.address localhost` other computers on your network could reach the app, so it then offers the demo only (D231).
Never copy `artifacts/app/` to a server or into git.
