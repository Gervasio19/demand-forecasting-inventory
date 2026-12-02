"""Data contract: pandera schemas for raw inputs and the long output table,
plus checks that span rows/tables in ways a column schema cannot express.

- Single-table rules (dtypes, nulls, ranges, key uniqueness) live in pandera schemas.
- Cross-table invariants of the transformation (sales conservation) and
  whole-table shape rules (row counts, per-item date coverage) are plain functions.
All failures raise :class:`DataContractError`.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from dfio.config import DataConfig
from dfio.data.errors import DataContractError
from dfio.data.load import EVENT_TYPES, SALES_ID_COLS, day_columns

MAX_FAILURE_ROWS = 20


def validate_frame(df: pd.DataFrame, schema: pa.DataFrameSchema, name: str) -> pd.DataFrame:
    """Validate lazily (collect every failure) and re-raise as DataContractError."""
    try:
        return schema.validate(df, lazy=True)
    except SchemaErrors as err:
        cases = err.failure_cases
        cols = [c for c in ("schema_context", "column", "check", "failure_case", "index") if c in cases]
        raise DataContractError(
            f"{name} violates its schema ({len(cases)} failure case(s)); first {MAX_FAILURE_ROWS}:\n"
            f"{cases[cols].head(MAX_FAILURE_ROWS).to_string()}"
        ) from err


# --------------------------------------------------------------------------- raw inputs


def calendar_schema(n_days: int, first_date: pd.Timestamp) -> pa.DataFrameSchema:
    """Calendar truncated to the horizon: d_1..d_n in order, continuous dates from first_date."""
    expected_d = day_columns(n_days)
    event = {
        "event_name_1": pa.Column("category", nullable=True),
        "event_type_1": pa.Column("category", pa.Check.isin(EVENT_TYPES), nullable=True),
        "event_name_2": pa.Column("category", nullable=True),
        "event_type_2": pa.Column("category", pa.Check.isin(EVENT_TYPES), nullable=True),
    }
    return pa.DataFrameSchema(
        {
            "date": pa.Column("datetime64[ns]", unique=True),
            "wm_yr_wk": pa.Column("int16"),
            "d": pa.Column(pd.StringDtype(), unique=True),
            **event,
            "snap": pa.Column("int8", pa.Check.isin([0, 1])),
        },
        checks=[
            pa.Check(lambda df: list(df["d"]) == expected_d, error=f"d must be exactly d_1..d_{n_days} in date order"),
            pa.Check(lambda df: df["date"].iloc[0] == first_date, error=f"d_1 must be {first_date.date()}"),
            pa.Check(
                lambda df: bool((df["date"].diff().dropna() == pd.Timedelta(days=1)).all()),
                error="dates must be continuous (1-day steps)",
            ),
        ],
        name="calendar",
    )


def sell_prices_schema(store_id: str) -> pa.DataFrameSchema:
    """Weekly prices of one store: positive, one row per (store, item, week)."""
    return pa.DataFrameSchema(
        {
            "store_id": pa.Column("category", pa.Check.eq(store_id)),
            "item_id": pa.Column("category"),
            "wm_yr_wk": pa.Column("int16"),
            "sell_price": pa.Column("float32", pa.Check.gt(0)),
        },
        unique=["store_id", "item_id", "wm_yr_wk"],
        name="sell_prices",
    )


def sales_wide_schema(n_days: int, store_id: str, categories: Sequence[str]) -> pa.DataFrameSchema:
    """Wide daily sales of one store: id columns, then d_1..d_n as non-negative int16."""
    id_cols = {c: pa.Column("category") for c in SALES_ID_COLS}
    id_cols["id"] = pa.Column("category", unique=True)
    id_cols["store_id"] = pa.Column("category", pa.Check.eq(store_id))
    id_cols["cat_id"] = pa.Column("category", pa.Check.isin(list(categories)))
    d_cols = {d: pa.Column("int16", pa.Check.ge(0)) for d in day_columns(n_days)}
    return pa.DataFrameSchema({**id_cols, **d_cols}, ordered=True, name="sales_wide")


def single_state(sales_wide: pd.DataFrame) -> str:
    """The one ``state_id`` of the (single-store) sales table; it selects the SNAP column."""
    states = sales_wide["state_id"].dropna().unique() if "state_id" in sales_wide else []
    if len(states) != 1:
        raise DataContractError(f"expected exactly one state_id in the sales data, found {list(states)}")
    return str(states[0])


# --------------------------------------------------------------------------- output


def sales_long_schema(cfg: DataConfig) -> pa.DataFrameSchema:
    """Schema of ``ca1_sales_long.parquet``."""
    cat = lambda *checks, nullable=False: pa.Column("category", list(checks), nullable=nullable)  # noqa: E731
    return pa.DataFrameSchema(
        {
            "id": cat(),
            "item_id": cat(),
            "dept_id": cat(),
            "cat_id": cat(pa.Check.isin(list(cfg.categories))),
            "store_id": cat(pa.Check.eq(cfg.store_id)),
            "d": cat(pa.Check.str_matches(r"^d_\d+$")),
            "date": pa.Column("datetime64[ns]", pa.Check.in_range(cfg.first_date, cfg.last_date)),
            "wm_yr_wk": pa.Column("int16"),
            "sales": pa.Column("int16", pa.Check.ge(0)),
            "sell_price": pa.Column("float32", pa.Check.gt(0), nullable=True),
            "is_active": pa.Column("bool"),
            "event_name_1": cat(nullable=True),
            "event_type_1": cat(pa.Check.isin(EVENT_TYPES), nullable=True),
            "event_name_2": cat(nullable=True),
            "event_type_2": cat(pa.Check.isin(EVENT_TYPES), nullable=True),
            "snap": pa.Column("bool"),
        },
        unique=["item_id", "date"],
        strict=True,
        ordered=True,
        name="sales_long",
    )


def check_sales_long_contract(long: pd.DataFrame, cfg: DataConfig) -> None:
    """Whole-table shape rules.

    Together with the schema's (item_id, date) uniqueness and date range, "every item
    has exactly n_days rows" implies every item covers every date: continuity.
    """
    problems = []
    expected_rows = cfg.n_series * cfg.n_days
    if len(long) != expected_rows:
        problems.append(f"row count {len(long):,} != {expected_rows:,} ({cfg.n_series} x {cfg.n_days})")
    n_items = long["item_id"].nunique()
    if n_items != cfg.n_series:
        problems.append(f"unique items {n_items:,} != {cfg.n_series:,}")
    per_item = long.groupby("item_id", observed=True).size()
    short = per_item[per_item != cfg.n_days]
    if len(short):
        problems.append(f"{len(short)} item(s) without exactly {cfg.n_days} days, e.g. {list(short.index[:5])}")
    if len(long) and (long["date"].min() != cfg.first_date or long["date"].max() != cfg.last_date):
        problems.append(
            f"date span {long['date'].min().date()}..{long['date'].max().date()} "
            f"!= {cfg.first_date.date()}..{cfg.last_date.date()}"
        )
    if list(long["d"].cat.categories) != day_columns(cfg.n_days) or not long["d"].cat.ordered:
        problems.append("d must be an ordered category d_1..d_n (numeric, not string order)")
    if problems:
        raise DataContractError("sales_long contract violated:\n  - " + "\n  - ".join(problems))


def check_active_prices(long: pd.DataFrame, n_samples: int = 10) -> None:
    """``sell_price`` may be null only while an item is inactive (not yet launched).

    A missing price after launch (e.g. a temporary delisting or discontinuation) is
    not filled silently: it fails the contract so the handling is decided explicitly.
    """
    bad = long["is_active"] & long["sell_price"].isna()
    n_bad = int(bad.sum())
    if n_bad:
        items = long.loc[bad, "item_id"].astype(str)
        counts = items.value_counts()
        sample = ", ".join(f"{i} ({n} rows)" for i, n in counts.head(n_samples).items())
        raise DataContractError(
            f"{n_bad:,} active row(s) across {len(counts)} item(s) have no sell_price. "
            f"Sample: {sample}. Decide how to handle them (no silent fill)."
        )


def check_inactive_no_sales(long: pd.DataFrame, n_samples: int = 10) -> None:
    """An item cannot sell before it is on the shelf: inactive rows must have zero sales.

    Besides the business rule, this partially detects day/date misalignment in the
    reshape, which sales conservation cannot (a permutation preserves the total).
    It only fires when misaligned sales land on pre-launch days.
    """
    bad = ~long["is_active"] & (long["sales"] > 0)
    n_bad = int(bad.sum())
    if n_bad:
        counts = long.loc[bad, "item_id"].astype(str).value_counts()
        sample = ", ".join(f"{i} ({n} rows)" for i, n in counts.head(n_samples).items())
        raise DataContractError(
            f"{n_bad:,} inactive row(s) across {len(counts)} item(s) have sales > 0 "
            f"(sales before the first priced week, or misaligned days). Sample: {sample}."
        )


def check_conservation(sales_wide: pd.DataFrame, long: pd.DataFrame, n_days: int) -> int:
    """Total units sold must be identical before and after reshaping. Returns the total."""
    wide_total = int(sales_wide[day_columns(n_days)].to_numpy(dtype="int64").sum())
    long_total = int(long["sales"].to_numpy(dtype="int64").sum())
    if wide_total != long_total:
        raise DataContractError(f"sales not conserved: wide total {wide_total:,} != long total {long_total:,}")
    return long_total
