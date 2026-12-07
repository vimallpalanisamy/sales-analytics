import numpy as np
import pandas as pd
import pytest

from src import analysis, cleaning, config, forecasting, segmentation


@pytest.fixture(scope="module")
def clean_df():
    df, log = cleaning.clean(cleaning.load_raw(config.RAW_PATH))
    return df, log


def test_cleaning_drops_only_empty_rows(clean_df):
    df, log = clean_df
    assert log["rows_clean"] == len(df)
    assert log["rows_raw"] - log["non_order_rows_dropped"] - log["duplicate_rows_dropped"] == len(df)


def test_no_nulls_in_core_columns(clean_df):
    df, log = clean_df
    assert log["remaining_nulls_core_cols"] == 0
    assert df["order_id"].notna().all()


def test_valid_ranges(clean_df):
    df, _ = clean_df
    assert df["discount"].between(0, 1).all()
    assert (df["quantity"] > 0).all()
    assert (df["ship_days"] >= 0).all()


def test_profit_reconciles(clean_df):
    df, _ = clean_df
    assert np.isclose(analysis.kpis(df)["profit"], df["profit"].sum())
    assert np.allclose(df["margin"], df["profit"] / df["sales"])


def test_large_orders_are_kept(clean_df):
    df, log = clean_df
    assert df["sales"].max() > 10000          # outliers flagged, not deleted
    assert log["sales_outliers_flagged_not_removed"] > 0


def test_rfm_covers_every_customer(clean_df):
    df, _ = clean_df
    rfm, summary, meta = segmentation.segment_customers(df)
    assert len(rfm) == df["customer_id"].nunique()
    assert summary["customers"].sum() == len(rfm)
    assert meta["best_k"] in (3, 4, 5)


def test_forecast_beats_or_matches_naive_and_is_positive(clean_df):
    df, _ = clean_df
    fc = forecasting.run_forecast(df)
    bt = fc["backtest"]
    assert bt[fc["best_model"]]["mape_pct"] <= bt["Moving average (3m)"]["mape_pct"]
    assert all(v["yhat"] > 0 and v["lo"] <= v["yhat"] <= v["hi"] for v in fc["forecast"].values())
    assert len(fc["forecast"]) == 6
