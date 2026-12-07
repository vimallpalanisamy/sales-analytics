"""Data loading, validation and cleaning.

Design rule: never silently delete real business data. Rows are only dropped when
they are empty or exact duplicates; suspicious values are flagged and logged.
"""
import pandas as pd

from .config import DISCOUNT_BINS, DISCOUNT_LABELS

RENAME = {
    "Row ID": "row_id", "Order ID": "order_id", "Order Date": "order_date",
    "Ship Date": "ship_date", "Ship Mode": "ship_mode", "Customer ID": "customer_id",
    "Customer Name": "customer_name", "Segment": "segment", "Country": "country",
    "City": "city", "State": "state", "Postal Code": "postal_code", "Region": "region",
    "Product ID": "product_id", "Category": "category", "Sub-Category": "sub_category",
    "Product Name": "product_name", "Sales": "sales", "Quantity": "quantity",
    "Discount": "discount", "Profit": "profit",
}


def load_raw(path):
    return pd.read_csv(path)


def clean(df_raw):
    """Return (clean_df, quality_log)."""
    log = {"rows_raw": int(len(df_raw))}
    df = df_raw.rename(columns=RENAME).copy()

    # The source file has lookup tables (salespeople, returns) appended below the
    # orders. Real order lines have a numeric Row ID and an Order Date.
    non_order = pd.to_numeric(df["row_id"], errors="coerce").isna() | df["order_date"].isna()
    log["non_order_rows_dropped"] = int(non_order.sum())
    df = df[~non_order].copy()

    dups = df.duplicated(subset=[c for c in df.columns if c != "row_id"])
    log["duplicate_rows_dropped"] = int(dups.sum())
    df = df[~dups]

    df["order_date"] = pd.to_datetime(df["order_date"], format="%m/%d/%Y")
    df["ship_date"] = pd.to_datetime(df["ship_date"], format="%m/%d/%Y")
    for c in ["sales", "quantity", "discount", "profit"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    log["missing_postal_code"] = int(df["postal_code"].isna().sum())
    df["postal_code"] = df["postal_code"].astype("Int64").astype(str).str.zfill(5)
    df.loc[df["postal_code"] == "<NA>", "postal_code"] = None

    # Validation flags (kept in data, reported in log)
    df["ship_days"] = (df["ship_date"] - df["order_date"]).dt.days
    log["invalid_ship_dates"] = int((df["ship_days"] < 0).sum())
    log["non_positive_sales"] = int((df["sales"] <= 0).sum())
    log["discount_out_of_range"] = int(((df["discount"] < 0) | (df["discount"] > 1)).sum())
    log["remaining_nulls_core_cols"] = int(
        df[["sales", "quantity", "discount", "profit", "order_date"]].isna().sum().sum())

    # Feature engineering
    df["margin"] = df["profit"] / df["sales"]
    df["is_loss"] = df["profit"] < 0
    df["discount_band"] = pd.cut(df["discount"], bins=DISCOUNT_BINS,
                                 labels=DISCOUNT_LABELS)
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    df["weekday"] = df["order_date"].dt.day_name()

    # Outliers are FLAGGED, not removed (large orders are real revenue).
    q1, q3 = df["sales"].quantile([0.25, 0.75])
    df["is_sales_outlier"] = df["sales"] > q3 + 3 * (q3 - q1)
    log["sales_outliers_flagged_not_removed"] = int(df["is_sales_outlier"].sum())

    df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    log["rows_clean"] = int(len(df))
    log["date_range"] = [str(df["order_date"].min().date()),
                         str(df["order_date"].max().date())]
    return df, log
