"""Interactive Streamlit web application for the Sales Analytics pipeline."""
import json
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analysis, cleaning, config, forecasting, segmentation

st.set_page_config(
    page_title="Sales Analytics & Profit-Leakage App",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_and_clean(file_bytes=None):
    """Load default Superstore CSV (downloading if missing) or uploaded CSV."""
    if file_bytes is not None:
        raw = pd.read_csv(file_bytes)
    else:
        if not config.RAW_PATH.exists():
            config.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(config.DATA_URL, config.RAW_PATH)
        raw = cleaning.load_raw(config.RAW_PATH)
    return cleaning.clean(raw)


@st.cache_data(show_spinner="Running RFM segmentation & forecast...")
def run_models(df):
    """Run customer segmentation and revenue forecasting on the dataset."""
    rfm, rfm_summary, rfm_meta = segmentation.segment_customers(df)
    fc = None
    if df["month"].nunique() >= 36:
        fc = forecasting.run_forecast(df)
    return rfm, rfm_summary, rfm_meta, fc


def main():
    st.title("📊 Sales Analytics: Where Is the Profit Leaking?")
    st.caption(
        "Interactive analytics app built on a modular Python pipeline "
        "(cleaning, statistical tests, RFM + K-Means segmentation, and backtested forecasting)."
    )

    # --- Sidebar: Data Source & Filters ---
    st.sidebar.header("1. Data Source")
    uploaded = st.sidebar.file_uploader(
        "Upload a retail CSV (optional)",
        type=["csv"],
        help="Uses Superstore schema (Row ID, Order ID, Order Date, Ship Date, Customer ID, Sales, Quantity, Discount, Profit, etc.).",
    )

    try:
        df_all, quality = load_and_clean(uploaded)
    except Exception as exc:
        st.error(f"Could not load/clean the CSV: {exc}")
        st.stop()

    st.sidebar.header("2. Slice & Filter")
    years = sorted(df_all["year"].unique().tolist())
    sel_years = st.sidebar.multiselect("Year", years, default=years)

    categories = sorted(df_all["category"].dropna().unique().tolist())
    sel_cats = st.sidebar.multiselect("Category", categories, default=categories)

    regions = sorted(df_all["region"].dropna().unique().tolist())
    sel_regs = st.sidebar.multiselect("Region", regions, default=regions)

    segments = sorted(df_all["segment"].dropna().unique().tolist())
    sel_segs = st.sidebar.multiselect("Customer Segment", segments, default=segments)

    df = df_all[
        df_all["year"].isin(sel_years)
        & df_all["category"].isin(sel_cats)
        & df_all["region"].isin(sel_regs)
        & df_all["segment"].isin(sel_segs)
    ].copy()

    if df.empty:
        st.warning("No rows match the selected filters. Adjust your sidebar filters.")
        st.stop()

    st.sidebar.header("3. Discount Cap Simulator")
    cap_pct = st.sidebar.slider(
        "Simulate max allowed discount (%)",
        min_value=0,
        max_value=80,
        value=20,
        step=5,
        help="Estimates upper-bound profit impact if losses on orders above this discount cap were avoided.",
    )

    # --- Compute metrics ---
    k = analysis.kpis(df)
    rfm_all, rfm_summary_all, rfm_meta_all, fc_all = run_models(df_all)

    # --- Top KPI Row ---
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Revenue", analysis.money(k["revenue"]))
    c2.metric("Profit", analysis.money(k["profit"]))
    c3.metric("Profit Margin", f"{k['margin_pct']:.1f}%")
    c4.metric("Orders", f"{k['orders']:,}")
    c5.metric("Customers", f"{k['customers']:,}")
    c6.metric("Loss-Making Lines", f"{k['loss_line_pct']:.1f}%")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview & Profit Leaks",
        "Discount Simulator & Stats",
        "Customer Segments (RFM)",
        "Revenue Forecast",
        "Data Quality & Export",
    ])

    # === TAB 1: Overview & Profit Leaks ===
    with tab1:
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Profit Margin by Discount Band")
            bands = (
                df.groupby("discount_band", observed=True)
                .agg(revenue=("sales", "sum"), profit=("profit", "sum"), lines=("sales", "size"))
                .reindex(config.DISCOUNT_LABELS)
                .reset_index()
            )
            bands["margin_pct"] = (bands["profit"] / bands["revenue"] * 100).round(1)
            bands["color"] = np.where(bands["margin_pct"] >= 0, "Profitable", "Loss-making")
            fig_disc = px.bar(
                bands,
                x="discount_band",
                y="margin_pct",
                color="color",
                color_discrete_map={"Profitable": "#16a34a", "Loss-making": "#dc2626"},
                hover_data={"revenue": ":,.0f", "profit": ":,.0f", "lines": ":,"},
                labels={"discount_band": "Discount Band", "margin_pct": "Profit Margin (%)"},
            )
            fig_disc.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_disc, use_container_width=True)

        with col_b:
            st.subheader("Profit by Sub-Category")
            sub = (
                df.groupby("sub_category", observed=True)
                .agg(revenue=("sales", "sum"), profit=("profit", "sum"))
                .sort_values("profit")
                .reset_index()
            )
            sub["color"] = np.where(sub["profit"] >= 0, "Profitable", "Loss-making")
            fig_sub = px.bar(
                sub,
                x="profit",
                y="sub_category",
                orientation="h",
                color="color",
                color_discrete_map={"Profitable": "#2563eb", "Loss-making": "#dc2626"},
                hover_data={"revenue": ":,.0f", "profit": ":,.0f"},
                labels={"profit": "Profit (₹)", "sub_category": ""},
            )
            fig_sub.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_sub, use_container_width=True)

        st.subheader("Top & Bottom States by Profit")
        state_pnl = (
            df.groupby("state", observed=True)
            .agg(revenue=("sales", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"))
            .sort_values("profit")
            .reset_index()
        )
        state_pnl["margin_pct"] = (state_pnl["profit"] / state_pnl["revenue"] * 100).round(1)
        extremes = pd.concat([state_pnl.head(8), state_pnl.tail(8)]).drop_duplicates("state")
        extremes["color"] = np.where(extremes["profit"] >= 0, "Profitable", "Loss-making")
        fig_state = px.bar(
            extremes,
            x="profit",
            y="state",
            orientation="h",
            color="color",
            color_discrete_map={"Profitable": "#16a34a", "Loss-making": "#dc2626"},
            hover_data={"revenue": ":,.0f", "margin_pct": True, "orders": True},
            labels={"profit": "Profit (₹)", "state": ""},
        )
        fig_state.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig_state, use_container_width=True)

    # === TAB 2: Discount Simulator & Stats ===
    with tab2:
        st.subheader(f"What-If Analysis: Capping Discounts at {cap_pct}%")
        cap = cap_pct / 100.0
        above_cap = df[df["discount"] > cap]
        avoided_loss = abs(float(above_cap.loc[above_cap["profit"] < 0, "profit"].sum()))
        sim_profit = k["profit"] + avoided_loss
        sim_margin = (sim_profit / k["revenue"] * 100) if k["revenue"] else 0.0
        lift_pct = (avoided_loss / k["profit"] * 100) if k["profit"] > 0 else 0.0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Order Lines Above Cap", f"{len(above_cap):,}", f"{len(above_cap)/len(df)*100:.1f}% of lines")
        s2.metric("Losses Above Cap", analysis.money(avoided_loss))
        s3.metric("Simulated Profit (Upper Bound)", analysis.money(sim_profit), f"+{lift_pct:.1f}%")
        s4.metric("Simulated Margin", f"{sim_margin:.1f}%", f"+{sim_margin - k['margin_pct']:.1f} pp")
        st.caption(
            "Note: Upper-bound estimate assuming losses on orders above the cap are avoided without losing order volume."
        )

        st.divider()
        st.subheader("Statistical Evidence (Discount vs. Margin)")
        high = df[df["discount"] > 0.20]
        low = df[df["discount"] <= 0.20]
        if len(high) > 0 and len(low) > 0:
            disc = analysis.discount_analysis(df)
            st.markdown(
                f"- **Mann-Whitney U test** (`discount > 20%` vs `<= 20%`): **{analysis.pfmt(disc['mannwhitney_p'])}** "
                f"(statistically significant margin drop).\n"
                f"- **Spearman rank correlation** (discount vs. margin): **rho = {disc['spearman_rho']}**.\n"
                f"- Orders with `>20%` discount represent **{disc['high_discount_line_share_pct']}%** of lines and "
                f"**{disc['high_discount_revenue_share_pct']}%** of revenue, but account for "
                f"**{disc['high_discount_loss_share_pct']}%** of all losses."
            )
        else:
            st.info("Need both `>20%` and `<=20%` discounted orders in the current filter to run Mann-Whitney U.")

    # === TAB 3: Customer Segments (RFM) ===
    with tab3:
        st.subheader(
            f"RFM + K-Means Customer Segmentation (k={rfm_meta_all['best_k']}, "
            f"silhouette={rfm_meta_all['silhouette_by_k'][rfm_meta_all['best_k']]:.2f})"
        )
        st.caption("Computed across the full cleaned dataset so customer lifetime recency/frequency is accurate.")
        rfm_disp = rfm_summary_all.reset_index()
        col_rfm1, col_rfm2 = st.columns([1.1, 1.3])
        with col_rfm1:
            st.dataframe(rfm_disp, use_container_width=True, hide_index=True)
        with col_rfm2:
            fig_rfm = px.bar(
                rfm_disp,
                x="segment",
                y="revenue_share_pct",
                color="segment",
                text="revenue_share_pct",
                hover_data={"customers": True, "avg_orders": True, "avg_spend": ":,.0f", "profit": ":,.0f"},
                labels={"segment": "Segment", "revenue_share_pct": "Share of Revenue (%)"},
            )
            fig_rfm.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_rfm.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_rfm, use_container_width=True)

    # === TAB 4: Revenue Forecast ===
    with tab4:
        if fc_all is None:
            st.info("At least 36 months of history are required to run the 12-month backtest and forecast.")
        else:
            best = fc_all["best_model"]
            best_mape = fc_all["backtest"][best]["mape_pct"]
            st.subheader(f"Monthly Revenue & 6-Month Forecast ({best}, Backtest MAPE: {best_mape}%)")

            hist_df = pd.DataFrame(
                [{"month": m, "revenue": v} for m, v in fc_all["history"].items()]
            )
            fc_df = pd.DataFrame(
                [{"month": m, **vals} for m, vals in fc_all["forecast"].items()]
            )

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(
                x=hist_df["month"], y=hist_df["revenue"],
                mode="lines+markers", name="Historical Revenue",
                line=dict(color="#2563eb", width=2),
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc_df["month"], y=fc_df["yhat"],
                mode="lines+markers", name="Forecast",
                line=dict(color="#16a34a", width=2, dash="dash"),
            ))
            fig_fc.add_trace(go.Scatter(
                x=pd.concat([fc_df["month"], fc_df["month"][::-1]]),
                y=pd.concat([fc_df["hi"], fc_df["lo"][::-1]]),
                fill="toself",
                fillcolor="rgba(22, 163, 74, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="~80% Interval",
            ))
            fig_fc.update_layout(height=380, xaxis_title="Month", yaxis_title="Revenue (₹)")
            st.plotly_chart(fig_fc, use_container_width=True)

            st.subheader("Out-of-Sample Backtest Comparison (Final 12 Months)")
            bt_rows = [
                {"Model": name, "MAPE (%)": vals["mape_pct"], "MAE (₹)": analysis.money(vals["mae"])}
                for name, vals in fc_all["backtest"].items()
            ]
            st.dataframe(
                pd.DataFrame(bt_rows).sort_values("MAPE (%)"),
                use_container_width=True,
                hide_index=True,
            )

    # === TAB 5: Data Quality & Export ===
    with tab5:
        st.subheader("Data Quality Audit Log")
        st.json(quality)

        if fc_all is not None:
            ins_all = analysis.build_insights(df_all, rfm_summary_all, rfm_meta_all, fc_all, quality)
            report_md = analysis.render_report(ins_all)
            insights_json = json.dumps(ins_all, indent=2, default=str)
        else:
            report_md = None
            insights_json = None

        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download Cleaned CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="superstore_clean.csv",
            mime="text/csv",
        )
        if report_md:
            d2.download_button(
                "Download Report (Markdown)",
                data=report_md.encode("utf-8"),
                file_name="report.md",
                mime="text/markdown",
            )
        if insights_json:
            d3.download_button(
                "Download Insights (JSON)",
                data=insights_json.encode("utf-8"),
                file_name="insights.json",
                mime="application/json",
            )

        st.subheader("Cleaned Data Preview (First 100 Rows)")
        st.dataframe(df.head(100), use_container_width=True)


if __name__ == "__main__":
    main()
