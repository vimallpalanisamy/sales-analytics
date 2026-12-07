"""Business analysis. Every insight sentence is generated from computed numbers."""
import numpy as np
import pandas as pd
from scipy import stats

from .config import DISCOUNT_LABELS


def format_inr(v, decimals=0):
    """Format a number in Indian numbering system (e.g. ₹12,34,567)."""
    sign = "-" if v < 0 else ""
    abs_v = abs(float(v))
    if decimals > 0:
        s = f"{abs_v:.{decimals}f}"
        int_part, dec_part = s.split(".")
        dec_str = f".{dec_part}"
    else:
        int_part = str(round(abs_v))
        dec_str = ""
    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        int_formatted = ",".join(reversed(groups)) + "," + last3
    else:
        int_formatted = int_part
    return f"{sign}₹{int_formatted}{dec_str}"


def money(v):
    return format_inr(v, decimals=0)


def pfmt(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def _agg(df, by):
    g = df.groupby(by, observed=True).agg(
        orders=("order_id", "nunique"), revenue=("sales", "sum"),
        profit=("profit", "sum"), units=("quantity", "sum"),
        avg_discount=("discount", "mean"))
    g["margin_pct"] = g["profit"] / g["revenue"] * 100
    return g.round(2)


def kpis(df):
    rev, prof = df["sales"].sum(), df["profit"].sum()
    return {
        "revenue": round(rev, 2), "profit": round(prof, 2),
        "margin_pct": round(prof / rev * 100, 2),
        "orders": int(df["order_id"].nunique()),
        "customers": int(df["customer_id"].nunique()),
        "aov": round(df.groupby("order_id")["sales"].sum().mean(), 2),
        "loss_line_pct": round(df["is_loss"].mean() * 100, 1),
    }


def yearly(df):
    y = _agg(df, "year")
    y["revenue_growth_pct"] = (y["revenue"].pct_change() * 100).round(1)
    y["profit_growth_pct"] = (y["profit"].pct_change() * 100).round(1)
    return y


def discount_analysis(df):
    bands = _agg(df, "discount_band").reindex(DISCOUNT_LABELS)
    high = df[df["discount"] > 0.20]
    low = df[df["discount"] <= 0.20]
    mw = stats.mannwhitneyu(high["margin"], low["margin"], alternative="less")
    rho, p_rho = stats.spearmanr(df["discount"], df["margin"])
    loss_total = df.loc[df["profit"] < 0, "profit"].sum()
    return {
        "bands": bands,
        "spearman_rho": round(float(rho), 3), "spearman_p": float(p_rho),
        "mannwhitney_p": float(mw.pvalue),
        "high_discount_profit": round(float(high["profit"].sum()), 2),
        "high_discount_revenue_share_pct": round(high["sales"].sum() / df["sales"].sum() * 100, 1),
        "high_discount_loss_share_pct": round(
            high.loc[high["profit"] < 0, "profit"].sum() / loss_total * 100, 1),
        "high_discount_line_share_pct": round(len(high) / len(df) * 100, 1),
    }


def build_insights(df, rfm_summary, rfm_meta, forecast, quality):
    k = kpis(df)
    yr = yearly(df)
    cat = _agg(df, "category").sort_values("profit", ascending=False)
    sub = _agg(df, ["category", "sub_category"]).sort_values("profit")
    reg = _agg(df, "region").sort_values("profit", ascending=False)
    state = _agg(df, "state").sort_values("profit")
    seg = _agg(df, "segment")
    ship = _agg(df, "ship_mode")
    disc = discount_analysis(df)

    loss_sub = sub[sub["profit"] < 0]
    loss_states = state[state["profit"] < 0]
    best_sub = sub.iloc[-1]
    best_sub_name = sub.index[-1][1]
    champs = rfm_summary.iloc[0]
    bt = forecast["backtest"]
    best = forecast["best_model"]

    findings = []
    findings.append(
        f"Revenue grew from {money(yr['revenue'].iloc[0])} ({yr.index[0]}) to "
        f"{money(yr['revenue'].iloc[-1])} ({yr.index[-1]}), but the overall margin is only "
        f"{k['margin_pct']:.1f}% and {k['loss_line_pct']:.0f}% of order lines lose money.")
    findings.append(
        f"Discounts above 20% are the main profit leak: they make up "
        f"{disc['high_discount_line_share_pct']}% of order lines and "
        f"{disc['high_discount_revenue_share_pct']}% of revenue, yet generate "
        f"{money(disc['high_discount_profit'])} profit and "
        f"{disc['high_discount_loss_share_pct']}% of all losses "
        f"(Mann-Whitney {pfmt(disc['mannwhitney_p'])}, Spearman rho={disc['spearman_rho']}).")
    if len(loss_sub):
        names = ", ".join(f"{i[1]} ({money(r.profit)})" for i, r in loss_sub.iterrows())
        findings.append(f"Loss-making sub-categories: {names}.")
    findings.append(
        f"{best_sub_name} is the most profitable sub-category "
        f"({money(best_sub['profit'])} at {best_sub['margin_pct']:.1f}% margin).")
    if len(loss_states):
        findings.append(
            f"{len(loss_states)} states are unprofitable overall; the worst is "
            f"{loss_states.index[0]} ({money(loss_states['profit'].iloc[0])}).")
    findings.append(
        f"RFM + K-Means (k={rfm_meta['best_k']}, silhouette "
        f"{rfm_meta['silhouette_by_k'][rfm_meta['best_k']]:.2f}) finds '{rfm_summary.index[0]}': "
        f"{int(champs['customers'])} customers producing {champs['revenue_share_pct']}% of revenue.")
    findings.append(
        f"Forecast backtest on {forecast['test_months'][0]}..{forecast['test_months'][-1]}: "
        f"best model '{best}' has MAPE {bt[best]['mape_pct']}% vs "
        f"{bt['Seasonal naive']['mape_pct']}% for a seasonal-naive baseline and "
        f"{bt['Moving average (3m)']['mape_pct']}% for a moving average.")

    recs = [
        "Cap discounts at 20% (or require approval above it); re-price or stop deep-discounting "
        "the loss-making sub-categories.",
        "Review pricing/supplier cost for the unprofitable sub-categories before further promotion.",
        "Investigate unprofitable states for shipping cost and discount policy differences.",
        "Run retention campaigns for the 'Lapsed' segment and loyalty offers for 'Champions'.",
        "Plan inventory and staffing against the seasonal forecast (Q4 peak).",
    ]
    return {
        "kpis": k, "quality": quality,
        "yearly": yr.astype(object).where(yr.notna(), None).reset_index().to_dict("records"),
        "category": cat.reset_index().to_dict("records"),
        "sub_category": sub.reset_index().to_dict("records"),
        "region": reg.reset_index().to_dict("records"),
        "state_bottom": state.head(8).reset_index().to_dict("records"),
        "state_top": state.tail(8).iloc[::-1].reset_index().to_dict("records"),
        "customer_segment": seg.reset_index().to_dict("records"),
        "ship_mode": ship.reset_index().to_dict("records"),
        "discount": {**{k2: v for k2, v in disc.items() if k2 != "bands"},
                     "bands": disc["bands"].reset_index().to_dict("records")},
        "rfm": rfm_summary.reset_index().to_dict("records"),
        "rfm_meta": rfm_meta, "forecast": forecast,
        "findings": findings, "recommendations": recs,
    }


def render_report(ins):
    k = ins["kpis"]
    lines = ["# Sales Analytics Report", "",
             f"Data: {ins['quality']['rows_clean']:,} order lines, "
             f"{ins['quality']['date_range'][0]} to {ins['quality']['date_range'][1]}", "",
             "## KPIs", "",
             f"- Revenue: {money(k['revenue'])}", f"- Profit: {money(k['profit'])} ({k['margin_pct']}% margin)",
             f"- Orders: {k['orders']:,} | Customers: {k['customers']:,} | AOV: {format_inr(k['aov'], decimals=2)}", "",
             "## Key findings", ""]
    lines += [f"{i}. {f}" for i, f in enumerate(ins["findings"], 1)]
    lines += ["", "## Recommendations", ""]
    lines += [f"{i}. {r}" for i, r in enumerate(ins["recommendations"], 1)]
    lines += ["", "## Forecast backtest (hold-out year)", "", "| Model | MAPE % | MAE (₹) |", "|---|---|---|"]
    for n, r in ins["forecast"]["backtest"].items():
        lines.append(f"| {n} | {r['mape_pct']} | {money(r['mae'])} |")
    lines += ["", "## Data quality log", ""]
    lines += [f"- {k2}: {v}" for k2, v in ins["quality"].items()]
    return "\n".join(lines) + "\n"
