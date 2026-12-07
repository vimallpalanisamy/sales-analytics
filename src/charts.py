"""Static PNG charts (matplotlib)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import CHART_DIR

BLUE, RED, GREEN, GREY = "#2563eb", "#dc2626", "#16a34a", "#6b7280"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10})


def _save(fig, name):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / name)
    plt.close(fig)


def make_all(df, ins):
    # 1 Monthly revenue + forecast
    fc = ins["forecast"]
    hist = pd.Series(fc["history"])
    f = pd.DataFrame(fc["forecast"]).T
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pd.to_datetime(hist.index), hist.values, color=BLUE, label="Actual revenue")
    fx = pd.to_datetime(f.index)
    ax.plot(fx, f["yhat"], color=RED, ls="--", label=f"Forecast ({fc['best_model']})")
    ax.fill_between(fx, f["lo"], f["hi"], color=RED, alpha=0.15, label="~80% interval")
    ax.set_title("Monthly revenue and 6-month forecast")
    ax.set_ylabel("Revenue ($)"); ax.legend()
    _save(fig, "01_monthly_revenue_forecast.png")

    # 2 Sub-category profit
    s = pd.DataFrame(ins["sub_category"]).sort_values("profit")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(s["sub_category"], s["profit"], [RED if v < 0 else GREEN for v in s["profit"]])
    ax.set_title("Profit by sub-category"); ax.set_xlabel("Profit ($)")
    _save(fig, "02_subcategory_profit.png")

    # 3 Discount vs margin
    b = pd.DataFrame(ins["discount"]["bands"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(b["discount_band"], b["margin_pct"], color=[RED if v < 0 else BLUE for v in b["margin_pct"]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Profit margin by discount band"); ax.set_ylabel("Margin (%)"); ax.set_xlabel("Discount")
    _save(fig, "03_discount_vs_margin.png")

    # 4 State profit extremes
    st = pd.DataFrame(ins["state_bottom"][::-1] + ins["state_top"][::-1])
    st = st.sort_values("profit")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(st["state"], st["profit"], color=[RED if v < 0 else GREEN for v in st["profit"]])
    ax.set_title("Most and least profitable states"); ax.set_xlabel("Profit ($)")
    _save(fig, "04_state_profit.png")

    # 5 RFM segments
    r = pd.DataFrame(ins["rfm"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(r["segment"], r["customers"], color=BLUE); axes[0].set_title("Customers per segment")
    axes[1].bar(r["segment"], r["revenue_share_pct"], color=GREEN); axes[1].set_title("Revenue share (%)")
    for a in axes: a.tick_params(axis="x", rotation=20)
    _save(fig, "05_rfm_segments.png")

    # 6 Category revenue vs profit
    c = pd.DataFrame(ins["category"])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(c)); w = 0.38
    ax.bar([i - w / 2 for i in x], c["revenue"], w, label="Revenue", color=BLUE)
    ax.bar([i + w / 2 for i in x], c["profit"], w, label="Profit", color=GREEN)
    ax.set_xticks(list(x)); ax.set_xticklabels(c["category"]); ax.legend()
    ax.set_title("Revenue vs profit by category")
    _save(fig, "06_category.png")
