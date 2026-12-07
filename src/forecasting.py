"""Monthly revenue forecasting with an honest out-of-sample backtest.

Three candidate models are compared on a held-out final year; the best by MAPE is
refit on all data to forecast the next months, with an interval from backtest error.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def monthly_series(df):
    s = df.groupby(df["order_date"].dt.to_period("M"))["sales"].sum()
    return s.asfreq("M")


def _design(idx, t0):
    t = np.arange(t0, t0 + len(idx))
    months = pd.get_dummies(pd.Index([p.month for p in idx]), dtype=float)
    months = months.reindex(columns=range(1, 13), fill_value=0.0)
    return np.column_stack([t, months.values])


def _trend_seasonal_fit_predict(train, horizon_idx):
    X = _design(train.index, 0)
    model = LinearRegression(fit_intercept=False).fit(X, np.log(train.values))
    Xf = _design(horizon_idx, len(train))
    return np.exp(model.predict(Xf))


def _seasonal_naive(train, horizon_idx):
    return np.array([train[p - 12] for p in horizon_idx])


def _seasonal_naive_growth(train, horizon_idx):
    last, prev = train.iloc[-12:].sum(), train.iloc[-24:-12].sum()
    return _seasonal_naive(train, horizon_idx) * (last / prev)


def _moving_average(train, horizon_idx):
    return np.repeat(train.iloc[-3:].mean(), len(horizon_idx))


MODELS = {
    "Moving average (3m)": _moving_average,
    "Seasonal naive": _seasonal_naive,
    "Seasonal naive x YoY growth": _seasonal_naive_growth,
    "Log-linear trend + month seasonality": _trend_seasonal_fit_predict,
}


def run_forecast(df, test_months=12, horizon=6):
    y = monthly_series(df)
    train, test = y.iloc[:-test_months], y.iloc[-test_months:]
    results = {}
    for name, fn in MODELS.items():
        pred = np.asarray(fn(train, test.index), dtype=float)
        mape = float(np.mean(np.abs((test.values - pred) / test.values)) * 100)
        mae = float(np.mean(np.abs(test.values - pred)))
        results[name] = {"mape_pct": round(mape, 1), "mae": round(mae, 0),
                         "pred": [round(float(v), 0) for v in pred]}
    best = min(results, key=lambda k: results[k]["mape_pct"])

    future_idx = pd.period_range(y.index[-1] + 1, periods=horizon, freq="M")
    fc = np.asarray(MODELS[best](y, future_idx), dtype=float)
    resid_sd = float(np.std(test.values - np.asarray(results[best]["pred"])))
    return {
        "history": {str(p): round(float(v), 2) for p, v in y.items()},
        "test_months": [str(p) for p in test.index],
        "backtest": results,
        "best_model": best,
        "forecast": {str(p): {"yhat": round(float(v), 0),
                              "lo": round(float(max(v - 1.28 * resid_sd, 0)), 0),
                              "hi": round(float(v + 1.28 * resid_sd), 0)}
                     for p, v in zip(future_idx, fc)},
    }
