"""Run the whole pipeline: load -> clean -> analyse -> segment -> forecast -> charts -> dashboard.

Usage:  python run_all.py [--data path/to/superstore.csv]
"""
import argparse
import json
import sys
import time
import urllib.request

from src import analysis, charts, cleaning, config, dashboard, forecasting, segmentation


def step(name):
    print(f"[{time.strftime('%H:%M:%S')}] {name}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.RAW_PATH))
    args = ap.parse_args(argv)

    path = args.data
    if not config.RAW_PATH.exists() and path == str(config.RAW_PATH):
        step("Downloading dataset")
        config.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.DATA_URL, config.RAW_PATH)

    step("Loading + cleaning")
    df, quality = cleaning.clean(cleaning.load_raw(path))
    config.CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_PATH, index=False)
    print(f"    {quality['rows_raw']:,} raw rows -> {quality['rows_clean']:,} clean rows")

    step("Customer segmentation (RFM + K-Means)")
    rfm, rfm_summary, rfm_meta = segmentation.segment_customers(df)

    step("Forecasting (backtest + forward forecast)")
    fc = forecasting.run_forecast(df)
    print(f"    best model: {fc['best_model']} (MAPE {fc['backtest'][fc['best_model']]['mape_pct']}%)")

    step("Analysis + insights")
    ins = analysis.build_insights(df, rfm_summary, rfm_meta, fc, quality)
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.INSIGHTS_PATH.write_text(json.dumps(ins, indent=2, default=str))
    config.REPORT_PATH.write_text(analysis.render_report(ins), encoding="utf-8")

    step("Charts")
    charts.make_all(df, ins)

    step("Dashboard")
    dashboard.build(ins)

    print("\nKey findings:")
    for i, f in enumerate(ins["findings"], 1):
        print(f"  {i}. {f}")
    print(f"\nOpen {config.DASH_PATH} in a browser. Report: {config.REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
