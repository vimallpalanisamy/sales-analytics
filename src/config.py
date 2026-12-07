"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "superstore.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "superstore_clean.csv"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
INSIGHTS_PATH = OUT_DIR / "insights.json"
REPORT_PATH = OUT_DIR / "report.md"
DASH_TEMPLATE = ROOT / "dashboard" / "template.html"
DASH_PATH = ROOT / "dashboard" / "index.html"

DATA_URL = ("https://raw.githubusercontent.com/leonism/sample-superstore/"
            "master/data/superstore.csv")

DISCOUNT_BINS = [-0.001, 0.0, 0.10, 0.20, 0.30, 0.50, 1.0]
DISCOUNT_LABELS = ["0%", "1-10%", "11-20%", "21-30%", "31-50%", "51%+"]
RANDOM_STATE = 42
