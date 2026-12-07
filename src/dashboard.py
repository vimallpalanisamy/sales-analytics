"""Build the self-contained dashboard by embedding computed insights as JSON."""
import json

from .config import DASH_PATH, DASH_TEMPLATE


def build(insights):
    html = DASH_TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(insights, default=str).replace("</", "<\\/")
    DASH_PATH.write_text(html.replace("__DATA__", payload), encoding="utf-8")
