"""Self-contained HTML export of one analysis run.

The file opens offline: Plotly's script is embedded once and every chart
stays interactive.  Markdown is rendered with raw HTML *disabled*, so text an
LLM wrote can never inject markup or script into the downloaded page.
"""

from __future__ import annotations

from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

import plotly.graph_objects as go
from markdown_it import MarkdownIt

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")

_STYLE = """
:root { color-scheme: dark; }
body { margin: 0; background: #05070d; color: #e6ecf5;
  font: 15px/1.65 Inter, "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", system-ui, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 40px 20px 64px; }
h1 { font-size: 30px; letter-spacing: -0.02em; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 40px 0 12px; padding-top: 16px; border-top: 1px solid rgba(148,163,184,.18); }
h3 { font-size: 16px; margin: 24px 0 8px; color: #b8c4d6; }
.meta { color: #93a0b5; font-size: 13px; margin: 0 0 24px; }
.note { border-left: 3px solid #f5b14c; padding: 8px 14px; background: #0b111d; color: #e6ecf5; }
.card { background: #0b111d; border: 1px solid rgba(148,163,184,.16); border-radius: 12px; padding: 12px; margin: 12px 0; }
.chart-caption { color: #93a0b5; font-size: 13px; margin: 4px 0 0; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid rgba(148,163,184,.14); }
code, pre { font-family: "JetBrains Mono", Consolas, monospace; font-size: 12.5px; }
pre { white-space: pre-wrap; word-break: break-word; background: #0b111d; padding: 14px;
  border-radius: 10px; border: 1px solid rgba(148,163,184,.16); max-height: 520px; overflow: auto; }
blockquote { margin: 0; padding: 8px 14px; border-left: 3px solid #f5b14c; background: #0b111d; }
a { color: #5eead4; }
"""


def _md(text: str) -> str:
    return _MARKDOWN.render(text or "")


def _figure_html(figure: go.Figure, include_js: bool) -> str:
    return figure.to_html(
        full_html=False,
        include_plotlyjs=True if include_js else False,
        config={"displaylogo": False, "responsive": True},
    )


def build_report_html(
    *,
    title: str,
    report_markdown: str,
    figures: Sequence[tuple[str, str, go.Figure]],
    agent_outputs: Sequence[tuple[str, str]],
    trace: Any,
    generated_at: datetime | None = None,
) -> str:
    """Assemble the page.  ``figures`` are ``(title, caption, figure)``."""

    stamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    charts = []
    for index, (chart_title, caption, figure) in enumerate(figures):
        charts.append(
            f"<h3>{escape(chart_title)}</h3>"
            f'<div class="card">{_figure_html(figure, include_js=index == 0)}</div>'
            f'<p class="chart-caption">{escape(caption)}</p>'
        )
    agents = "".join(
        f"<h3>{escape(name)}</h3><div class=\"card\">{_md(text)}</div>" for name, text in agent_outputs
    )
    trace_json = json.dumps(trace, ensure_ascii=False, indent=2, default=str)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_STYLE}</style></head><body><main>"
        f"<h1>{escape(title)}</h1>"
        f'<p class="meta">由 StockLens 產生於 {escape(stamp)}　·　僅描述上傳 CSV 或證交所的歷史日資料，不是即時行情</p>'
        f"{_md(report_markdown)}"
        + ("<h2>圖表</h2>" + "".join(charts) if charts else "")
        + ("<h2>各 Agent 原始輸出</h2>" + agents if agents else "")
        + f"<h2>執行紀錄</h2><pre>{escape(trace_json)}</pre>"
        '<p class="note"><b>僅供歷史資料分析與教學展示，不構成投資建議。</b></p>'
        "</main></body></html>"
    )


def safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z一-鿿._-]+", "_", text).strip("_")
    return cleaned[:80] or "report"


def write_report_file(html: str, name: str, directory: str | Path | None = None) -> Path:
    """Write the page to a fresh temporary folder and return the file path."""

    folder = Path(directory) if directory else Path(tempfile.mkdtemp(prefix="stocklens-report-"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{safe_filename(name)}.html"
    path.write_text(html, encoding="utf-8")
    return path


__all__ = ["build_report_html", "safe_filename", "write_report_file"]
