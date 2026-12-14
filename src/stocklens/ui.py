"""Presentation helpers for the Gradio front end.

Everything here turns *already computed* values into HTML or Plotly figures.
No metric is calculated or invented in this module: KPI cards read the dict
returned by :func:`stocklens.analysis.calculate_metrics`, and the pipeline
panel only shows states that ``app.py`` reports as they actually happen.
Static markup, CSS and JavaScript live in ``assets/`` so they stay editable
outside Python strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from html import escape
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"

# Palette shared with assets/styles.css.
INK = "#05070d"
TEXT = "#e6ecf5"
MUTED = "#93a0b5"
GRID = "rgba(148, 163, 184, 0.10)"
BLUE = "#4c8dff"
TEAL = "#2dd4bf"
VIOLET = "#a596ff"
ROSE = "#f47185"


# --------------------------------------------------------------------------- #
# Static assets
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=None)
def read_asset(relative_path: str) -> str:
    """Return the text of a file in ``assets/`` (cached for the process)."""

    return (ASSETS_DIR / relative_path).read_text(encoding="utf-8")


def render_template(name: str) -> str:
    """Load ``assets/templates/<name>.html`` and inline the logo."""

    logo = read_asset("logo.svg").strip()
    return read_asset(f"templates/{name}.html").replace("{{LOGO}}", logo)


def page_head() -> str:
    """``<head>`` additions: the animation script, inlined so no route is needed."""

    script = read_asset("animations.js")
    return (
        '<meta name="theme-color" content="#05070d">\n'
        f"<script>\n{script}\n</script>"
    )


def section_heading(index: str, title: str, lede: str, anchor: str | None = None) -> str:
    """A section intro block (eyebrow number, title, one line of context)."""

    anchor_attr = f' id="{escape(anchor)}"' if anchor else ""
    return (
        f'<div class="sl-section-head" data-reveal{anchor_attr}>'
        f'<p class="sl-eyebrow">{escape(index)}</p>'
        f'<h2 class="sl-h2">{escape(title)}</h2>'
        f'<p class="sl-lede">{escape(lede)}</p>'
        "</div>"
    )


# --------------------------------------------------------------------------- #
# Live pipeline status
# --------------------------------------------------------------------------- #

PIPELINE_STAGES: tuple[tuple[str, str, str], ...] = (
    ("tool", "Python Tool", "驗證 CSV 並計算指標"),
    ("planner", "Planner", "建立分析計畫"),
    ("analyst", "Analyst", "解讀工具數據"),
    ("critic", "Critic", "檢查結論"),
    ("report", "最終報告", "組裝報告與紀錄"),
)

_STATE_LABELS = {
    "idle": "等待中",
    "active": "執行中",
    "done": "完成",
    "error": "失敗",
}

# Modes recorded by stocklens.agents.AgentTrace.
AGENT_MODE_LABELS = {
    "deterministic": "離線規則",
    "llm": "Gemini",
    "fallback_error": "Gemini 呼叫失敗，改用離線規則",
    "fallback_empty": "Gemini 回應為空，改用離線規則",
    "fallback_safety": "Gemini 回應含交易指示，已改用離線規則",
}


_TAB_KEYS = ("planner", "analyst", "critic", "report")


@dataclass(frozen=True)
class StageState:
    state: str = "idle"
    detail: str = ""


def render_pipeline(
    states: Mapping[str, StageState] | None = None,
    headline: str = "尚未開始：上傳 CSV 或載入範例資料後，按下「開始多 Agent 分析」。",
) -> str:
    """Render the five-stage status list shown beside the inputs.

    ``states`` maps stage keys (see :data:`PIPELINE_STAGES`) to their real
    state. Missing keys render as idle.
    """

    states = states or {}
    items = []
    for index, (key, name, default_detail) in enumerate(PIPELINE_STAGES, start=1):
        stage = states.get(key, StageState())
        state = stage.state if stage.state in _STATE_LABELS else "idle"
        detail = stage.detail or default_detail
        current = ' aria-current="step"' if state == "active" else ""
        # Finished agent stages link to their output tab (handled in animations.js).
        if state == "done" and key in _TAB_KEYS and states.get("report", StageState()).state == "done":
            status = (
                f'<button type="button" class="sl-pipe__open" data-open-tab="{key}" '
                f'aria-label="查看 {escape(name)} 的輸出">查看輸出</button>'
            )
        else:
            status = f'<span class="sl-pipe__state sl-mono">{_STATE_LABELS[state]}</span>'
        items.append(
            f'<li class="sl-pipe__item is-{state}" data-stage="{key}"{current}>'
            f'<span class="sl-pipe__num sl-mono">{index:02d}</span>'
            f'<span class="sl-pipe__body"><b>{escape(name)}</b>'
            f"<small>{escape(detail)}</small></span>"
            f"{status}"
            "</li>"
        )
    return (
        '<div class="sl-pipe" role="status" aria-live="polite">'
        f'<p class="sl-pipe__headline">{escape(headline)}</p>'
        f'<ol class="sl-pipe__list">{"".join(items)}</ol>'
        "</div>"
    )


# --------------------------------------------------------------------------- #
# KPI dashboard
# --------------------------------------------------------------------------- #


def _fmt_percent(value: Any, signed: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:+.2f}%" if signed else f"{number:.2f}%"


def _sparkline(closes: Sequence[float], width: int = 120, height: int = 32) -> str:
    """Tiny inline SVG of the uploaded closes (real data, no axes)."""

    values = [float(v) for v in closes if v is not None and math.isfinite(float(v))]
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    step = width / (len(values) - 1)
    points = " ".join(
        f"{i * step:.1f},{height - 2 - (v - low) / span * (height - 4):.1f}"
        for i, v in enumerate(values)
    )
    return (
        f'<svg class="sl-kpi__spark" viewBox="0 0 {width} {height}" '
        'preserveAspectRatio="none" aria-hidden="true">'
        f'<polyline points="{points}" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )


def render_kpis(
    metrics: Mapping[str, Any] | None = None,
    closes: Sequence[float] | None = None,
) -> str:
    """Six KPI tiles. With no metrics, an explicit empty state (no fake numbers)."""

    empty = not metrics
    m = metrics or {}

    period_return = m.get("period_return_percent")
    try:
        trend = "up" if float(period_return) >= 0 else "down"
    except (TypeError, ValueError):
        trend = "flat"

    if empty:
        period = "—"
        period_sub = "上傳資料後顯示"
        return_sub = "期初 → 期末收盤"
    else:
        period = f'{escape(str(m.get("start_date", "—")))}<i>→</i>{escape(str(m.get("end_date", "—")))}'
        period_sub = "依 CSV 的 Date 欄位"
        try:
            return_sub = f'收盤 {float(m["start_close"]):,.2f} → {float(m["end_close"]):,.2f}'
        except (KeyError, TypeError, ValueError):
            return_sub = "期初 → 期末收盤"

    tiles = [
        (
            "期間報酬率",
            _fmt_percent(period_return, signed=True),
            return_sub,
            f"sl-kpi--lead is-{trend}",
            "" if empty else _sparkline(closes or []),
        ),
        ("日報酬波動度", _fmt_percent(m.get("daily_volatility_percent")), "日報酬標準差", "", ""),
        (
            "年化歷史波動度",
            _fmt_percent(m.get("annualized_historical_volatility_percent")),
            "以 252 個交易日換算",
            "",
            "",
        ),
        ("最大歷史回撤", _fmt_percent(m.get("max_drawdown_percent")), "相對前高的最大跌幅", "is-down" if not empty else "", ""),
        (
            "有效交易日",
            "—" if empty else f'{int(m.get("observations", 0)):,}<i>筆</i>',
            "通過驗證的資料列",
            "",
            "",
        ),
        # Last and full-width, so the 4- and 2-column grids both fill with no gaps.
        ("資料期間", period, period_sub, "sl-kpi--wide", ""),
    ]

    cards = []
    for i, (label, value, sub, extra, spark) in enumerate(tiles):
        cards.append(
            f'<article class="sl-kpi {extra}" style="--i:{i}">'
            f'<p class="sl-kpi__label">{escape(label)}</p>'
            f'<p class="sl-kpi__value sl-mono">{value}</p>'
            f'<p class="sl-kpi__sub">{escape(sub)}</p>{spark}'
            "</article>"
        )
    note = (
        '<p class="sl-kpi-note">尚無資料。完成分析後，這裡會顯示 Python 工具實際算出的歷史指標。</p>'
        if empty
        else '<p class="sl-kpi-note">以上數值由 <code>calculate_metrics</code> 計算，只描述上傳的歷史資料。</p>'
    )
    state = "is-empty" if empty else "is-ready"
    return f'<div class="sl-kpis {state}">{"".join(cards)}</div>{note}'


# --------------------------------------------------------------------------- #
# Chart
# --------------------------------------------------------------------------- #


def build_price_chart(enriched: pd.DataFrame) -> go.Figure:
    """Dark price / moving-average / volume chart.

    ``enriched`` is the frame returned by ``add_moving_averages(data, (5, 20))``.
    """

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26],
    )
    hover_price = "%{y:,.2f}"
    figure.add_trace(
        go.Scatter(
            x=enriched["Date"],
            y=enriched["Close"],
            name="收盤價",
            mode="lines",
            line=dict(color=TEAL, width=2.4),
            hovertemplate=hover_price,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=enriched["Date"],
            y=enriched["MA5"],
            name="5 日均線",
            mode="lines",
            line=dict(color=BLUE, width=1.5),
            hovertemplate=hover_price,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=enriched["Date"],
            y=enriched["MA20"],
            name="20 日均線",
            mode="lines",
            line=dict(color=VIOLET, width=1.5, dash="dot"),
            hovertemplate=hover_price,
        ),
        row=1,
        col=1,
    )
    up = enriched["Close"] >= enriched["Open"]
    figure.add_trace(
        go.Bar(
            x=enriched["Date"],
            y=enriched["Volume"],
            name="成交量",
            marker=dict(
                color=[
                    "rgba(45, 212, 191, 0.55)" if rising else "rgba(244, 113, 133, 0.55)"
                    for rising in up
                ],
                line=dict(width=0),
            ),
            hovertemplate="%{y:,.0f}",
        ),
        row=2,
        col=1,
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, 'Noto Sans TC', 'Microsoft JhengHei', system-ui, sans-serif",
            color=TEXT,
            size=12,
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0d1424",
            bordercolor="rgba(148, 163, 184, 0.35)",
            font=dict(color=TEXT, size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=MUTED, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=520,
        margin=dict(l=8, r=8, t=36, b=8),
        bargap=0.25,
    )
    axis_style = dict(
        gridcolor=GRID,
        zeroline=False,
        linecolor="rgba(148, 163, 184, 0.2)",
        tickfont=dict(color=MUTED, size=11),
        automargin=True,
    )
    figure.update_xaxes(**axis_style, showspikes=True, spikecolor="rgba(148,163,184,0.4)", spikethickness=1, spikedash="dot", spikemode="across")
    figure.update_yaxes(**axis_style)
    figure.update_yaxes(title_text="價格", title_font=dict(color=MUTED, size=11), row=1, col=1)
    figure.update_yaxes(title_text="成交量", title_font=dict(color=MUTED, size=11), row=2, col=1)
    return figure


__all__ = [
    "AGENT_MODE_LABELS",
    "PIPELINE_STAGES",
    "StageState",
    "build_price_chart",
    "page_head",
    "read_asset",
    "render_kpis",
    "render_pipeline",
    "render_template",
    "section_heading",
]
