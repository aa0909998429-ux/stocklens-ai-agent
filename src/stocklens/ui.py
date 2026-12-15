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
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stocklens.compare import comparison_points
from stocklens.plain_language import (
    BAND_NOTE,
    DRAWDOWN_BANDS,
    VOLATILITY_BANDS,
    band,
    band_position,
    plain_points,
)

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


# Gradio's own defaults include rules such as ``.gradio-container-X h2 {font-size: inherit}``
# (specificity 0,1,1), which beat a plain ``.sl-h2``.  The stylesheet is shipped in
# <head> (see app.py), untouched by Gradio, together with this scoped copy so ours wins;
# the doubled class gives the 0,3,0 prefix weight without naming a Gradio version.
CSS_SCOPE = ".gradio-container.gradio-container .contain"
_SCOPED_AT_RULES = ("@media", "@supports", "@container", "@layer")


def _split_selectors(prelude: str) -> list[str]:
    parts, depth, current = [], 0, []
    for char in prelude:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _scope_block(css: str, scope: str) -> str:
    out: list[str] = []
    index, length = 0, len(css)
    while index < length:
        brace = css.find("{", index)
        semicolon = css.find(";", index)
        if brace == -1:
            break
        if semicolon != -1 and semicolon < brace:  # @import / @charset statement
            index = semicolon + 1
            continue
        prelude = css[index:brace].strip()
        depth, cursor = 1, brace + 1
        while cursor < length and depth:
            if css[cursor] == "{":
                depth += 1
            elif css[cursor] == "}":
                depth -= 1
            cursor += 1
        body = css[brace + 1 : cursor - 1]
        index = cursor
        if prelude.startswith(_SCOPED_AT_RULES):
            inner = _scope_block(body, scope)
            if inner.strip():
                out.append(f"{prelude} {{\n{inner}\n}}")
        elif prelude.startswith("@"):
            continue  # @keyframes / @font-face: the unscoped copy already defines them
        elif prelude:
            selectors = ", ".join(f"{scope} {sel}" for sel in _split_selectors(prelude))
            out.append(f"{selectors} {{{body}}}")
    return "\n".join(out)


def scope_css(css: str, scope: str = CSS_SCOPE) -> str:
    """Return ``css`` followed by a copy whose selectors are nested under ``scope``."""

    without_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return f"{css}\n\n/* scoped copy (see stocklens.ui.CSS_SCOPE) */\n{_scope_block(without_comments, scope)}\n"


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
    ("tool", "Python Tool", "讀取資料並計算指標"),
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
    headline: str = "尚未開始：準備好資料（CSV、範例或證交所代號）後，按下「開始多 Agent 分析」。",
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
    # Once the report exists, point to the pages that show it (handled in animations.js).
    actions = ""
    if states.get("report", StageState()).state == "done":
        actions = (
            '<div class="sl-pipe__actions">'
            '<button type="button" class="sl-btn sl-btn--primary sl-btn--sm" data-go-view="results">'
            '查看分析成果<span aria-hidden="true">→</span></button>'
            '<button type="button" class="sl-btn sl-btn--ghost sl-btn--sm" data-go-view="reports">'
            "查看 Agent 報告</button>"
            "</div>"
        )
    return (
        '<div class="sl-pipe" role="status" aria-live="polite">'
        f'<p class="sl-pipe__headline">{escape(headline)}</p>'
        f'<ol class="sl-pipe__list">{"".join(items)}</ol>'
        f"{actions}"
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
        period_sub = "完成分析後顯示"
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
        else '<p class="sl-kpi-note">以上數值由 <code>calculate_metrics</code> 計算，只描述你提供的歷史資料。</p>'
    )
    state = "is-empty" if empty else "is-ready"
    return f'<div class="sl-kpis {state}">{"".join(cards)}</div>{note}'


# --------------------------------------------------------------------------- #
# Plain-language card
# --------------------------------------------------------------------------- #


def _bold_md(text: str) -> str:
    """Escape, then turn **x** into <b>x</b> (the only markup plain_points uses)."""

    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))


def _meter(title: str, value: float | None, bands, caption: str) -> str:
    """A four-segment scale with a marker at the value (no marker when empty)."""

    labels = "".join(f"<span>{escape(label)}</span>" for _upper, label in bands)
    if value is None:
        marker, reading = "", "—"
    else:
        position = band_position(value, bands) * 100
        marker = f'<i class="sl-meter__mark" style="left:{position:.1f}%"></i>'
        reading = f"{abs(value):.1f}% · {escape(band(value, bands) or '')}"
    return (
        '<div class="sl-meter">'
        f'<p class="sl-meter__head"><b>{escape(title)}</b><span class="sl-mono">{reading}</span></p>'
        f'<div class="sl-meter__bar" aria-hidden="true">{marker}</div>'
        f'<div class="sl-meter__labels" aria-hidden="true">{labels}</div>'
        f'<p class="sl-meter__caption">{escape(caption)}</p>'
        "</div>"
    )


def render_plain_card(facts: Mapping[str, Any] | None = None) -> str:
    """「白話重點」: bullets plus two level meters, from computed values only.

    ``facts`` is ``calculate_metrics`` merged with ``describe_price_path``.
    """

    if not facts:
        return (
            '<div class="sl-plain is-empty"><p class="sl-plain__title">白話重點</p>'
            '<p class="sl-plain__empty">完成分析後，這裡會用一般人看得懂的話，'
            "說明這段期間漲跌多少、平常晃多大、最慘時跌多深。</p></div>"
        )
    points = "".join(f"<li>{_bold_md(point)}</li>" for point in plain_points(facts))
    annual = facts.get("annualized_historical_volatility_percent")
    drawdown = facts.get("max_drawdown_percent")
    meters = _meter(
        "平常晃多大（年化波動度）",
        float(annual) if annual is not None else None,
        VOLATILITY_BANDS,
        "每天漲跌幅度的大小，換算成一年。",
    ) + _meter(
        "最慘時跌多深（最大回撤）",
        float(drawdown) if drawdown is not None else None,
        DRAWDOWN_BANDS,
        "從之前最高點往下跌最多的幅度。",
    )
    return (
        '<div class="sl-plain is-ready">'
        '<div class="sl-plain__text"><p class="sl-plain__title">白話重點</p>'
        f'<ul class="sl-plain__list">{points}</ul></div>'
        f'<div class="sl-plain__meters">{meters}'
        f'<p class="sl-plain__note">{escape(BAND_NOTE)}</p></div>'
        "</div>"
    )


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #

SERIES_COLORS = (TEAL, BLUE, VIOLET)


def render_compare_card(comparison: Any | None = None, message: str | None = None) -> str:
    """Comparison table plus plain sentences; ``message`` explains an empty state."""

    if comparison is None:
        text = message or (
            "在工作區的「比較對象」填入 1–2 個上市代號（例如 0050），"
            "這裡會把它們和主要資料放在一起，從同一個「期初 100 元」開始比較。"
        )
        return (
            '<div class="sl-plain sl-compare is-empty"><p class="sl-plain__title">多檔比較</p>'
            f'<p class="sl-plain__empty">{escape(text)}</p></div>'
        )
    rows = []
    for index, label in enumerate(comparison.labels):
        m = comparison.metrics[label]
        change = float(m["period_return_percent"])
        trend = "up" if change >= 0 else "down"
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        annual = float(m["annualized_historical_volatility_percent"])
        raw_note = ""
        if comparison.adjusted and comparison.ex_rights_counts.get(label):
            raw_change = float(comparison.raw_metrics[label]["period_return_percent"])
            raw_note = f"<small>未還原 {raw_change:+.2f}%</small>"
        rows.append(
            "<tr>"
            f'<th scope="row"><i class="sl-swatch" style="background:{color}"></i>{escape(label)}</th>'
            f'<td class="sl-mono" data-label="期初 100 元變成">{100 + change:,.1f} 元</td>'
            f'<td class="sl-mono is-{trend}" data-label="期間漲跌">{change:+.2f}%{raw_note}</td>'
            f'<td class="sl-mono" data-label="年化波動">{annual:.1f}%<small>{escape(band(annual) or "")}</small></td>'
            f'<td class="sl-mono is-down" data-label="最大回撤">{float(m["max_drawdown_percent"]):.2f}%</td>'
            "</tr>"
        )
    points = "".join(f"<li>{_bold_md(point)}</li>" for point in comparison_points(comparison))
    title = "多檔比較（已還原權息）" if comparison.adjusted else "多檔比較"
    return (
        '<div class="sl-plain sl-compare is-ready">'
        f'<div class="sl-plain__text"><p class="sl-plain__title">{title}</p>'
        f'<ul class="sl-plain__list">{points}</ul></div>'
        '<div class="sl-compare__table"><table>'
        "<thead><tr><th>標的</th><th>期初 100 元變成</th><th>期間漲跌</th>"
        "<th>年化波動</th><th>最大回撤</th></tr></thead>"
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<p class="sl-plain__note">{escape(BAND_NOTE)}</p></div>'
        "</div>"
    )


def build_compare_chart(comparison: Any) -> go.Figure:
    """Each series rescaled to 100 on the first shared date.

    When the comparison is ex-rights adjusted, a series that paid out in the
    period also gets a thin dotted line with its raw (unadjusted) path.
    """

    figure = go.Figure()
    data = comparison.normalized
    adjusted = getattr(comparison, "adjusted", False)
    for index, label in enumerate(comparison.labels):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        figure.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data[label],
                name=f"{label}（還原）" if adjusted and comparison.ex_rights_counts.get(label) else label,
                legendgroup=label,
                mode="lines",
                line=dict(color=color, width=2.2 if index == 0 else 1.8),
                hovertemplate="%{y:,.1f} 元<extra>" + escape(label) + "</extra>",
            )
        )
        if adjusted and comparison.ex_rights_counts.get(label):
            figure.add_trace(
                go.Scatter(
                    x=comparison.raw_normalized["Date"],
                    y=comparison.raw_normalized[label],
                    name=f"{label}（未還原）",
                    legendgroup=label,
                    mode="lines",
                    line=dict(color=color, width=1.2, dash="dot"),
                    opacity=0.7,
                    hovertemplate="%{y:,.1f} 元<extra>" + escape(label) + "（未還原）</extra>",
                )
            )
    figure.add_hline(
        y=100,
        line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"),
        annotation_text="期初 100 元",
        annotation_position="top right",
        annotation_font=dict(color=MUTED, size=11),
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, 'Noto Sans TC', 'Microsoft JhengHei', system-ui, sans-serif", color=TEXT, size=12),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0d1424", bordercolor="rgba(148, 163, 184, 0.35)", font=dict(color=TEXT, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=MUTED, size=12)),
        height=420,
        margin=dict(l=8, r=8, t=36, b=8),
    )
    axis_style = dict(gridcolor=GRID, zeroline=False, linecolor="rgba(148, 163, 184, 0.2)", tickfont=dict(color=MUTED, size=11), automargin=True)
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style, ticksuffix=" 元")
    return figure


# --------------------------------------------------------------------------- #
# Chart
# --------------------------------------------------------------------------- #


def build_risk_chart(path: pd.DataFrame) -> go.Figure:
    """「每天漲跌」 bars over 「距離高點跌了多少」 area.

    ``path`` is the frame from ``stocklens.analysis.price_path_series``.
    """

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        row_heights=[0.5, 0.5],
        subplot_titles=("每天漲跌多少（%）", "距離之前最高點跌了多少（%）"),
    )
    returns = path["DailyReturnPct"]
    figure.add_trace(
        go.Bar(
            x=path["Date"],
            y=returns,
            name="單日漲跌",
            marker=dict(
                color=[
                    "rgba(45, 212, 191, 0.75)" if (value or 0) >= 0 else "rgba(244, 113, 133, 0.75)"
                    for value in returns.fillna(0)
                ],
                line=dict(width=0),
            ),
            hovertemplate="%{y:+.2f}%<extra>單日漲跌</extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=path["Date"],
            y=path["DrawdownPct"],
            name="距離高點",
            mode="lines",
            line=dict(color=ROSE, width=1.8),
            fill="tozeroy",
            fillcolor="rgba(244, 113, 133, 0.16)",
            hovertemplate="%{y:.2f}%<extra>距離高點</extra>",
        ),
        row=2,
        col=1,
    )
    deepest = path["DrawdownPct"].idxmin()
    if path["DrawdownPct"].loc[deepest] < 0:
        figure.add_annotation(
            x=path["Date"].loc[deepest],
            y=path["DrawdownPct"].loc[deepest],
            text=f"最深 {path['DrawdownPct'].loc[deepest]:.1f}%",
            showarrow=True,
            arrowhead=0,
            arrowcolor=MUTED,
            ax=0,
            ay=-28,
            font=dict(color=TEXT, size=12),
            bgcolor="#0d1424",
            bordercolor="rgba(148, 163, 184, 0.35)",
            row=2,
            col=1,
        )
    figure.add_hline(y=0, line=dict(color="rgba(148,163,184,0.35)", width=1), row=1, col=1)
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, 'Noto Sans TC', 'Microsoft JhengHei', system-ui, sans-serif",
            color=TEXT,
            size=12,
        ),
        showlegend=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0d1424", bordercolor="rgba(148, 163, 184, 0.35)", font=dict(color=TEXT, size=12)),
        height=460,
        margin=dict(l=8, r=8, t=36, b=8),
        bargap=0.25,
    )
    figure.update_annotations(font=dict(color=MUTED, size=12), selector=dict(text="每天漲跌多少（%）"))
    figure.update_annotations(font=dict(color=MUTED, size=12), selector=dict(text="距離之前最高點跌了多少（%）"))
    axis_style = dict(
        gridcolor=GRID,
        zeroline=False,
        linecolor="rgba(148, 163, 184, 0.2)",
        tickfont=dict(color=MUTED, size=11),
        automargin=True,
    )
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style, ticksuffix="%")
    return figure


AMBER = "#fbbf24"
_FONT = "Inter, 'Noto Sans TC', 'Microsoft JhengHei', system-ui, sans-serif"
_AXIS = dict(
    gridcolor=GRID,
    zeroline=False,
    linecolor="rgba(148, 163, 184, 0.2)",
    tickfont=dict(color=MUTED, size=11),
    automargin=True,
)


def _dark_layout(figure: go.Figure, height: int, **extra: Any) -> None:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=_FONT, color=TEXT, size=12),
        hoverlabel=dict(bgcolor="#0d1424", bordercolor="rgba(148, 163, 184, 0.35)", font=dict(color=TEXT, size=12)),
        height=height,
        margin=dict(l=8, r=8, t=24, b=8),
        **extra,
    )


MONTHLY_LIST_MAX = 12  # up to this many months: one row per month (reads on phones too)


def build_monthly_chart(months: pd.DataFrame) -> go.Figure:
    """Month-by-month returns as coloured cells.

    Up to ``MONTHLY_LIST_MAX`` months: one row per month, oldest on top.
    Longer histories: a calendar grid, one row per year and one column per month.
    ``months`` is the frame from ``stocklens.analysis.monthly_returns``.
    """

    def cell_text(row) -> str:
        return f"{row.ReturnPct:+.1f}%" + ("＊" if row.FromFirstDay else "")

    if len(months) <= MONTHLY_LIST_MAX:
        values = [[row.ReturnPct] for row in months.itertuples()]
        texts = [[cell_text(row)] for row in months.itertuples()]
        x_labels = ["當月漲跌"]
        y_labels = [f"{row.Year}/{row.MonthNumber:02d}" for row in months.itertuples()]
        height = max(360, 48 + 36 * len(months))
        font_size = 13
    else:
        years = sorted(months["Year"].unique())
        x_labels = [str(number) for number in range(1, 13)]
        y_labels = [f"{year}" for year in years]
        values = [[None] * 12 for _ in years]
        texts = [[""] * 12 for _ in years]
        for row in months.itertuples():
            y, x = years.index(row.Year), row.MonthNumber - 1
            values[y][x] = row.ReturnPct
            texts[y][x] = cell_text(row)
        height = max(360, 96 + 48 * len(years))
        font_size = 10
    limit = max(1.0, float(months["ReturnPct"].abs().max()))
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=x_labels,
            y=y_labels,
            text=texts,
            texttemplate="%{text}",
            textfont=dict(color=TEXT, size=font_size),
            zmin=-limit,
            zmax=limit,
            zmid=0,
            colorscale=[[0, "rgba(244, 113, 133, 0.85)"], [0.5, "rgba(30, 41, 59, 0.9)"], [1, "rgba(45, 212, 191, 0.85)"]],
            showscale=False,
            xgap=4,
            ygap=4,
            hovertemplate=(
                "%{y}：%{z:+.2f}%<extra></extra>"
                if len(months) <= MONTHLY_LIST_MAX
                else "%{y} 年 %{x} 月：%{z:+.2f}%<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    _dark_layout(figure, height=height)
    figure.update_xaxes(**_AXIS, side="top", showgrid=False, fixedrange=True)
    figure.update_yaxes(**_AXIS, showgrid=False, autorange="reversed", fixedrange=True)
    return figure


def build_distribution_chart(path: pd.DataFrame, threshold: float = 3.0) -> go.Figure:
    """How many days fell into each daily-return bucket; beyond ±threshold highlighted.

    ``path`` is the frame from ``stocklens.analysis.price_path_series``.
    """

    returns = path["DailyReturnPct"].dropna()
    step = 0.5
    reach = max(threshold + step, math.ceil(float(returns.abs().max()) / step) * step)
    edges = [round(-reach + step * index, 4) for index in range(int(2 * reach / step) + 1)]
    counts = pd.cut(returns, bins=edges, include_lowest=True, right=False).value_counts(sort=False)
    lefts, rights = edges[:-1], edges[1:]
    colors = []
    for left, right in zip(lefts, rights):
        if right <= -threshold:
            colors.append("rgba(244, 113, 133, 0.85)")
        elif left >= threshold:
            colors.append("rgba(45, 212, 191, 0.85)")
        else:
            colors.append("rgba(148, 163, 184, 0.45)")
    figure = go.Figure(
        go.Bar(
            x=[(left + right) / 2 for left, right in zip(lefts, rights)],
            y=counts.to_numpy(),
            width=step * 0.9,
            marker=dict(color=colors, line=dict(width=0)),
            customdata=[[left, right] for left, right in zip(lefts, rights)],
            hovertemplate="單日漲跌 %{customdata[0]:+.1f}%～%{customdata[1]:+.1f}%：%{y} 天<extra></extra>",
        )
    )
    for edge in (-threshold, threshold):
        figure.add_vline(x=edge, line=dict(color="rgba(148,163,184,0.5)", width=1, dash="dot"))
    big = int((returns.abs() >= threshold).sum())
    figure.add_annotation(
        x=1,
        y=1,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="top",
        showarrow=False,
        align="right",
        text=f"超過 ±{threshold:g}%：{big} 天 / 共 {len(returns)} 天",
        font=dict(color=TEXT, size=12),
        bgcolor="#0d1424",
        bordercolor="rgba(148, 163, 184, 0.35)",
    )
    _dark_layout(figure, height=360, showlegend=False, bargap=0.1)
    figure.update_xaxes(**_AXIS, ticksuffix="%", title_text="單日漲跌", title_font=dict(color=MUTED, size=11))
    figure.update_yaxes(**_AXIS, title_text="天數", title_font=dict(color=MUTED, size=11), rangemode="tozero")
    return figure


def build_price_chart(
    enriched: pd.DataFrame,
    spikes: pd.DataFrame | None = None,
    ex_rights: Sequence[Mapping[str, Any]] | None = None,
) -> go.Figure:
    """Dark price / moving-average / volume chart.

    ``enriched`` is the frame returned by ``add_moving_averages(data, (5, 20))``;
    ``spikes`` (from ``stocklens.analysis.volume_spikes``) marks heavy-volume days;
    ``ex_rights`` (``describe_ex_rights(...)["ex_rights_events"]``) draws a dotted
    line on each ex-rights / ex-dividend day.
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
    if spikes is not None and not spikes.empty:
        figure.add_trace(
            go.Scatter(
                x=spikes["Date"],
                y=spikes["Volume"],
                name="爆量日",
                mode="markers",
                marker=dict(symbol="triangle-down", size=10, color=AMBER, line=dict(width=0)),
                customdata=spikes[["Ratio"]].to_numpy(),
                hovertemplate="約平常的 %{customdata[0]:.1f} 倍<extra>爆量日</extra>",
                cliponaxis=False,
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
    for event in ex_rights or []:
        day = pd.Timestamp(event["date"])
        figure.add_shape(
            type="line",
            x0=day,
            x1=day,
            xref="x",
            yref="paper",
            y0=0,
            y1=1,
            line=dict(color=AMBER, width=1, dash="dot"),
            opacity=0.8,
        )
        value = event.get("value")
        amount = f" {value:,.2f} 元" if isinstance(value, (int, float)) and event.get("kind") == "息" else ""
        figure.add_annotation(
            x=day,
            y=1,
            xref="x",
            yref="paper",
            yanchor="top",
            xanchor="left",
            showarrow=False,
            text=f"{escape(str(event.get('label', '除權息')))}{amount}",
            font=dict(color=AMBER, size=11),
            bgcolor="rgba(13, 20, 36, 0.85)",
        )
    figure.update_yaxes(title_text="價格", title_font=dict(color=MUTED, size=11), row=1, col=1)
    figure.update_yaxes(title_text="成交量", title_font=dict(color=MUTED, size=11), row=2, col=1)
    return figure


__all__ = [
    "CSS_SCOPE",
    "scope_css",
    "AGENT_MODE_LABELS",
    "PIPELINE_STAGES",
    "StageState",
    "build_compare_chart",
    "build_distribution_chart",
    "build_monthly_chart",
    "build_price_chart",
    "build_risk_chart",
    "render_compare_card",
    "page_head",
    "read_asset",
    "render_kpis",
    "render_plain_card",
    "render_pipeline",
    "render_template",
    "section_heading",
]
