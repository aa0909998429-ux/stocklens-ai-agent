"""Tests for the presentation layer and the streaming analysis handler."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from stocklens.analysis import add_moving_averages, load_stock_csv
from stocklens.ui import (
    StageState,
    build_price_chart,
    page_head,
    render_kpis,
    render_pipeline,
    render_template,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data" / "demo_stock.csv"


def test_templates_load_and_inline_logo():
    for name in ("hero", "workflow", "footer"):
        html = render_template(name)
        assert "{{LOGO}}" not in html
    hero = render_template("hero")
    assert 'id="sl-top"' in hero
    assert "不構成投資建議" in hero
    workflow = render_template("workflow")
    assert workflow.count("data-card=") == 5


def test_page_head_inlines_script():
    head = page_head()
    assert head.count("<script>") == 1
    assert "prefers-reduced-motion" in head


def test_kpis_empty_state_has_no_numbers():
    html = render_kpis()
    assert "is-empty" in html
    assert "%" not in html.split('<p class="sl-kpi-note">')[0]


def test_kpis_show_real_metrics_and_escape_text():
    metrics = {
        "start_date": "2026-01-02",
        "end_date": "<b>2026-02-05</b>",
        "observations": 25,
        "start_close": 101.0,
        "end_close": 110.5,
        "period_return_percent": 9.4059,
        "daily_volatility_percent": 1.2345,
        "annualized_historical_volatility_percent": 19.6,
        "max_drawdown_percent": -3.21,
    }
    html = render_kpis(metrics, [101.0, 103.0, 110.5])
    assert "+9.41%" in html
    assert "1.23%" in html
    assert "19.60%" in html
    assert "-3.21%" in html
    assert "25" in html
    assert "<b>2026-02-05</b>" not in html
    assert "&lt;b&gt;" in html
    assert "<polyline" in html


def test_pipeline_reflects_given_states_only():
    idle = render_pipeline()
    assert idle.count("is-idle") == 5
    running = render_pipeline({"tool": StageState("active", "計算中")}, "Python Tool 正在計算指標")
    assert "is-active" in running and 'aria-current="step"' in running
    assert "data-open-tab" not in running
    done = render_pipeline(
        {key: StageState("done") for key in ("tool", "planner", "analyst", "critic", "report")},
        "完成",
    )
    assert done.count("data-open-tab") == 4  # planner, analyst, critic, report


def test_chart_has_four_traces():
    enriched = add_moving_averages(load_stock_csv(SAMPLE), windows=(5, 20))
    figure = build_price_chart(enriched)
    assert [trace.name for trace in figure.data] == ["收盤價", "5 日均線", "20 日均線", "成交量"]
    assert figure.layout.hovermode == "x unified"


@pytest.fixture(scope="module")
def app_module():
    sys.path.insert(0, str(ROOT))
    try:
        yield importlib.import_module("app")
    finally:
        sys.path.remove(str(ROOT))


def test_analyze_csv_streams_real_stages(app_module, tmp_path, monkeypatch):
    # Keep the CSV cache in tmp_path (ROOT is only used for the cache dir).
    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    frames = list(app_module.analyze_csv(str(SAMPLE), "整理報酬與回撤", False))
    assert len(frames) >= 3
    first, last = frames[0][0], frames[-1][0]
    assert "is-active" in first and "Python Tool" in first
    assert last.count("is-done") == 5
    plan, analysis, critique, report, trace, status = frames[-1][3:]
    assert plan and analysis and critique
    assert "StockLens 歷史資料分析報告" in report
    assert [item["name"] for item in trace[:3]] == [
        "load_csv_data",
        "calculate_metrics",
        "add_moving_averages",
    ]
    assert "離線規則" in status


def test_analyze_csv_marks_tool_failed_on_bad_csv(app_module, tmp_path, monkeypatch):
    import gradio as gr

    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    bad = tmp_path / "bad.csv"
    bad.write_text("Date,Close\n2026-01-02,100\n", encoding="utf-8")
    frames = []
    with pytest.raises(gr.Error):
        for item in app_module.analyze_csv(str(bad), "q", False):
            frames.append(item)
    assert "is-error" in frames[-1][0]
    assert "is-done" not in frames[-1][0]


def test_analyze_csv_requires_file(app_module):
    import gradio as gr

    with pytest.raises(gr.Error):
        list(app_module.analyze_csv(None, "q", False))
