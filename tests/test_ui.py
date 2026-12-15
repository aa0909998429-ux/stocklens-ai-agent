"""Tests for the presentation layer and the streaming analysis handler."""

from __future__ import annotations

from datetime import date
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
    assert workflow.count("data-step-move=") == 2  # previous / next


def test_nav_links_switch_between_the_five_pages():
    hero = render_template("hero")
    nav = hero.split('<nav class="sl-nav__links"', 1)[1].split("</nav>", 1)[0]
    views = [part.split('"', 1)[0] for part in nav.split('data-view="')[1:]]
    assert views == ["home", "workflow", "workspace", "results", "reports"]
    # Each link keeps a real in-page href for the no-JavaScript long page.
    for anchor in ("#sl-top", "#sl-workflow", "#sl-workspace", "#sl-results", "#sl-reports"):
        assert f'href="{anchor}"' in nav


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
    assert "data-go-view" not in running
    done = render_pipeline(
        {key: StageState("done") for key in ("tool", "planner", "analyst", "critic", "report")},
        "完成",
    )
    assert done.count("data-open-tab") == 4  # planner, analyst, critic, report
    # Once the report exists, buttons lead to the 成果 and 報告 pages.
    assert 'data-go-view="results"' in done
    assert 'data-go-view="reports"' in done


def test_chart_has_four_traces():
    enriched = add_moving_averages(load_stock_csv(SAMPLE), windows=(5, 20))
    figure = build_price_chart(enriched)
    assert [trace.name for trace in figure.data] == ["收盤價", "5 日均線", "20 日均線", "成交量"]
    assert figure.layout.hovermode == "x unified"


def test_risk_chart_marks_deepest_drawdown():
    from stocklens.analysis import price_path_series
    from stocklens.ui import build_risk_chart

    figure = build_risk_chart(price_path_series(load_stock_csv(SAMPLE)))
    assert [trace.name for trace in figure.data] == ["單日漲跌", "距離高點"]
    assert any("最深" in (note.text or "") for note in figure.layout.annotations)


def test_plain_card_empty_and_ready():
    from stocklens.analysis import calculate_metrics, describe_price_path
    from stocklens.ui import render_plain_card

    empty = render_plain_card()
    assert "is-empty" in empty and "%" not in empty
    data = load_stock_csv(SAMPLE)
    ready = render_plain_card({**calculate_metrics(data), **describe_price_path(data)})
    assert ready.count("sl-meter__mark") == 2
    assert "<b>整段漲跌</b>" in ready
    assert "**" not in ready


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
    (
        plan, analysis, critique, report, trace, status, plain, risk, compare, compare_chart, download,
        _monthly, _distribution, followup, _chat,
    ) = frames[-1][3:]
    # The first frame clears the previous follow-up; the last leaves a fresh context.
    assert frames[0][16] is None and frames[0][17] == []
    assert followup["points"] and followup["facts"]["observations"] > 0
    # The new charts arrive with the first metrics frame.
    assert any(hasattr(frame[14], "data") and hasattr(frame[15], "data") for frame in frames)
    assert any(item.get("name") == "describe_patterns" for item in trace)
    assert "select_period" not in [item.get("name") for item in trace]
    assert [item["step"] for item in trace if item["type"] == "tool"] == list(range(1, 7))
    assert "**每個月**" in report and "**大波動日**" in report
    # The sample CSV carries no symbol, so ex-rights are explained, not looked up.
    ex_step = next(item for item in trace if item.get("name") == "fetch_ex_rights")
    assert ex_step["result"] == {"skipped": "unknown symbol"}
    assert "無法自動檢查除權息" in report
    assert download["interactive"] is True and download["value"].endswith(".html")
    exported = Path(download["value"]).read_text(encoding="utf-8")
    assert exported.count("<!DOCTYPE html>") == 1
    assert "每個月的漲跌" in exported and "單日漲跌分布" in exported
    assert plan and analysis and critique
    assert "StockLens 歷史資料分析報告" in report
    assert "## 白話重點" in report
    assert "期初的 100 元" in report
    assert [item["name"] for item in trace[:4]] == [
        "load_csv_data",
        "calculate_metrics",
        "add_moving_averages",
        "describe_price_path",
    ]
    assert "離線規則" in status
    # The plain card and risk chart arrive with the first metrics frame.
    assert any("sl-plain is-ready" in str(frame[9]) for frame in frames)
    assert any(hasattr(frame[10], "data") for frame in frames)


def test_followup_after_analysis(app_module, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    context = list(app_module.analyze_csv(str(SAMPLE), "整理", False))[-1][16]

    steps = list(app_module.ask_followup("最大回撤是什麼意思？", [], context, False))
    # Sending clears and locks the input; the answer unlocks it without
    # touching its text (so a question typed meanwhile is not wiped).
    assert steps[0][0][-1]["content"] == "_整理中…_"
    assert steps[0][1] == {"__type__": "update", "value": "", "interactive": False}
    assert len(steps[0]) == 2 + app_module.FOLLOWUP_BUTTONS
    assert all(item == {"__type__": "update", "interactive": False} for item in steps[0][2:])
    assert steps[-1][1] == {"__type__": "update", "interactive": True}
    history = steps[-1][0]
    assert [item["role"] for item in history] == ["user", "assistant"]
    assert "**最大回撤**＝" in history[-1]["content"] and "離線規則" in history[-1]["content"]

    # Gemini ticked but not configured: offline answer, labelled as such.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    history = list(app_module.ask_followup("波動多大？", history, context, True))[-1][0]
    assert len(history) == 4 and "Gemini 未設定" in history[-1]["content"]

    # With a (fake) model, the answer is used once it passes the checks.
    monkeypatch.setattr(app_module, "create_gemini_llm", lambda: (lambda _prompt: "這段期間的資料共有幾天，請看上方。"))
    history = list(app_module.ask_followup("資料有幾天？", history, context, True))[-1][0]
    assert "Gemini 回答" in history[-1]["content"]

    refused = list(app_module.ask_followup("現在可以買嗎", [], context, False))[-1][0]
    assert "不提供買賣建議" in refused[-1]["content"]
    no_context = list(app_module.ask_followup("報酬多少", [], None, False))[-1][0]
    assert "請先完成一次分析" in no_context[-1]["content"]
    suggestion = list(app_module._ask_suggestion("哪個月表現最差？")([], context, False))[-1][0]
    assert suggestion[0]["content"] == "哪個月表現最差？"
    # Too long: one frame, nothing added, the typed text kept for editing.
    with pytest.warns(UserWarning, match="300 字"):
        too_long = list(app_module.ask_followup("問" * 301, history, context, False))
    assert len(too_long) == 1 and too_long[0][0] == history
    assert too_long[0][1] == {"__type__": "update", "interactive": True}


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


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail any test that would reach TWSE: every loader must be a fake."""

    from stocklens import ex_rights, twse_history

    calls = []

    def blocked(url, _timeout):
        calls.append(url)
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(ex_rights, "_default_json_loader", blocked)
    monkeypatch.setattr(twse_history, "_default_json_loader", blocked)
    yield
    assert not calls, f"tests must not reach the network: {calls}"


EX_RIGHTS_FIELDS = [
    "資料日期", "股票代號", "股票名稱", "除權息前收盤價", "除權息參考價", "權值+息值", "權/息",
    "漲停價格", "跌停價格", "開盤競價基準", "減除股利參考價", "詳細資料",
    "最近一次申報資料 季別/日期", "最近一次申報每股 (單位)淨值", "最近一次申報每股 (單位)盈餘",
]


def _fake_twse_loader(closes_by_symbol, ex_rows=None):
    """A json_loader returning one month of STOCK_DAY data per (symbol, month),
    and the given rows for any TWT49U (ex-rights) request."""

    def loader(url, _timeout):
        from urllib.parse import parse_qs, urlparse

        if "exRight" in url:
            return {"stat": "OK", "fields": EX_RIGHTS_FIELDS, "data": list(ex_rows or [])}
        query = parse_qs(urlparse(url).query)
        symbol, month = query["stockNo"][0], query["date"][0][:6]
        closes = closes_by_symbol.get(symbol, {}).get(month)
        if closes is None:
            return {"stat": "很抱歉，沒有符合條件的資料!", "total": 0}
        roc_year = int(month[:4]) - 1911
        rows = [
            [f"{roc_year}/{month[4:]}/{day + 1:02d}", "1,000", "1,000", f"{c}", f"{c + 1}", f"{c - 1}", f"{c}", "+0", "10", ""]
            for day, c in enumerate(closes)
        ]
        return {
            "stat": "OK",
            "title": f"{roc_year}年{month[4:]}月 {symbol} 測試證券   各日成交資訊",
            "fields": ["日期", "成交股數", "成交金額", "開盤價", "最高價", "最低價", "收盤價", "漲跌價差", "成交筆數", "註記"],
            "data": rows,
        }

    return loader


def test_analyze_twse_mode_with_comparison(app_module, tmp_path, monkeypatch):
    from stocklens import twse_history

    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 0)
    from stocklens import ex_rights

    # 00894 goes ex-dividend on 11/03: previous close 41, reference price 39.5.
    ex_row = ["115年11月03日", "00894", "測試證券", "41.00", "39.50", "1.500000", "息", "", "", "", "", "", "", "", ""]
    loader = _fake_twse_loader(
        {
            "00894": {"202611": [40, 41, 39, 42, 43]},
            "0050": {"202611": [100, 101, 102, 101, 103]},
        },
        ex_rows=[ex_row],
    )
    real_iter = twse_history.iter_twse_history
    monkeypatch.setattr(
        app_module,
        "iter_twse_history",
        lambda *args, **kwargs: real_iter(*args, json_loader=loader, **kwargs),
    )
    real_ex = ex_rights.iter_ex_rights
    monkeypatch.setattr(
        app_module,
        "iter_ex_rights",
        lambda *args, **kwargs: real_ex(*args, json_loader=loader, today=date(2026, 12, 14), **kwargs),
    )
    frames = list(
        app_module.analyze(app_module.SOURCE_TWSE, None, "00894", "2026-11", "2026-11", "0050", "比較", False)
    )
    assert any("向證交所下載 00894 2026-11" in frame[0] for frame in frames)
    assert any("除權息 2026-11" in frame[0] for frame in frames)
    last = frames[-1]
    report, trace, compare, download = last[6], last[7], last[11], last[13]
    assert "00894 測試證券" in report and "## 多檔比較" in report
    assert trace[0]["name"] == "fetch_twse_history"
    ex_step = next(item for item in trace if item.get("name") == "fetch_ex_rights")
    assert [event["date"] for event in ex_step["result"]["ex_rights_events"]] == ["2026-11-03"]
    assert "**除權息**：這段期間有 1 次" in report and "還原權息" in report
    # 40 -> 43 raw is +7.5%; adjusted, the first close becomes 40 * 39.5 / 41.
    assert ex_step["result"]["adjusted_period_return_percent"] == pytest.approx((43 / (40 * 39.5 / 41) - 1) * 100, abs=1e-3)
    assert any(getattr(frame[2], "layout", None) is not None and frame[2].layout.shapes for frame in frames)
    assert any(item.get("name") == "compare_series" for item in trace)
    compare_html = next(str(frame[11]) for frame in frames if "sl-compare is-ready" in str(frame[11]))
    assert "0050 測試證券" in compare_html
    assert download["interactive"] is True
    # The comparison is made on adjusted prices: 00894 paid, 0050 did not.
    compare_step = next(item for item in trace if item.get("name") == "compare_series")
    assert compare_step["result"]["adjusted_for_ex_rights"] is True
    assert compare_step["result"]["ex_rights_counts"] == {"00894 測試證券": 1, "0050 測試證券": 0}
    assert "多檔比較（已還原權息）" in compare_html and "未還原 +7.50%" in compare_html
    assert "**已還原權息**" in report
    followup = last[16]
    adjusted_00894 = next(item for item in followup["facts"]["comparison"] if item["label"].startswith("00894"))
    assert adjusted_00894["unadjusted_period_return_percent"] == pytest.approx(7.5)
    assert adjusted_00894["period_return_percent"] == pytest.approx((43 / (40 * 39.5 / 41) - 1) * 100, abs=1e-3)


def test_analyze_comparison_stays_raw_when_ex_rights_lookup_fails(app_module, tmp_path, monkeypatch):
    from stocklens import twse_history

    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 0)
    loader = _fake_twse_loader({"00894": {"202611": [40, 41, 39, 42, 43]}, "0050": {"202611": [100, 101, 102, 101, 103]}})
    real_iter = twse_history.iter_twse_history
    monkeypatch.setattr(
        app_module, "iter_twse_history", lambda *args, **kwargs: real_iter(*args, json_loader=loader, **kwargs)
    )
    calls = []

    def flaky_ex_rights(symbols, *args, **kwargs):
        calls.append(list(symbols))
        if len(calls) == 1:  # the main series' lookup works ...
            yield {symbol: [] for symbol in symbols}
            return
        raise app_module.DataSourceError("證交所逾時")  # ... the comparison's does not

    monkeypatch.setattr(app_module, "iter_ex_rights", flaky_ex_rights)
    last = list(
        app_module.analyze(app_module.SOURCE_TWSE, None, "00894", "2026-11", "2026-11", "0050", "比較", False)
    )[-1]
    assert calls == [["00894"], ["0050"]]
    assert last[0].count("is-done") == 5
    compare_step = next(item for item in last[7] if item.get("name") == "compare_series")
    assert compare_step["result"]["adjusted_for_ex_rights"] is False
    assert "比較對象的除權息資料無法取得（證交所逾時）" in compare_step["result"]["adjust_note"]
    assert "**未還原權息**" in last[6]


def test_analyze_comparison_failure_does_not_stop_main_run(app_module, tmp_path, monkeypatch):
    from stocklens import twse_history

    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 0)
    loader = _fake_twse_loader({})  # every comparison month: no data
    real_iter = twse_history.iter_twse_history
    monkeypatch.setattr(
        app_module,
        "iter_twse_history",
        lambda *args, **kwargs: real_iter(*args, json_loader=loader, **kwargs),
    )
    frames = list(app_module.analyze(app_module.SOURCE_CSV, str(SAMPLE), "", "", "", "0050", "q", False))
    assert frames[-1][0].count("is-done") == 5
    assert any("比較資料無法取得" in str(frame[11]) for frame in frames)


def test_analyze_with_custom_period_narrows_data_and_comparison(app_module, tmp_path, monkeypatch):
    from stocklens import twse_history

    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 0)
    loader = _fake_twse_loader({"0050": {"202601": [100 + i for i in range(25)]}})
    real_iter = twse_history.iter_twse_history
    calls = []

    def fake_iter(*args, **kwargs):
        calls.append(args[:3])
        return real_iter(*args, json_loader=loader, **kwargs)

    monkeypatch.setattr(app_module, "iter_twse_history", fake_iter)
    frames = list(
        app_module.analyze(
            app_module.SOURCE_CSV, str(SAMPLE), "", "", "", "0050", "q", False,
            app_module.PERIOD_CUSTOM, "2026-01-05", "2026-01-20",
        )
    )
    last = frames[-1]
    report, trace = last[6], last[7]
    assert "分析期間：自訂日期（2026-01-05～2026-01-20" in report
    period_step = next(item for item in trace if item.get("name") == "select_period")
    assert period_step["step"] == 2 and period_step["result"]["rows_after"] < period_step["result"]["rows_before"]
    metrics = next(item for item in trace if item.get("name") == "calculate_metrics")["result"]
    assert metrics["start_date"] == "2026-01-05" and metrics["end_date"] <= "2026-01-20"
    # Comparison data is fetched only for the months of the chosen period.
    assert calls == [("0050", "2026-01", "2026-01")]


def test_analyze_rejects_too_short_period(app_module, tmp_path, monkeypatch):
    import gradio as gr

    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    frames = []
    with pytest.raises(gr.Error, match="至少需要 5 天"):
        for item in app_module.analyze(
            app_module.SOURCE_CSV, str(SAMPLE), "", "", "", "", "q", False,
            app_module.PERIOD_CUSTOM, "2026-01-05", "2026-01-06",
        ):
            frames.append(item)
    assert "is-error" in frames[-1][0]


def test_analyze_rejects_bad_compare_symbols(app_module):
    import gradio as gr

    with pytest.raises(gr.Error, match="最多"):
        list(app_module.analyze(app_module.SOURCE_CSV, str(SAMPLE), "", "", "", "0050, 2330, 2317", "q", False))
    with pytest.raises(gr.Error, match="代號"):
        list(app_module.analyze(app_module.SOURCE_TWSE, None, "", "2026-11", "2026-11", "", "q", False))


def test_scope_css_adds_weighted_copy_and_keeps_original():
    from stocklens.ui import CSS_SCOPE, scope_css

    css = (
        "/* note { } */\n"
        ":root { --a: 1px; }\n"
        ".sl-h2, .a:is(.b, .c) > p { font-size: 44px; }\n"
        "@keyframes spin { from { opacity: 0; } to { opacity: 1; } }\n"
        "@media (max-width: 640px) { .sl-h2 { font-size: 24px; } }\n"
    )
    out = scope_css(css)
    assert out.startswith(css)
    scoped = out[len(css):]
    assert f"{CSS_SCOPE} .sl-h2, {CSS_SCOPE} .a:is(.b, .c) > p {{" in scoped
    assert f"@media (max-width: 640px) {{\n{CSS_SCOPE} .sl-h2 {{" in scoped
    assert "@keyframes" not in scoped
    assert "note" not in scoped


def test_app_css_contains_scoped_copy_of_every_stylesheet_rule():
    from stocklens.ui import CSS_SCOPE, read_asset, scope_css

    raw = read_asset("styles.css")
    out = scope_css(raw)
    assert out.count(CSS_SCOPE) > 100
    assert f"{CSS_SCOPE} .sl-h2" in out
    assert out.count("{") == out.count("}")

def test_stylesheet_ships_in_head_not_through_gradio_css(app_module):
    head = app_module.APP_HEAD
    assert head.count("<style>") == 1 and "</style>" not in app_module.APP_CSS
    assert ".sl-h2" in head and "@media (max-width: 1100px)" in head
