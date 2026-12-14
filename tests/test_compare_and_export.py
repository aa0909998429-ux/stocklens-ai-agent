"""Multi-series comparison and the downloadable HTML report."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from stocklens.compare import compare_series, comparison_points
from stocklens.report_export import build_report_html, safe_filename, write_report_file
from stocklens.reporting import contains_investment_advice
from stocklens.ui import build_compare_chart, render_compare_card


def frame(dates, closes):
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Close": closes,
            "Volume": [100] * len(closes),
        }
    )


A = frame(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"], [50, 55, 45, 60])
B = frame(["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"], [200, 210, 190, 220])


def test_series_are_cut_to_shared_dates_and_start_at_100():
    result = compare_series({"A": A, "B": B})
    assert result.shared_days == 3
    assert result.normalized["A"].round(4).tolist() == [100.0, pytest.approx(81.8182), pytest.approx(109.0909)]
    assert result.normalized["B"].iloc[0] == 100
    assert result.metrics["A"]["start_close"] == 55
    assert result.dropped == {"A": 1, "B": 1}


def test_comparison_needs_overlap_and_two_to_three_series():
    late = frame(["2027-01-04", "2027-01-05"], [1, 2])
    with pytest.raises(ValueError, match="共同的交易日"):
        compare_series({"A": A, "Late": late})
    with pytest.raises(ValueError, match="2 到 3"):
        compare_series({"A": A})


def test_comparison_text_is_plain_and_safe():
    points = comparison_points(compare_series({"A": A, "B": B}))
    text = "\n".join(points)
    assert "3 天" in text and "100 元 →" in text and "一句話" in text
    assert not any(contains_investment_advice(point) for point in points)


def test_compare_card_and_chart():
    result = compare_series({"A <x>": A, "B": B})
    html = render_compare_card(result)
    assert "sl-compare is-ready" in html and "&lt;x&gt;" in html and "<x>" not in html
    assert "比較資料無法取得" in render_compare_card(None, "比較資料無法取得：x")
    figure = build_compare_chart(result)
    assert [trace.name for trace in figure.data] == ["A <x>", "B"]


def test_report_html_embeds_plotly_once_and_blocks_raw_html(tmp_path):
    figure = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
    html = build_report_html(
        title="StockLens 分析報告｜<測試>",
        report_markdown="# 報告\n\n- **白話**：期初的 100 元",
        figures=[("圖一", "說明", figure), ("圖二", "說明", figure)],
        agent_outputs=[("Analyst", "正常文字 <script>alert(1)</script>")],
        trace=[{"step": 1, "name": "load_csv_data"}],
    )
    assert html.startswith("<!DOCTYPE html>")
    assert html.count("plotly.js v") <= 2  # the library banner, embedded once
    assert html.count('class="plotly-graph-div"') == 2
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "<strong>白話</strong>" in html
    path = write_report_file(html, "StockLens_00894 中信/小資", directory=tmp_path)
    assert path.parent == tmp_path and path.suffix == ".html" and "/" not in path.name
    assert path.read_text(encoding="utf-8") == html


def test_safe_filename():
    assert safe_filename("a/b:c*d") == "a_b_c_d"
    assert safe_filename("///") == "report"
