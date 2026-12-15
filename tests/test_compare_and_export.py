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


def test_adjusted_comparison_removes_the_payout_from_one_series():
    from datetime import date

    from stocklens.ex_rights import ExRightEvent

    # B goes ex-dividend on 12/04: previous close 210 -> reference 200 (a
    # 10-point payout), and closes 190 that day.  A pays nothing.
    event = ExRightEvent(date(2026, 12, 4), "B", "B", "息", 210.0, 200.0, 10.0)
    outside = ExRightEvent(date(2026, 12, 1), "B", "B", "息", 1.0, 0.5, 0.5)  # before the shared dates
    result = compare_series({"A": A, "B": B}, {"A": [], "B": [event, outside]})
    assert result.adjusted and result.ex_rights_counts == {"A": 0, "B": 1}
    factor = 200 / 210
    # Raw B: 200 -> 190 on the ex-day is -5%; adjusted, 200*factor -> 190.
    assert result.raw_normalized["B"].tolist() == pytest.approx([100.0, 105.0, 95.0])
    assert result.normalized["B"].tolist() == pytest.approx([100.0, 105.0, 95 / factor])
    assert result.normalized["A"].tolist() == pytest.approx(result.raw_normalized["A"].tolist())
    assert result.metrics["B"]["period_return_percent"] > result.raw_metrics["B"]["period_return_percent"]

    text = "\n".join(comparison_points(result))
    assert "**已還原權息**" in text and "B 1 次" in text and "未還原是 -5.0%" in text
    assert "未還原是" not in next(point for point in comparison_points(result) if point.startswith("**A**"))
    html = render_compare_card(result)
    assert "多檔比較（已還原權息）" in html and "未還原 -5.00%" in html
    names = [trace.name for trace in build_compare_chart(result).data]
    assert names == ["A", "B（還原）", "B（未還原）"]


def test_comparison_stays_raw_and_says_why_without_every_series_events():
    missing = compare_series({"A": A, "B": B}, {"A": []})
    assert not missing.adjusted and missing.adjust_note == "部分比較對象沒有除權息資料"
    plain = compare_series({"A": A, "B": B}, adjust_note="主要資料沒有股票代號，無法查除權息")
    text = "\n".join(comparison_points(plain))
    assert "**未還原權息**：主要資料沒有股票代號" in text
    assert "多檔比較（已還原權息）" not in render_compare_card(plain)
    assert "**未還原權息**" not in "\n".join(comparison_points(compare_series({"A": A, "B": B})))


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
