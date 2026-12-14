"""Plain-language explanations stay faithful to the computed numbers and safe."""

import pandas as pd
import pytest

from stocklens.analysis import calculate_metrics, describe_price_path
from stocklens.plain_language import (
    DRAWDOWN_BANDS,
    band,
    band_position,
    plain_points,
    plain_review,
)
from stocklens.reporting import contains_investment_advice


def frame(closes):
    dates = pd.date_range("2026-12-01", periods=len(closes), freq="B")
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Close": closes,
            "Volume": [1000] * len(closes),
        }
    )


def facts_for(closes):
    data = frame(closes)
    return {**calculate_metrics(data), **describe_price_path(data)}


def test_describe_price_path_finds_peak_trough_and_extremes():
    facts = facts_for([100, 110, 99, 104, 115])
    assert facts["up_days"] == 3 and facts["down_days"] == 1
    assert facts["drawdown_peak_close"] == 110
    assert facts["drawdown_trough_close"] == 99
    assert facts["recovered_to_peak"] is True
    assert facts["best_day_return_percent"] == pytest.approx(10.5769, abs=1e-3)
    assert facts["worst_day_return_percent"] == pytest.approx(-10.0, abs=1e-3)


def test_plain_points_use_the_computed_numbers():
    points = plain_points(facts_for([100, 110, 99, 104, 115]))
    text = "\n".join(points)
    assert "漲了 15.00%" in text
    assert "期初的 100 元，到期末約變成 115.0 元" in text
    assert "最多跌了 10.0%" in text
    assert "之後有回到那個高點" in text
    assert "資料只有 5 個交易日" in text


def test_plain_points_without_a_drawdown():
    text = "\n".join(plain_points(facts_for([100, 101, 102])))
    assert "最大回撤 0%" in text


def test_plain_points_mark_missing_numbers():
    text = "\n".join(plain_points({"start_date": "2026-01-01"}))
    assert text.count("資料不足") == 3


def test_plain_text_never_trips_the_advice_guardrail():
    for closes in ([100, 110, 99, 104, 115], [100, 90, 80, 70, 60], [100, 101, 102]):
        facts = facts_for(closes)
        for point in plain_points(facts):
            assert not contains_investment_advice(point), point
        review = plain_review(facts, missing=[], unsafe=False)
        assert not contains_investment_advice(review)


def test_bands_and_positions():
    assert band(10) == "小" and band(20) == "中等" and band(40) == "偏大" and band(80) == "很大"
    assert band(-15.83, DRAWDOWN_BANDS) == "偏大"
    assert band(None) is None
    positions = [band_position(v) for v in (0, 14.9, 15, 29, 49, 70, 500)]
    assert positions == sorted(positions)
    assert 0 <= positions[0] and positions[-1] == 1.0
