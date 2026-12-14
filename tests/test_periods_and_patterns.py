import pandas as pd
import pytest

from stocklens.analysis import describe_patterns, monthly_returns, price_path_series, volume_spikes
from stocklens.periods import (
    PERIOD_ALL,
    PERIOD_CUSTOM,
    parse_day,
    select_period,
)
from stocklens.plain_language import plain_points
from stocklens.ui import build_distribution_chart, build_monthly_chart, build_price_chart


def _frame(closes, volumes=None, start="2026-01-01"):
    dates = pd.bdate_range(start, periods=len(closes))
    volumes = volumes or [1000] * len(closes)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Close": closes,
            "Volume": volumes,
        }
    )


# --- periods ---------------------------------------------------------------


def test_period_all_keeps_everything():
    data = _frame([10 + i for i in range(30)])
    chosen = select_period(data, PERIOD_ALL)
    assert chosen.label is None and len(chosen.data) == 30


def test_recent_month_counts_back_from_last_data_day():
    data = _frame([10 + i * 0.1 for i in range(80)], start="2026-01-01")
    last = data["Date"].iloc[-1]
    chosen = select_period(data, "最近 1 個月")
    first = chosen.data["Date"].iloc[0]
    assert first > last - pd.DateOffset(months=1) and chosen.data["Date"].iloc[-1] == last
    assert not (data["Date"] < first).sum() == 0  # earlier rows were dropped
    assert chosen.data.index[0] == 0  # index reset for positional helpers
    assert chosen.label.startswith("最近 1 個月（") and f"{len(chosen.data)} 個交易日" in chosen.label


def test_year_to_date_starts_on_january_first():
    data = _frame([10 + i * 0.1 for i in range(60)], start="2025-12-01")
    chosen = select_period(data, "今年以來")
    assert chosen.data["Date"].iloc[0] >= pd.Timestamp("2026-01-01")
    assert chosen.data["Date"].dt.year.eq(2026).all()


def test_custom_dates_and_blank_ends():
    data = _frame([10 + i for i in range(30)], start="2026-01-01")
    chosen = select_period(data, PERIOD_CUSTOM, "2026/01/05", "")
    assert chosen.data["Date"].iloc[0] == pd.Timestamp("2026-01-05")
    assert chosen.data["Date"].iloc[-1] == data["Date"].iloc[-1]


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("2026-02-10", "2026-01-05", "不可晚於"),
        ("2030-01-01", "2030-02-01", "沒有任何交易日"),
        ("2026-01-01", "2026-01-02", "至少需要 5 天"),
        ("01/05/2026", "", "格式"),
        ("2026-02-30", "", "不是有效的日期"),
    ],
)
def test_custom_period_errors_are_explained(start, end, message):
    data = _frame([10 + i for i in range(30)], start="2026-01-01")
    with pytest.raises(ValueError, match=message):
        select_period(data, PERIOD_CUSTOM, start, end)


def test_parse_day_accepts_compact_form():
    assert parse_day("20261103", "起始日期") == pd.Timestamp("2026-11-03")
    assert parse_day("  ", "起始日期") is None


# --- patterns --------------------------------------------------------------


def test_monthly_returns_chain_from_previous_month_close():
    # Jan: 100 -> 110 (+10% from the first day); Feb: 110 -> 99 (-10%)
    jan = pd.DataFrame({"Date": pd.to_datetime(["2026-01-02", "2026-01-30"]), "Close": [100.0, 110.0]})
    feb = pd.DataFrame({"Date": pd.to_datetime(["2026-02-02", "2026-02-27"]), "Close": [105.0, 99.0]})
    data = pd.concat([jan, feb], ignore_index=True)
    data = data.assign(Open=data["Close"], High=data["Close"], Low=data["Close"], Volume=1)
    months = monthly_returns(data)
    assert months["Month"].tolist() == ["2026-01", "2026-02"]
    assert months["ReturnPct"].tolist() == pytest.approx([10.0, -10.0])
    assert months["FromFirstDay"].tolist() == [True, False]


def test_volume_spike_needs_history_and_uses_previous_days():
    volumes = [1000] * 10 + [5000] + [1000] * 5
    data = _frame([10.0] * 16, volumes)
    spikes = volume_spikes(data)
    assert len(spikes) == 1 and spikes["Ratio"].iloc[0] == pytest.approx(5.0)
    # a big first day has no history to compare with, so it is never marked
    early = _frame([10.0] * 8, [9000] + [1000] * 7)
    assert volume_spikes(early).empty


def test_describe_patterns_counts_big_moves():
    closes = [100, 104, 104, 100, 100.5, 101, 101, 101]  # +4%, 0, -3.85%, ...
    facts = describe_patterns(_frame(closes))
    assert facts["big_move_days"] == 2 and facts["big_up_days"] == 1 and facts["big_down_days"] == 1
    assert facts["return_days"] == len(closes) - 1


def test_plain_points_explain_months_big_moves_and_volume():
    volumes = [1000] * 25 + [4000] + [1000] * 20
    closes = [100 + (i % 5) for i in range(46)]
    data = _frame(closes, volumes, start="2026-01-01")
    facts = {**describe_patterns(data), "months_covered": 3}
    text = "\n".join(plain_points(facts))
    assert "**每個月**" in text and "第一個月從資料第一天算起" in text
    assert "**大波動日**" in text and "±3%" in text
    assert "**爆量日**：有 1 天" in text and "不代表之後會漲或跌" in text


def test_plain_points_skip_month_line_for_single_month():
    facts = describe_patterns(_frame([100, 101, 102, 101, 100]))
    assert "**每個月**" not in "\n".join(plain_points(facts))


# --- charts ----------------------------------------------------------------


def test_monthly_chart_lists_short_histories_one_month_per_row():
    data = _frame([100 + i * 0.2 for i in range(70)], start="2025-11-03")  # Nov 2025 - Feb 2026
    heat = build_monthly_chart(monthly_returns(data)).data[0]
    assert list(heat.y) == ["2025/11", "2025/12", "2026/01", "2026/02"]
    assert heat.text[0][0].endswith("＊")  # first month starts from the first day
    assert all(len(row) == 1 for row in heat.z)


def test_monthly_chart_uses_calendar_grid_for_long_histories():
    data = _frame([100 + i * 0.05 for i in range(330)], start="2025-03-03")  # ~15 months
    heat = build_monthly_chart(monthly_returns(data)).data[0]
    assert list(heat.y) == ["2025", "2026"]
    assert heat.z[0][2] is not None and heat.z[0][0] is None  # Mar 2025 filled, Jan 2025 empty
    assert heat.text[0][2].endswith("＊")


def test_distribution_chart_counts_every_day_once():
    closes = [100, 104, 104, 100, 100.5, 101, 101, 101]
    path = price_path_series(_frame(closes))
    figure = build_distribution_chart(path, 3.0)
    assert sum(figure.data[0].y) == len(closes) - 1
    assert "超過 ±3%：2 天" in figure.layout.annotations[0].text


def test_price_chart_marks_volume_spikes():
    from stocklens.analysis import add_moving_averages

    data = _frame([10.0] * 16, [1000] * 10 + [5000] + [1000] * 5)
    figure = build_price_chart(add_moving_averages(data, windows=(5, 20)), volume_spikes(data))
    assert any(trace.name == "爆量日" and len(trace.x) == 1 for trace in figure.data)
