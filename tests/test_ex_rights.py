from datetime import date

import pandas as pd
import pytest

from stocklens import ex_rights, twse_history
from stocklens.data_sources import DataFetchError, DataFormatError
from stocklens.ex_rights import (
    ExRightEvent,
    adjust_for_ex_rights,
    describe_ex_rights,
    iter_ex_rights,
    symbol_from_filename,
)
from stocklens.plain_language import plain_points
from stocklens.ui import build_price_chart
from stocklens.analysis import add_moving_averages

FIELDS = [
    "資料日期", "股票代號", "股票名稱", "除權息前收盤價", "除權息參考價", "權值+息值", "權/息",
    "漲停價格", "跌停價格", "開盤競價基準", "減除股利參考價", "詳細資料",
    "最近一次申報資料 季別/日期", "最近一次申報每股 (單位)淨值", "最近一次申報每股 (單位)盈餘",
]


@pytest.fixture(autouse=True)
def _fast_throttle(monkeypatch):
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 0)


def _row(day, code, prev, ref, value, kind="息"):
    roc = f"{int(day[:4]) - 1911}年{day[5:7]}月{day[8:10]}日"
    return [roc, code, "測試", prev, ref, value, kind, "", "", "", "", "", "", "", ""]


class Loader:
    def __init__(self, by_month, stat="OK"):
        self.by_month, self.stat, self.urls = by_month, stat, []

    def __call__(self, url, _timeout):
        self.urls.append(url)
        month = url.split("startDate=")[1][:6]
        if self.stat != "OK":
            return {"stat": self.stat}
        return {"stat": "OK", "fields": FIELDS, "data": self.by_month.get(month, [])}


def _run(loader, symbols, start, end, **kwargs):
    items = list(iter_ex_rights(symbols, start, end, json_loader=loader, **kwargs))
    return items[:-1], items[-1]


def _frame(closes, start="2026-11-02"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame(
        {"Date": dates, "Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1000}
    )


def test_reads_one_month_per_request_and_filters_symbols():
    loader = Loader(
        {
            "202610": [_row("2026-10-16", "00894", "40.00", "39.00", "1.000000")],
            "202611": [_row("2026-11-17", "00894", "38.71", "37.71", "1.000000"), _row("2026-11-17", "0050", "99", "98", "1")],
        }
    )
    progress, result = _run(loader, ["00894"], date(2026, 10, 1), date(2026, 11, 30), today=date(2026, 12, 14))
    assert [item.month for item in progress] == ["2026-10", "2026-11"]
    assert len(loader.urls) == 2 and "startDate=20261101&endDate=20261130" in loader.urls[1]
    events = result["00894"]
    assert [event.date for event in events] == [date(2026, 10, 16), date(2026, 11, 17)]
    assert events[1].factor == pytest.approx(37.71 / 38.71) and events[1].label == "除息"


def test_finished_months_are_cached_for_every_symbol(tmp_path):
    loader = Loader({"202611": [_row("2026-11-17", "00894", "38.71", "37.71", "1"), _row("2026-11-20", "0050", "99", "98", "1")]})
    _run(loader, ["00894"], date(2026, 11, 1), date(2026, 11, 30), cache_dir=tmp_path, today=date(2026, 12, 14))
    progress, result = _run(loader, ["0050"], date(2026, 11, 1), date(2026, 11, 30), cache_dir=tmp_path, today=date(2026, 12, 14))
    assert len(loader.urls) == 1 and progress[0].cached
    assert [event.date for event in result["0050"]] == [date(2026, 11, 20)]


def test_current_month_is_reread_on_a_new_day(tmp_path):
    loader = Loader({"202612": []})
    _run(loader, ["00894"], date(2026, 12, 1), date(2026, 12, 14), cache_dir=tmp_path, today=date(2026, 12, 14))
    _run(loader, ["00894"], date(2026, 12, 1), date(2026, 12, 14), cache_dir=tmp_path, today=date(2026, 12, 14))
    _run(loader, ["00894"], date(2026, 12, 1), date(2026, 12, 15), cache_dir=tmp_path, today=date(2026, 12, 15))
    assert len(loader.urls) == 2


def test_no_data_month_is_empty_and_errors_are_raised():
    progress, result = _run(Loader({}, stat="很抱歉，沒有符合條件的資料!"), ["00894"], date(2026, 11, 1), date(2026, 11, 30), today=date(2026, 12, 14))
    assert result == {"00894": []}
    with pytest.raises(DataFetchError):
        _run(Loader({}, stat="查詢日期大於今日"), ["00894"], date(2026, 11, 1), date(2026, 11, 30), today=date(2026, 12, 14))

    def broken(_url, _timeout):
        raise OSError("timed out")

    with pytest.raises(DataFetchError, match="無法連線"):
        _run(broken, ["00894"], date(2026, 11, 1), date(2026, 11, 30), today=date(2026, 12, 14))
    with pytest.raises(DataFormatError, match="缺少欄位"):
        _run(lambda _u, _t: {"stat": "OK", "fields": ["資料日期"], "data": []}, ["00894"], date(2026, 11, 1), date(2026, 11, 30), today=date(2026, 12, 14))


def test_long_ranges_are_refused_to_spare_the_service():
    with pytest.raises(ValueError, match="24 個月"):
        _run(Loader({}), ["00894"], date(2024, 1, 1), date(2026, 12, 14), today=date(2026, 12, 14))


def test_symbol_from_twse_download_filename():
    assert symbol_from_filename(r"C:\tmp\gradio\abc\STOCK_DAY_00894_202612.csv") == "00894"
    assert symbol_from_filename("stock_day_2330_202611.csv") == "2330"
    assert symbol_from_filename("demo_stock.csv") is None
    assert symbol_from_filename(None) is None


def test_adjustment_removes_the_payout_from_the_price_path():
    data = _frame([40.0, 41.0, 39.5, 42.0])  # 11/02..11/05; ex-dividend on 11/04
    event = ExRightEvent(date(2026, 11, 4), "00894", "測試", "息", 41.0, 39.5, 1.5)
    adjusted = adjust_for_ex_rights(data, [event])
    factor = 39.5 / 41.0
    assert adjusted["Close"].tolist() == pytest.approx([40 * factor, 41 * factor, 39.5, 42.0])
    # The ex-dividend day itself no longer looks like a fall.
    assert adjusted["Close"].iloc[2] == pytest.approx(adjusted["Close"].iloc[1])
    # Events on the first day, or outside the data, change nothing.
    edge = ExRightEvent(date(2026, 11, 2), "00894", "測試", "息", 40.0, 39.0, 1.0)
    later = ExRightEvent(date(2026, 12, 1), "00894", "測試", "息", 40.0, 39.0, 1.0)
    assert adjust_for_ex_rights(data, [edge, later])["Close"].tolist() == data["Close"].tolist()


def test_describe_and_plain_language():
    data = _frame([40.0, 41.0, 39.5, 42.0, 41.0])
    event = ExRightEvent(date(2026, 11, 4), "00894", "測試", "息", 41.0, 39.5, 1.5)
    facts = describe_ex_rights(data, [event])
    item = facts["ex_rights_events"][0]
    assert item["date"] == "2026-11-04" and item["day_return_percent"] == pytest.approx((39.5 / 41 - 1) * 100, abs=1e-4)
    assert facts["adjusted_period_return_percent"] > (41 / 40 - 1) * 100  # adding the payout back raises it
    text = "\n".join(
        plain_points({**facts, "period_return_percent": 2.5, "max_drawdown_percent": -3.66})
    )
    assert "**除權息**：這段期間有 1 次：2026/11/04 除息（每股 1.50 元，參考價從 41.00 調成 39.50" in text
    assert "未還原：漲 2.5%" in text


def test_plain_language_without_events_or_without_symbol():
    none = "\n".join(plain_points({"ex_rights_checked": True, "ex_rights_events": []}))
    assert "這段期間沒有除權息" in none
    skipped = "\n".join(plain_points({"ex_rights_checked": False, "ex_rights_note": "這份 CSV 沒有標示股票代號"}))
    assert "**除權息**：這份 CSV 沒有標示股票代號。" in skipped
    assert "**除權息**" not in "\n".join(plain_points({}))


def test_price_chart_marks_ex_rights_days():
    data = _frame([40.0 + i for i in range(10)])
    events = [{"date": "2026-11-04", "label": "除息", "kind": "息", "value": 1.5}]
    figure = build_price_chart(add_moving_averages(data, windows=(5, 20)), None, events)
    assert len(figure.layout.shapes) == 1
    assert any("除息 1.50 元" in annotation.text for annotation in figure.layout.annotations)
