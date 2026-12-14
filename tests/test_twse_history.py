"""TWSE monthly history: parsing, validation, throttling and the month cache."""

from datetime import date

import pytest

from stocklens import twse_history
from stocklens.data_sources import DataFetchError, DataFormatError
from stocklens.twse_history import (
    FetchProgress,
    fetch_twse_history,
    iter_twse_history,
    month_range,
    normalize_symbol,
)

TODAY = date(2026, 12, 14)
FIELDS = ["日期", "成交股數", "成交金額", "開盤價", "最高價", "最低價", "收盤價", "漲跌價差", "成交筆數", "註記"]


def payload(month_roc: str, rows):
    return {"stat": "OK", "title": f"{month_roc} 00894 中信小資高價30   各日成交資訊", "fields": FIELDS, "data": rows}


NOV = payload(
    "115年11月",
    [
        ["115/11/03", "1,000", "40,000", "40.00", "41.00", "39.50", "40.50", "+0.5", "10", ""],
        ["115/11/04", "0", "0", "--", "--", "--", "--", " 0.00", "0", ""],  # no trade that day
        ["115/11/05", "2,000", "80,000", "40.50", "41.20", "40.00", "41.00", "+0.5", "12", ""],
    ],
)
DEC = payload(
    "115年12月",
    [["115/12/01", "1,145,816", "44,990,299", "38.44", "39.88", "38.44", "39.04", "+1.14", "983", ""]],
)


class Recorder:
    def __init__(self, responses):
        self.responses = responses
        self.urls = []

    def __call__(self, url, _timeout):
        self.urls.append(url)
        month = url.split("date=")[1][:6]
        return self.responses[month]


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 0)


def test_fetch_joins_months_converts_dates_and_drops_untraded_days(tmp_path):
    loader = Recorder({"202611": NOV, "202612": DEC})
    result = fetch_twse_history("00894", "2026-11", "2026-12", json_loader=loader, today=TODAY)

    assert result.symbol == "00894" and result.name == "中信小資高價30"
    assert result.data["Date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-11-03", "2026-11-05", "2026-12-01"]
    assert result.data["Volume"].tolist() == [1000, 2000, 1145816]
    assert len(loader.urls) == 2 and "stockNo=00894" in loader.urls[0]


def test_progress_is_reported_per_month():
    loader = Recorder({"202611": NOV, "202612": DEC})
    items = list(iter_twse_history("00894", "2026-11", "2026-12", json_loader=loader, today=TODAY))
    progress = [item for item in items if isinstance(item, FetchProgress)]
    assert [(p.month, p.index, p.total) for p in progress] == [("2026-11", 1, 2), ("2026-12", 2, 2)]


def test_past_months_are_cached_and_current_month_refetched_next_day(tmp_path):
    loader = Recorder({"202611": NOV, "202612": DEC})
    fetch_twse_history("00894", "2026-11", "2026-12", json_loader=loader, cache_dir=tmp_path, today=TODAY)
    again = fetch_twse_history("00894", "2026-11", "2026-12", json_loader=loader, cache_dir=tmp_path, today=TODAY)
    assert len(loader.urls) == 2 and again.from_cache is True

    fetch_twse_history(
        "00894", "2026-11", "2026-12", json_loader=loader, cache_dir=tmp_path, today=date(2026, 12, 15)
    )
    assert len(loader.urls) == 3 and "date=20261201" in loader.urls[-1]


def test_throttle_waits_between_requests(monkeypatch):
    monkeypatch.setattr(twse_history, "MIN_INTERVAL", 2.0)
    monkeypatch.setattr(twse_history, "_last_request", [0.0])
    now = [100.0]
    waits = []

    def sleep(seconds):
        waits.append(round(seconds, 3))
        now[0] += seconds

    loader = Recorder({"202611": NOV, "202612": DEC})
    fetch_twse_history(
        "00894", "2026-11", "2026-12", json_loader=loader, today=TODAY, sleep=sleep, clock=lambda: now[0]
    )
    assert waits == [2.0]


def test_no_data_anywhere_explains_listed_only():
    loader = Recorder({"202612": {"stat": "很抱歉，沒有符合條件的資料!", "total": 0}})
    with pytest.raises(DataFormatError, match="上櫃"):
        fetch_twse_history("9999", "2026-12", "2026-12", json_loader=loader, today=TODAY)


def test_other_twse_errors_are_reported():
    loader = Recorder({"202612": {"stat": "查詢日期大於今日，請重新查詢!"}})
    with pytest.raises(DataFetchError, match="查詢日期大於今日"):
        fetch_twse_history("00894", "2026-12", "2026-12", json_loader=loader, today=TODAY)


def test_network_errors_become_fetch_errors():
    def broken(_url, _timeout):
        raise OSError("timed out")

    with pytest.raises(DataFetchError, match="無法連線到證交所"):
        fetch_twse_history("00894", "2026-12", "2026-12", json_loader=broken, today=TODAY)


@pytest.mark.parametrize("good", ["2330", "0050", "00894", "00632R", " 2330 "])
def test_symbols_accepted(good):
    assert normalize_symbol(good) == good.strip()


@pytest.mark.parametrize("bad", ["", "23", "AAPL", "2330.TW", "1234567"])
def test_symbols_rejected(bad):
    with pytest.raises(ValueError):
        normalize_symbol(bad)


def test_month_range_rules():
    assert len(month_range("2026-01", "2026-12", today=TODAY)) == 12
    assert month_range("2025/12", "202601", today=TODAY) == [date(2025, 12, 1), date(2026, 1, 1)]
    with pytest.raises(ValueError, match="最多"):
        month_range("2025-01", "2026-12", today=TODAY)
    with pytest.raises(ValueError, match="晚於本月"):
        month_range("2026-12", "2027-01", today=TODAY)
    with pytest.raises(ValueError, match="不可晚於結束"):
        month_range("2026-12", "2026-11", today=TODAY)
    with pytest.raises(ValueError, match="格式"):
        month_range("12-2026", "2026-12", today=TODAY)
