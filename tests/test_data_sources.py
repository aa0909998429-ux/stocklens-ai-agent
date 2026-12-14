from pathlib import Path

import pandas as pd
import pytest

from stocklens.data_sources import (
    DataFetchError,
    DataFormatError,
    _decode_twse_payload,
    fetch_twse_snapshot,
    load_csv_data,
    normalize_ohlcv,
)


def test_decode_twse_payload_accepts_current_csv_response_format():
    body = (
        "日期,證券代號,證券名稱,成交股數,成交金額,開盤價,最高價,最低價,收盤價,漲跌價差,成交筆數\r\n"
        '"1151211","2330","台積電","12,345","100000","1000","1020","990","1015","5","999"\r\n'
    ).encode("utf-8")

    result = _decode_twse_payload(body, "text/csv")

    assert result[0]["證券代號"] == "2330"
    assert result[0]["成交股數"] == "12,345"


def test_decode_twse_payload_still_accepts_json():
    body = b'[{"Code":"2330","ClosingPrice":"1015"}]'
    assert _decode_twse_payload(body, "application/json")[0]["Code"] == "2330"


def test_normalize_ohlcv_accepts_chinese_columns_and_numeric_separators():
    result = normalize_ohlcv(
        pd.DataFrame(
            {
                "日期": ["2026-01-02", "2026-01-01"],
                "開盤價": ["102", "100"],
                "最高價": ["105", "103"],
                "最低價": ["101", "99"],
                "收盤價": ["104", "102"],
                "成交股數": ["1,200", "1,000"],
            }
        )
    )

    assert list(result.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]
    assert result["Date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-01-01", "2026-01-02"]
    assert result["Volume"].tolist() == [1000, 1200]


def test_normalize_ohlcv_rejects_ambiguous_aliases():
    frame = pd.DataFrame(
        {
            "Date": ["2026-01-01", "2026-01-02"],
            "日期": ["2026-01-01", "2026-01-02"],
            "Open": [10, 11],
            "High": [12, 12],
            "Low": [9, 10],
            "Close": [11, 11],
            "Volume": [100, 110],
        }
    )

    with pytest.raises(DataFormatError, match="無法判定"):
        normalize_ohlcv(frame)


def test_csv_loader_uses_normalized_file_cache(tmp_path: Path):
    csv_path = tmp_path / "history.csv"
    csv_path.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,10,12,9,11,100\n"
        "2026-01-02,11,13,10,12,120\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"

    first = load_csv_data(csv_path, cache_dir=cache_dir)
    second = load_csv_data(csv_path, cache_dir=cache_dir)

    assert first.from_cache is False
    assert second.from_cache is True
    assert first.source == "CSV"
    pd.testing.assert_frame_equal(first.data, second.data)
    assert len(list(cache_dir.glob("*.json"))) == 1


def _twse_payload():
    return [
        {
            "Code": "2330",
            "Name": "台積電",
            "TradeVolume": "12,345",
            "OpeningPrice": "1000",
            "HighestPrice": "1020",
            "LowestPrice": "990",
            "ClosingPrice": "1015",
        }
    ]


def test_twse_uses_injected_loader_timeout_and_normalizes_snapshot():
    calls = []

    def fake_loader(url, timeout):
        calls.append((url, timeout))
        return _twse_payload()

    result = fetch_twse_snapshot(
        " 2330 ",
        as_of_date="2026-11-07",
        timeout=3.5,
        json_loader=fake_loader,
    )

    assert calls == [("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", 3.5)]
    assert result.symbol == "2330"
    assert result.as_of_date == "2026-11-07"
    assert result.source == "TWSE 公開資料"
    assert result.data.iloc[0].to_dict() == {
        "Date": pd.Timestamp("2026-11-07"),
        "Open": 1000,
        "High": 1020,
        "Low": 990,
        "Close": 1015,
        "Volume": 12345,
    }


def test_twse_uses_official_roc_date_when_csv_record_provides_it():
    payload = _twse_payload()
    payload[0]["日期"] = "1151211"

    result = fetch_twse_snapshot(
        "2330",
        as_of_date="2026-12-13",
        json_loader=lambda _url, _timeout: payload,
    )

    assert result.as_of_date == "2026-12-11"
    assert result.data.iloc[0]["Date"] == pd.Timestamp("2026-12-11")


def test_twse_accepts_injected_http_client_and_fake_response():
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return _twse_payload()

    class FakeClient:
        def __init__(self):
            self.calls = []

        def get(self, url, *, timeout):
            self.calls.append((url, timeout))
            return FakeResponse()

    client = FakeClient()
    result = fetch_twse_snapshot(
        "2330", as_of_date="2026-11-07", timeout=2.0, http_client=client
    )

    assert client.calls == [
        ("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", 2.0)
    ]
    assert result.data.loc[0, "Close"] == 1015


def test_twse_cache_avoids_second_network_call(tmp_path: Path):
    first = fetch_twse_snapshot(
        "2330",
        as_of_date="2026-11-07",
        json_loader=lambda _url, _timeout: _twse_payload(),
        cache_dir=tmp_path,
    )

    def must_not_run(_url, _timeout):
        raise AssertionError("cache hit should not call the HTTP loader")

    second = fetch_twse_snapshot(
        "2330",
        as_of_date="2026-11-07",
        json_loader=must_not_run,
        cache_dir=tmp_path,
    )

    assert first.from_cache is False
    assert second.from_cache is True
    pd.testing.assert_frame_equal(first.data, second.data)


def test_twse_loader_error_is_wrapped_without_real_network():
    def broken_loader(_url, _timeout):
        raise TimeoutError("offline")

    with pytest.raises(DataFetchError, match="TWSE 資料請求失敗"):
        fetch_twse_snapshot("2330", json_loader=broken_loader)


def test_twse_unknown_symbol_and_invalid_number_are_rejected():
    with pytest.raises(DataFormatError, match="找不到股票代號"):
        fetch_twse_snapshot("2317", json_loader=lambda _url, _timeout: _twse_payload())

    payload = _twse_payload()
    payload[0]["ClosingPrice"] = "--"
    with pytest.raises(DataFormatError, match="無法解析"):
        fetch_twse_snapshot("2330", json_loader=lambda _url, _timeout: payload)


# TWSE 「各日成交資訊」 export: Big5, a title line, ROC dates, trailing notes.
TWSE_STOCK_DAY_EXPORT = (
    '"115年12月 00894 中信小資高價30   各日成交資訊"\r\n'
    '"日期","成交股數","成交金額","開盤價","最高價","最低價","收盤價","漲跌價差","成交筆數","註記",\r\n'
    '"115/12/01","1,145,816","44,990,299","38.44","39.88","38.44","39.04","+1.14","983","",\r\n'
    '"115/12/02","1,178,258","46,381,661","40.19","40.30","38.28","38.47","-0.57","1,031","",\r\n'
    '"115/12/03","970,013","38,672,639","38.66","40.45","38.66","40.23","+1.76","903","",\r\n'
    '"說明:"\r\n'
    '"符號說明:+/-/X表示漲/跌/不比價"\r\n'
)


def test_load_csv_data_reads_big5_twse_stock_day_export(tmp_path: Path):
    path = tmp_path / "STOCK_DAY_00894_202612.csv"
    path.write_bytes(TWSE_STOCK_DAY_EXPORT.encode("cp950"))

    result = load_csv_data(path)

    assert result.data["Date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
    ]
    assert result.data["Close"].tolist() == [39.04, 38.47, 40.23]
    assert result.data["Volume"].tolist() == [1145816, 1178258, 970013]


def test_load_csv_data_reads_utf8_twse_stock_day_export(tmp_path: Path):
    path = tmp_path / "stock_day_utf8.csv"
    path.write_text(TWSE_STOCK_DAY_EXPORT, encoding="utf-8-sig")

    assert len(load_csv_data(path).data) == 3


def test_load_csv_data_rejects_short_row_between_data_rows(tmp_path: Path):
    broken = TWSE_STOCK_DAY_EXPORT.replace(
        '"115/12/02","1,178,258"', '"115/12/02"\r\n"115/12/02x","1,178,258"', 1
    )
    path = tmp_path / "broken.csv"
    path.write_bytes(broken.encode("cp950"))

    with pytest.raises(Exception, match="欄位"):
        load_csv_data(path)


def test_normalize_ohlcv_leaves_western_dates_untouched():
    result = normalize_ohlcv(
        pd.DataFrame(
            {
                "Date": ["2026/12/01", "2026/12/02"],
                "Open": [10, 11],
                "High": [11, 12],
                "Low": [9, 10],
                "Close": [10.5, 11.5],
                "Volume": [100, 200],
            }
        )
    )

    assert result["Date"].dt.year.tolist() == [2026, 2026]
