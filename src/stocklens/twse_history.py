"""Historical daily prices from the TWSE 「個股日成交資訊」 (STOCK_DAY) API.

One request returns one calendar month for one listed (上市) security, in
the same shape as the CSV a user can download from the TWSE website.  This is
historical end-of-day data, not a real-time quote.

Two safeguards keep the public service happy and results reproducible:

* **Throttle** – every request in the process waits at least
  :data:`MIN_INTERVAL` seconds after the previous one (TWSE blocks clients that
  send more than about three requests in five seconds).
* **Month cache** – finished months never change, so they are cached for
  good; the current month is re-fetched once per calendar day.

Network access goes through an injectable JSON loader so tests stay offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlencode

import pandas as pd

from stocklens.data_sources import (
    DataFetchError,
    DataFormatError,
    DataSourceError,
    FileCache,
    StockDataResult,
    _default_json_loader,
    normalize_ohlcv,
)

STOCK_DAY_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY"
MAX_MONTHS = 12
MIN_INTERVAL = 2.0
SYMBOL_PATTERN = re.compile(r"^[0-9]{4}[0-9A-Z]{0,2}$")
_NO_DATA_HINT = "沒有符合條件"

JsonLoader = Callable[[str, float], Any]

_throttle_lock = threading.Lock()
_last_request = [0.0]


@dataclass(frozen=True)
class FetchProgress:
    """Yielded before each month is read (``cached`` months need no request)."""

    symbol: str
    month: str  # YYYY-MM
    index: int  # 1-based
    total: int
    cached: bool


def normalize_symbol(symbol: str) -> str:
    text = str(symbol or "").strip().upper()
    if not SYMBOL_PATTERN.match(text):
        raise ValueError(f"股票代號「{symbol}」格式不正確，請輸入上市證券代號，例如 2330、0050、00894")
    return text


def parse_month(value: str) -> date:
    """Accept ``2026-07``, ``2026/7`` or ``202607`` and return the 1st of that month."""

    text = str(value or "").strip()
    match = re.match(r"^(\d{4})[-/.]?(\d{1,2})$", text)
    if not match:
        raise ValueError(f"月份「{value}」格式不正確，請用 2026-07 這種格式")
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise ValueError(f"月份「{value}」不存在")
    return date(year, month, 1)


def month_range(start: str, end: str, *, today: date | None = None) -> list[date]:
    """Months from ``start`` to ``end`` inclusive, checked against today and the cap."""

    first, last = parse_month(start), parse_month(end)
    current = (today or date.today()).replace(day=1)
    if first > last:
        raise ValueError("起始月份不可晚於結束月份")
    if last > current:
        raise ValueError(f"結束月份不可晚於本月（{current:%Y-%m}）")
    if first.year < 2010:
        raise ValueError("目前只支援 2010 年以後的資料")
    months = []
    cursor = first
    while cursor <= last:
        months.append(cursor)
        cursor = date(cursor.year + cursor.month // 12, cursor.month % 12 + 1, 1)
    if len(months) > MAX_MONTHS:
        raise ValueError(f"一次最多查詢 {MAX_MONTHS} 個月（目前選了 {len(months)} 個月）")
    return months


def _throttle(sleep: Callable[[float], None], clock: Callable[[], float]) -> None:
    with _throttle_lock:
        wait = _last_request[0] + MIN_INTERVAL - clock()
        if wait > 0:
            sleep(wait)
        _last_request[0] = clock()


def _security_name(title: str, symbol: str) -> str | None:
    # "115年12月 00894 中信小資高價30   各日成交資訊" -> "中信小資高價30"
    match = re.search(rf"{re.escape(symbol)}\s+(.+?)\s+各日成交資訊", title or "")
    return match.group(1).strip() if match else None


def _rows_from_payload(payload: Any, symbol: str, month: date) -> tuple[list[dict[str, Any]], str | None]:
    """Validate one month's JSON and return its rows (possibly empty) and name."""

    if not isinstance(payload, dict):
        raise DataFormatError("證交所回應格式錯誤")
    stat = str(payload.get("stat", ""))
    if stat != "OK":
        if _NO_DATA_HINT in stat:
            return [], None
        raise DataFetchError(f"證交所回應：{stat or '未知錯誤'}（{symbol} {month:%Y-%m}）")
    fields = payload.get("fields")
    data = payload.get("data")
    if not isinstance(fields, list) or not isinstance(data, list):
        raise DataFormatError("證交所回應缺少 fields 或 data")
    rows = [dict(zip(fields, row)) for row in data if isinstance(row, list)]
    return rows, _security_name(str(payload.get("title", "")), symbol)


def iter_twse_history(
    symbol: str,
    start_month: str,
    end_month: str,
    *,
    cache_dir: str | Path | None = None,
    json_loader: JsonLoader | None = None,
    timeout: float = 15.0,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[FetchProgress | StockDataResult]:
    """Yield a :class:`FetchProgress` per month, then the :class:`StockDataResult`.

    Days without a trade (TWSE shows ``--`` prices) are left out rather than
    filled in.  Raises :class:`DataSourceError` when nothing usable came back.
    """

    code = normalize_symbol(symbol)
    today = today or date.today()
    months = month_range(start_month, end_month, today=today)
    cache = FileCache(cache_dir) if cache_dir is not None else None
    loader = json_loader or _default_json_loader
    current_month = today.replace(day=1)

    all_rows: list[dict[str, Any]] = []
    name: str | None = None
    all_cached = True
    for index, month in enumerate(months, start=1):
        key = f"twse-stock-day:v1:{code}:{month:%Y%m}"
        cached = cache.read(key) if cache is not None else None
        usable = cached is not None and (
            month < current_month or cached.get("fetched_on") == today.isoformat()
        )
        yield FetchProgress(code, f"{month:%Y-%m}", index, len(months), usable)
        if usable:
            rows, month_name = cached.get("rows", []), cached.get("name")
        else:
            all_cached = False
            query = urlencode({"date": f"{month:%Y%m}01", "stockNo": code, "response": "json"})
            _throttle(sleep, clock)
            try:
                payload = loader(f"{STOCK_DAY_URL}?{query}", timeout)
            except DataSourceError:
                raise
            except Exception as exc:
                raise DataFetchError(f"無法連線到證交所：{exc}") from exc
            rows, month_name = _rows_from_payload(payload, code, month)
            if cache is not None:
                cache.write(
                    key,
                    {"schema_version": 1, "fetched_on": today.isoformat(), "name": month_name, "rows": rows},
                )
        all_rows.extend(rows)
        name = name or month_name

    if not all_rows:
        raise DataFormatError(
            f"證交所查無 {code} 在 {months[0]:%Y-%m}～{months[-1]:%Y-%m} 的資料。"
            "請確認代號與月份；上櫃（櫃買中心）股票請改用 CSV 上傳。"
        )
    raw = pd.DataFrame(all_rows)
    close_column = "收盤價" if "收盤價" in raw.columns else None
    if close_column is not None:
        traded = ~raw[close_column].astype(str).str.strip().isin(["--", "---", ""])
        raw = raw[traded]
    frame = normalize_ohlcv(raw)
    return_value = StockDataResult(
        frame,
        source="證交所個股日成交資訊",
        symbol=code,
        as_of_date=frame["Date"].iloc[-1].date().isoformat(),
        from_cache=all_cached,
        name=name,
    )
    yield return_value


def fetch_twse_history(symbol: str, start_month: str, end_month: str, **kwargs: Any) -> StockDataResult:
    """Blocking convenience wrapper around :func:`iter_twse_history`."""

    result = None
    for item in iter_twse_history(symbol, start_month, end_month, **kwargs):
        if isinstance(item, StockDataResult):
            result = item
    assert result is not None
    return result


def months_covering(start: date, end: date) -> tuple[str, str]:
    """``(YYYY-MM, YYYY-MM)`` spanning two dates, for fetching comparison data."""

    return f"{start:%Y-%m}", f"{end:%Y-%m}"


__all__ = [
    "FetchProgress",
    "MAX_MONTHS",
    "MIN_INTERVAL",
    "STOCK_DAY_URL",
    "fetch_twse_history",
    "iter_twse_history",
    "month_range",
    "months_covering",
    "normalize_symbol",
    "parse_month",
]
