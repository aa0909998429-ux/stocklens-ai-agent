"""Ex-rights / ex-dividend days from the TWSE 「除權除息計算結果表」 (TWT49U).

TWSE daily prices are *not* adjusted: on an ex-dividend day the reference
price drops by the payout, so the raw series shows a fall that was really
money paid to holders.  This module finds those days and rebuilds a
dividend-adjusted close so the report can show both views side by side.

One request returns one calendar month for *all* listed securities, so a
cached month serves every symbol.  Requests share the throttle in
:mod:`stocklens.twse_history`; finished months are cached for good and the
current month is re-read once per day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlencode

import pandas as pd

from stocklens import twse_history
from stocklens.analysis import calculate_metrics, validate_stock_data
from stocklens.data_sources import (
    DataFetchError,
    DataFormatError,
    DataSourceError,
    FileCache,
    _default_json_loader,
)
from stocklens.twse_history import FetchProgress, JsonLoader

EX_RIGHTS_URL = "https://www.twse.com.tw/rwd/zh/exRight/TWT49U"
MAX_EX_RIGHTS_MONTHS = 24
PROGRESS_LABEL = "除權息"
_NO_DATA_HINT = "沒有符合條件"
_ROC_DAY = re.compile(r"^\s*(\d{2,3})年(\d{1,2})月(\d{1,2})日\s*$")
_FILENAME_SYMBOL = re.compile(r"STOCK_DAY_([0-9]{4}[0-9A-Z]{0,2})_\d{6}", re.IGNORECASE)
_FIELDS = {
    "date": "資料日期",
    "symbol": "股票代號",
    "name": "股票名稱",
    "prev_close": "除權息前收盤價",
    "reference_price": "除權息參考價",
    "value": "權值+息值",
    "kind": "權/息",
}


@dataclass(frozen=True)
class ExRightEvent:
    date: date
    symbol: str
    name: str
    kind: str  # 息, 權 or 權息
    prev_close: float
    reference_price: float
    value: float  # cash + stock value per share, as TWSE reports it

    @property
    def factor(self) -> float:
        """Multiply earlier prices by this to put them on the post-event basis."""

        return self.reference_price / self.prev_close

    @property
    def label(self) -> str:
        return {"息": "除息", "權": "除權", "權息": "除權息"}.get(self.kind, "除權息")


def symbol_from_filename(path: str | Path | None) -> str | None:
    """``STOCK_DAY_00894_202612.csv`` (a TWSE download) -> ``00894``."""

    match = _FILENAME_SYMBOL.search(Path(str(path or "")).name)
    return match.group(1).upper() if match else None


def _roc_day(text: str) -> date:
    match = _ROC_DAY.match(str(text))
    if not match:
        raise DataFormatError(f"無法解析除權息日期：{text}")
    year, month, day = (int(part) for part in match.groups())
    return date(year + 1911, month, day)


def _number(text: Any) -> float:
    return float(str(text).replace(",", "").strip())


def _rows_from_payload(payload: Any, month: date) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise DataFormatError("證交所除權息回應格式錯誤")
    stat = str(payload.get("stat", ""))
    if stat != "OK":
        if _NO_DATA_HINT in stat:
            return []
        raise DataFetchError(f"證交所除權息回應：{stat or '未知錯誤'}（{month:%Y-%m}）")
    fields, data = payload.get("fields"), payload.get("data")
    if not isinstance(fields, list) or not isinstance(data, list):
        raise DataFormatError("證交所除權息回應缺少 fields 或 data")
    missing = [name for name in _FIELDS.values() if name not in fields]
    if missing:
        raise DataFormatError(f"證交所除權息回應缺少欄位：{', '.join(missing)}")
    rows = []
    for raw in data:
        if not isinstance(raw, list):
            continue
        record = dict(zip(fields, raw))
        rows.append({key: record[name] for key, name in _FIELDS.items()})
    return rows


def _event(row: dict[str, Any]) -> ExRightEvent | None:
    try:
        event = ExRightEvent(
            date=_roc_day(row["date"]),
            symbol=str(row["symbol"]).strip().upper(),
            name=str(row["name"]).strip(),
            kind=str(row["kind"]).strip(),
            prev_close=_number(row["prev_close"]),
            reference_price=_number(row["reference_price"]),
            value=_number(row["value"]),
        )
    except (ValueError, DataFormatError):
        return None
    if event.prev_close <= 0 or event.reference_price <= 0:
        return None
    return event


def months_between(start: date, end: date) -> list[date]:
    months, cursor = [], start.replace(day=1)
    while cursor <= end:
        months.append(cursor)
        cursor = date(cursor.year + cursor.month // 12, cursor.month % 12 + 1, 1)
    return months


def iter_ex_rights(
    symbols: Sequence[str],
    start: date,
    end: date,
    *,
    cache_dir: str | Path | None = None,
    json_loader: JsonLoader | None = None,
    timeout: float = 30.0,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[FetchProgress | dict[str, list[ExRightEvent]]]:
    """Yield a :class:`FetchProgress` per month, then ``{symbol: [events]}``.

    Only events strictly after ``start`` and on or before ``end`` matter for
    the price path, but every event in the covered months is returned; the
    caller filters by its own dates.
    """

    today = today or date.today()
    end = min(end, today)
    months = months_between(start, end)
    if len(months) > MAX_EX_RIGHTS_MONTHS:
        raise ValueError(
            f"資料跨 {len(months)} 個月，超過除權息查詢上限 {MAX_EX_RIGHTS_MONTHS} 個月"
            "（避免對證交所造成負擔）；可用「分析期間」縮短範圍"
        )
    if months and months[0].year < 2010:
        raise ValueError("除權息查詢只支援 2010 年以後的資料")
    wanted = {str(symbol).strip().upper() for symbol in symbols}
    cache = FileCache(cache_dir) if cache_dir is not None else None
    loader = json_loader or _default_json_loader
    current_month = today.replace(day=1)

    found: dict[str, list[ExRightEvent]] = {symbol: [] for symbol in wanted}
    for index, month in enumerate(months, start=1):
        key = f"twse-ex-rights:v1:{month:%Y%m}"
        cached = cache.read(key) if cache is not None else None
        usable = cached is not None and (
            month < current_month or cached.get("fetched_on") == today.isoformat()
        )
        yield FetchProgress(PROGRESS_LABEL, f"{month:%Y-%m}", index, len(months), usable)
        if usable:
            rows = cached.get("rows", [])
        else:
            last_day = (pd.Timestamp(month) + pd.offsets.MonthEnd(0)).date()
            query = urlencode(
                {"startDate": f"{month:%Y%m%d}", "endDate": f"{last_day:%Y%m%d}", "response": "json"}
            )
            twse_history._throttle(sleep, clock)
            try:
                payload = loader(f"{EX_RIGHTS_URL}?{query}", timeout)
            except DataSourceError:
                raise
            except Exception as exc:
                raise DataFetchError(f"無法連線到證交所除權息資料：{exc}") from exc
            rows = _rows_from_payload(payload, month)
            if cache is not None:
                cache.write(key, {"schema_version": 1, "fetched_on": today.isoformat(), "rows": rows})
        for row in rows:
            if str(row.get("symbol", "")).strip().upper() in wanted and (event := _event(row)):
                found[event.symbol].append(event)

    yield {symbol: sorted(events, key=lambda item: item.date) for symbol, events in found.items()}


def events_in_range(data: pd.DataFrame, events: Sequence[ExRightEvent]) -> list[ExRightEvent]:
    """Events that move the price path: after the first row, up to the last."""

    dates = pd.to_datetime(data["Date"])
    first, last = dates.min().date(), dates.max().date()
    return [event for event in events if first < event.date <= last]


def adjust_for_ex_rights(data: pd.DataFrame, events: Sequence[ExRightEvent]) -> pd.DataFrame:
    """Back-adjust prices so ex-rights days no longer show the payout as a fall.

    Every price before an ex-rights day is multiplied by that event's
    reference-price / previous-close ratio (TWSE's own figures), the usual
    backward adjustment.  Volume is left unchanged.
    """

    frame = validate_stock_data(data)
    factor = pd.Series(1.0, index=frame.index)
    for event in events_in_range(frame, events):
        factor[frame["Date"] < pd.Timestamp(event.date)] *= event.factor
    for column in ("Open", "High", "Low", "Close"):
        frame[column] = frame[column] * factor
    return frame


def describe_ex_rights(data: pd.DataFrame, events: Sequence[ExRightEvent]) -> dict[str, Any]:
    """Facts for the plain-language summary: each event and adjusted metrics."""

    frame = validate_stock_data(data)
    inside = events_in_range(frame, events)
    facts: dict[str, Any] = {"ex_rights_checked": True, "ex_rights_events": []}
    closes = frame.set_index(frame["Date"].dt.date)["Close"]
    for event in inside:
        prior = closes[closes.index < event.date]
        on_day = closes.get(event.date)
        day_return = (
            round(float((on_day / prior.iloc[-1] - 1) * 100), 4)
            if on_day is not None and not prior.empty
            else None
        )
        facts["ex_rights_events"].append(
            {
                "date": event.date.isoformat(),
                "kind": event.kind,
                "label": event.label,
                "value": event.value,
                "prev_close": event.prev_close,
                "reference_price": event.reference_price,
                "reference_change_percent": round((event.factor - 1) * 100, 4),
                "day_return_percent": day_return,
            }
        )
    if inside:
        adjusted = calculate_metrics(adjust_for_ex_rights(frame, inside))
        facts.update(
            adjusted_period_return_percent=adjusted["period_return_percent"],
            adjusted_max_drawdown_percent=adjusted["max_drawdown_percent"],
            adjusted_annualized_volatility_percent=adjusted["annualized_historical_volatility_percent"],
        )
    return facts


__all__ = [
    "EX_RIGHTS_URL",
    "MAX_EX_RIGHTS_MONTHS",
    "PROGRESS_LABEL",
    "ExRightEvent",
    "adjust_for_ex_rights",
    "describe_ex_rights",
    "events_in_range",
    "iter_ex_rights",
    "months_between",
    "symbol_from_filename",
]
