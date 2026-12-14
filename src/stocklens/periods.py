"""Pick the slice of the loaded history to analyse.

Relative choices ("最近 1 個月") count back from the *last date in the data*,
not from today, so the same CSV always gives the same result.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd


PERIOD_ALL = "全部資料"
PERIOD_1M = "最近 1 個月"
PERIOD_3M = "最近 3 個月"
PERIOD_6M = "最近 6 個月"
PERIOD_YTD = "今年以來"
PERIOD_CUSTOM = "自訂日期"
PERIOD_CHOICES = (PERIOD_ALL, PERIOD_1M, PERIOD_3M, PERIOD_6M, PERIOD_YTD, PERIOD_CUSTOM)
_MONTHS_BACK = {PERIOD_1M: 1, PERIOD_3M: 3, PERIOD_6M: 6}

MIN_PERIOD_DAYS = 5

_DAY = re.compile(r"^\s*(\d{4})[-/.]?(\d{1,2})[-/.]?(\d{1,2})\s*$")


@dataclass(frozen=True)
class PeriodSelection:
    data: pd.DataFrame
    label: str | None  # None when the whole history is used
    rows_before: int
    rows_after: int


def parse_day(text: str | None, field: str) -> pd.Timestamp | None:
    """``2026-11-03``, ``2026/11/3`` or ``20261103`` -> Timestamp; blank -> None."""

    if not text or not str(text).strip():
        return None
    match = _DAY.match(str(text))
    if not match:
        raise ValueError(f"{field}格式應為 YYYY-MM-DD，例如 2026-11-03")
    year, month, day = (int(part) for part in match.groups())
    try:
        return pd.Timestamp(year=year, month=month, day=day)
    except ValueError as exc:
        raise ValueError(f"{field}不是有效的日期：{text}") from exc


def _day(value: pd.Timestamp) -> str:
    return value.date().isoformat()


def select_period(
    data: pd.DataFrame,
    preset: str | None,
    start_text: str | None = None,
    end_text: str | None = None,
) -> PeriodSelection:
    """Return the rows inside the chosen period (index reset)."""

    dates = pd.to_datetime(data["Date"])
    preset = preset or PERIOD_ALL
    first, last = dates.min(), dates.max()
    if preset == PERIOD_ALL:
        return PeriodSelection(data, None, len(data), len(data))

    if preset in _MONTHS_BACK:
        start, end = last - pd.DateOffset(months=_MONTHS_BACK[preset]) + pd.Timedelta(days=1), last
    elif preset == PERIOD_YTD:
        start, end = pd.Timestamp(year=last.year, month=1, day=1), last
    elif preset == PERIOD_CUSTOM:
        start = parse_day(start_text, "起始日期") or first
        end = parse_day(end_text, "結束日期") or last
        if start > end:
            raise ValueError("起始日期不可晚於結束日期")
    else:
        raise ValueError(f"不認得的分析期間：{preset}")

    mask = (dates >= start) & (dates <= end)
    chosen = data.loc[mask].reset_index(drop=True)
    covered = f"資料涵蓋 {_day(first)}～{_day(last)}"
    if chosen.empty:
        raise ValueError(f"選擇的期間 {_day(start)}～{_day(end)} 沒有任何交易日（{covered}）")
    if len(chosen) < MIN_PERIOD_DAYS:
        raise ValueError(
            f"選擇的期間只有 {len(chosen)} 個交易日，至少需要 {MIN_PERIOD_DAYS} 天才能計算波動與回撤"
            f"（{covered}）"
        )
    shown_first = _day(pd.Timestamp(chosen["Date"].iloc[0]))
    shown_last = _day(pd.Timestamp(chosen["Date"].iloc[-1]))
    label = f"{preset}（{shown_first}～{shown_last}，{len(chosen)} 個交易日）"
    return PeriodSelection(chosen, label, len(data), len(chosen))


__all__ = [
    "MIN_PERIOD_DAYS",
    "PERIOD_ALL",
    "PERIOD_CHOICES",
    "PERIOD_CUSTOM",
    "PeriodSelection",
    "parse_day",
    "select_period",
]
