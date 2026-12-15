"""Side-by-side historical comparison of two to three price series.

All series are cut to the dates they *share*, then each is rescaled so its
first shared close equals 100 ("期初的 100 元").  Metrics per series come from
the same :func:`stocklens.analysis.calculate_metrics` used everywhere else,
run on the shared dates only, so the numbers are directly comparable.

TWSE prices are not adjusted for dividends, so two funds that pay at
different times compare unfairly.  When ex-rights events are known for every
series, ``normalized`` and ``metrics`` hold the *adjusted* figures and the raw
ones are kept in ``raw_normalized`` / ``raw_metrics`` for reference.
Descriptive only: no ranking is a recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import pandas as pd

from stocklens.analysis import calculate_metrics
from stocklens.ex_rights import ExRightEvent, adjust_for_ex_rights, events_in_range
from stocklens.plain_language import band

MAX_SERIES = 3


@dataclass(frozen=True)
class Comparison:
    labels: list[str]
    normalized: pd.DataFrame  # Date + one column per label, first row = 100
    metrics: dict[str, dict[str, Any]]
    shared_days: int
    dropped: dict[str, int] = field(default_factory=dict)  # rows outside the shared dates
    # Set only when the figures above are ex-rights adjusted:
    raw_normalized: pd.DataFrame | None = None
    raw_metrics: dict[str, dict[str, Any]] | None = None
    ex_rights_counts: dict[str, int] = field(default_factory=dict)  # events inside the shared dates
    # Why the figures are *not* adjusted (shown to the reader), if known:
    adjust_note: str | None = None

    @property
    def adjusted(self) -> bool:
        return self.raw_metrics is not None


def compare_series(
    series: Mapping[str, pd.DataFrame],
    ex_rights: Mapping[str, Sequence[ExRightEvent]] | None = None,
    *,
    adjust_note: str | None = None,
) -> Comparison:
    """Align validated OHLCV frames on shared dates and compute metrics for each.

    ``ex_rights`` maps every label to its ex-rights events; with it the
    comparison is made on dividend-adjusted prices.  Without it (or when a
    label is missing) prices stay raw and ``adjust_note`` says why.
    """

    if not 2 <= len(series) <= MAX_SERIES:
        raise ValueError(f"比較需要 2 到 {MAX_SERIES} 檔資料")
    shared = None
    for frame in series.values():
        dates = set(pd.to_datetime(frame["Date"]))
        shared = dates if shared is None else shared & dates
    shared_dates = sorted(shared or [])
    if len(shared_dates) < 2:
        raise ValueError("比較對象之間共同的交易日少於 2 天，無法比較；請確認期間是否重疊")

    adjust = ex_rights is not None and all(label in ex_rights for label in series)
    if ex_rights is not None and not adjust and adjust_note is None:
        adjust_note = "部分比較對象沒有除權息資料"
    normalized = pd.DataFrame({"Date": shared_dates})
    raw_normalized = pd.DataFrame({"Date": shared_dates})
    metrics: dict[str, dict[str, Any]] = {}
    raw_metrics: dict[str, dict[str, Any]] = {}
    dropped: dict[str, int] = {}
    counts: dict[str, int] = {}
    for label, frame in series.items():
        subset = frame[pd.to_datetime(frame["Date"]).isin(shared_dates)].sort_values("Date").reset_index(drop=True)
        dropped[label] = int(len(frame) - len(subset))
        raw_closes = subset["Close"].to_numpy(dtype=float)
        raw_normalized[label] = raw_closes / raw_closes[0] * 100
        raw_metrics[label] = calculate_metrics(subset)
        if adjust:
            events = events_in_range(subset, ex_rights[label])
            counts[label] = len(events)
            adjusted = adjust_for_ex_rights(subset, events)
            closes = adjusted["Close"].to_numpy(dtype=float)
            normalized[label] = closes / closes[0] * 100
            metrics[label] = calculate_metrics(adjusted)
        else:
            normalized[label] = raw_normalized[label]
            metrics[label] = raw_metrics[label]
    if not adjust:
        return Comparison(list(series), normalized, metrics, len(shared_dates), dropped, adjust_note=adjust_note)
    return Comparison(
        list(series), normalized, metrics, len(shared_dates), dropped, raw_normalized, raw_metrics, counts
    )


def comparison_points(comparison: Comparison) -> list[str]:
    """Plain-language sentences about the comparison (facts, no advice)."""

    m = comparison.metrics
    first = comparison.normalized["Date"].iloc[0].date().isoformat().replace("-", "/")
    last = comparison.normalized["Date"].iloc[-1].date().isoformat().replace("-", "/")
    points = [
        f"**比較範圍**：只用 {len(comparison.labels)} 檔都有交易的 {comparison.shared_days} 天"
        f"（{first} 到 {last}），每檔都從「期初 100 元」開始算。"
    ]
    if comparison.adjusted:
        paid = [f"{label} {count} 次" for label, count in comparison.ex_rights_counts.items() if count]
        points.append(
            "**已還原權息**：以下數字把配發給股東的股利加回去計算，配息時間不同的標的才能公平比較"
            + (f"（期間內除權息：{'、'.join(paid)}）。" if paid else "（這段期間都沒有除權息）。")
        )
    elif comparison.adjust_note:
        points.append(
            f"**未還原權息**：{comparison.adjust_note}，以下用證交所原始收盤價比較；"
            "有配息的標的，數字會看起來比實際差。"
        )
    for label in comparison.labels:
        item = m[label]
        change = item["period_return_percent"]
        word = "漲" if change > 0 else "跌" if change < 0 else "持平"
        raw_note = ""
        if comparison.adjusted and comparison.ex_rights_counts.get(label):
            raw_change = comparison.raw_metrics[label]["period_return_percent"]
            raw_note = f"；未還原是 {raw_change:+.1f}%"
        points.append(
            f"**{label}**：100 元 → {100 + change:,.1f} 元（{word} {abs(change):.1f}%{raw_note}），"
            f"最慘時從高點跌了 {abs(item['max_drawdown_percent']):.1f}%，"
            f"平常晃動屬於「{band(item['annualized_historical_volatility_percent'])}」。"
        )
    by_return = sorted(comparison.labels, key=lambda key: m[key]["period_return_percent"])
    by_swing = sorted(comparison.labels, key=lambda key: m[key]["annualized_historical_volatility_percent"])
    by_drawdown = sorted(comparison.labels, key=lambda key: m[key]["max_drawdown_percent"])
    points.append(
        f"**一句話**：同一段期間，期末金額最高的是 {by_return[-1]}、最低的是 {by_return[0]}；"
        f"晃動最大的是 {by_swing[-1]}；最慘時跌最深的是 {by_drawdown[0]}。"
        "這只描述過去這段期間，換一段時間結果可能完全不同。"
    )
    return points


__all__ = ["Comparison", "MAX_SERIES", "compare_series", "comparison_points"]
