"""Side-by-side historical comparison of two to three price series.

All series are cut to the dates they *share*, then each is rescaled so its
first shared close equals 100 ("期初的 100 元").  Metrics per series come from
the same :func:`stocklens.analysis.calculate_metrics` used everywhere else,
run on the shared dates only, so the numbers are directly comparable.
Descriptive only: no ranking is a recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

from stocklens.analysis import calculate_metrics
from stocklens.plain_language import band

MAX_SERIES = 3


@dataclass(frozen=True)
class Comparison:
    labels: list[str]
    normalized: pd.DataFrame  # Date + one column per label, first row = 100
    metrics: dict[str, dict[str, Any]]
    shared_days: int
    dropped: dict[str, int] = field(default_factory=dict)  # rows outside the shared dates


def compare_series(series: Mapping[str, pd.DataFrame]) -> Comparison:
    """Align validated OHLCV frames on shared dates and compute metrics for each."""

    if not 2 <= len(series) <= MAX_SERIES:
        raise ValueError(f"比較需要 2 到 {MAX_SERIES} 檔資料")
    shared = None
    for frame in series.values():
        dates = set(pd.to_datetime(frame["Date"]))
        shared = dates if shared is None else shared & dates
    shared_dates = sorted(shared or [])
    if len(shared_dates) < 2:
        raise ValueError("比較對象之間共同的交易日少於 2 天，無法比較；請確認期間是否重疊")

    normalized = pd.DataFrame({"Date": shared_dates})
    metrics: dict[str, dict[str, Any]] = {}
    dropped: dict[str, int] = {}
    for label, frame in series.items():
        subset = frame[pd.to_datetime(frame["Date"]).isin(shared_dates)].sort_values("Date")
        dropped[label] = int(len(frame) - len(subset))
        closes = subset["Close"].to_numpy(dtype=float)
        normalized[label] = closes / closes[0] * 100
        metrics[label] = calculate_metrics(subset.reset_index(drop=True))
    return Comparison(list(series), normalized, metrics, len(shared_dates), dropped)


def comparison_points(comparison: Comparison) -> list[str]:
    """Plain-language sentences about the comparison (facts, no advice)."""

    m = comparison.metrics
    first = comparison.normalized["Date"].iloc[0].date().isoformat().replace("-", "/")
    last = comparison.normalized["Date"].iloc[-1].date().isoformat().replace("-", "/")
    points = [
        f"**比較範圍**：只用 {len(comparison.labels)} 檔都有交易的 {comparison.shared_days} 天"
        f"（{first} 到 {last}），每檔都從「期初 100 元」開始算。"
    ]
    for label in comparison.labels:
        item = m[label]
        change = item["period_return_percent"]
        word = "漲" if change > 0 else "跌" if change < 0 else "持平"
        points.append(
            f"**{label}**：100 元 → {100 + change:,.1f} 元（{word} {abs(change):.1f}%），"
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
