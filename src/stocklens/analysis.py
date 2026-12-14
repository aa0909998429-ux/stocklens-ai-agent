"""Deterministic historical stock-data analysis tools.

These functions calculate descriptive historical metrics only. They do not
predict prices or produce buy/sell recommendations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")
PRICE_COLUMNS = ("Open", "High", "Low", "Close")


def validate_stock_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an OHLCV dataframe.

    Returns a cleaned copy sorted by date. Invalid or ambiguous input raises a
    ValueError so the caller can show a clear message instead of guessing.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"缺少必要欄位：{', '.join(missing)}")

    frame = data.loc[:, REQUIRED_COLUMNS].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in (*PRICE_COLUMNS, "Volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame.isna().any().any():
        invalid_columns = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"下列欄位含有空值或無法解析的資料：{', '.join(invalid_columns)}")
    if frame["Date"].duplicated().any():
        raise ValueError("日期欄位含有重複值")
    if (frame[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("價格必須大於 0")
    if (frame["Volume"] < 0).any():
        raise ValueError("成交量不可小於 0")
    if (frame["High"] < frame[["Open", "Low", "Close"]].max(axis=1)).any():
        raise ValueError("High 不可小於同日的 Open、Low 或 Close")
    if (frame["Low"] > frame[["Open", "High", "Close"]].min(axis=1)).any():
        raise ValueError("Low 不可大於同日的 Open、High 或 Close")
    if len(frame) < 2:
        raise ValueError("至少需要兩筆不同日期的資料")

    return frame.sort_values("Date").reset_index(drop=True)


def load_stock_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a UTF-8 CSV file containing OHLCV data."""

    return validate_stock_data(pd.read_csv(path))


def add_moving_averages(
    data: pd.DataFrame,
    windows: Iterable[int] = (5, 20),
) -> pd.DataFrame:
    """Return a copy with simple moving-average columns added."""

    frame = validate_stock_data(data)
    for window in windows:
        if not isinstance(window, int) or window < 2 or window > 250:
            raise ValueError("移動平均視窗必須是 2 到 250 的整數")
        frame[f"MA{window}"] = frame["Close"].rolling(window=window).mean()
    return frame


def price_path_series(data: pd.DataFrame) -> pd.DataFrame:
    """Daily return and distance-from-peak series used by the risk chart.

    ``DailyReturnPct`` is the close-to-close change in percent (NaN on the
    first day); ``DrawdownPct`` is how far each close sits below the highest
    close so far, using the same definition as ``calculate_metrics``.
    """

    frame = validate_stock_data(data)
    closes = frame["Close"]
    return pd.DataFrame(
        {
            "Date": frame["Date"],
            "Close": closes,
            "DailyReturnPct": closes.pct_change() * 100,
            "DrawdownPct": (closes / closes.cummax() - 1) * 100,
        }
    )


def describe_price_path(data: pd.DataFrame) -> dict[str, float | int | str | bool]:
    """Plain historical facts behind the headline metrics.

    Counts of up/down days, the biggest single-day moves and the peak and
    trough of the deepest drawdown.  Descriptive only: nothing here looks
    beyond the last row of the input.
    """

    path = price_path_series(data)
    returns = path["DailyReturnPct"].dropna()
    dates = path["Date"].dt.date.map(lambda d: d.isoformat())
    closes = path["Close"]

    trough_index = int(path["DrawdownPct"].idxmin())
    peak_index = int(closes.iloc[: trough_index + 1].idxmax())
    recovered = bool(closes.iloc[trough_index:].max() >= closes.iloc[peak_index])

    best_index = int(returns.idxmax())
    worst_index = int(returns.idxmin())
    return {
        "up_days": int((returns > 0).sum()),
        "down_days": int((returns < 0).sum()),
        "flat_days": int((returns == 0).sum()),
        "best_day_date": dates.iloc[best_index],
        "best_day_return_percent": round(float(returns.loc[best_index]), 4),
        "worst_day_date": dates.iloc[worst_index],
        "worst_day_return_percent": round(float(returns.loc[worst_index]), 4),
        "drawdown_peak_date": dates.iloc[peak_index],
        "drawdown_peak_close": round(float(closes.iloc[peak_index]), 4),
        "drawdown_trough_date": dates.iloc[trough_index],
        "drawdown_trough_close": round(float(closes.iloc[trough_index]), 4),
        "recovered_to_peak": recovered,
    }


BIG_MOVE_THRESHOLD = 3.0  # percent, single day
VOLUME_WINDOW = 20  # trading days used as "normal" volume
VOLUME_MULTIPLE = 2.0  # a day above this multiple of normal volume is marked
VOLUME_MIN_HISTORY = 5  # days of history needed before a day can be judged


def monthly_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close return of each calendar month in the data.

    A month is measured from the previous month's last close to its own last
    close.  The first month has no previous close, so it starts from the first
    close in the data (``FromFirstDay`` is True for that row).
    """

    frame = validate_stock_data(data)
    month = frame["Date"].dt.to_period("M")
    last_close = frame.groupby(month)["Close"].last()
    base = last_close.shift(1)
    base.iloc[0] = frame["Close"].iloc[0]
    days = frame.groupby(month)["Close"].size()
    return pd.DataFrame(
        {
            "Month": [str(period) for period in last_close.index],
            "Year": [period.year for period in last_close.index],
            "MonthNumber": [period.month for period in last_close.index],
            "ReturnPct": ((last_close / base - 1) * 100).round(4).to_numpy(),
            "TradingDays": days.to_numpy(),
            "FromFirstDay": [index == 0 for index in range(len(last_close))],
        }
    )


def volume_spikes(
    data: pd.DataFrame,
    window: int = VOLUME_WINDOW,
    multiple: float = VOLUME_MULTIPLE,
) -> pd.DataFrame:
    """Days whose volume is above ``multiple`` x the median of the days before.

    "Normal" is the median volume of the previous ``window`` trading days (at
    least ``VOLUME_MIN_HISTORY`` of them), so a spike never judges itself.
    """

    frame = validate_stock_data(data)
    normal = (
        frame["Volume"].shift(1).rolling(window=window, min_periods=VOLUME_MIN_HISTORY).median()
    )
    ratio = frame["Volume"] / normal.where(normal > 0)
    returns = frame["Close"].pct_change() * 100
    mask = ratio > multiple
    return pd.DataFrame(
        {
            "Date": frame.loc[mask, "Date"],
            "Volume": frame.loc[mask, "Volume"],
            "Close": frame.loc[mask, "Close"],
            "Ratio": ratio[mask].round(2),
            "ReturnPct": returns[mask].round(4),
        }
    ).reset_index(drop=True)


def describe_patterns(data: pd.DataFrame) -> dict[str, object]:
    """Monthly, big-move and volume facts for the plain-language summary."""

    frame = validate_stock_data(data)
    months = monthly_returns(frame)
    returns = (frame["Close"].pct_change() * 100).dropna()
    big = returns[returns.abs() >= BIG_MOVE_THRESHOLD]
    spikes = volume_spikes(frame)
    best = months.loc[months["ReturnPct"].idxmax()]
    worst = months.loc[months["ReturnPct"].idxmin()]
    top_spikes = spikes.sort_values("Ratio", ascending=False).head(3)
    return {
        "months_covered": int(len(months)),
        "months_up": int((months["ReturnPct"] > 0).sum()),
        "months_down": int((months["ReturnPct"] < 0).sum()),
        "best_month": best["Month"],
        "best_month_return_percent": float(best["ReturnPct"]),
        "worst_month": worst["Month"],
        "worst_month_return_percent": float(worst["ReturnPct"]),
        "big_move_threshold_percent": BIG_MOVE_THRESHOLD,
        "big_move_days": int(len(big)),
        "big_up_days": int((big > 0).sum()),
        "big_down_days": int((big < 0).sum()),
        "return_days": int(len(returns)),
        "volume_window_days": VOLUME_WINDOW,
        "volume_multiple": VOLUME_MULTIPLE,
        "volume_judged": bool(len(frame) > VOLUME_MIN_HISTORY),
        "volume_spike_days": int(len(spikes)),
        "volume_spikes": [
            {
                "date": row.Date.date().isoformat(),
                "ratio": float(row.Ratio),
                "return_percent": None if pd.isna(row.ReturnPct) else float(row.ReturnPct),
            }
            for row in top_spikes.itertuples()
        ],
    }


def calculate_metrics(data: pd.DataFrame, trading_days: int = 252) -> dict[str, float | int | str]:
    """Calculate descriptive return, volatility and drawdown metrics."""

    frame = validate_stock_data(data)
    if trading_days <= 0:
        raise ValueError("trading_days 必須大於 0")

    closes = frame["Close"]
    daily_returns = closes.pct_change().dropna()
    running_peak = closes.cummax()
    drawdown = closes / running_peak - 1

    daily_volatility = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    return {
        "start_date": frame["Date"].iloc[0].date().isoformat(),
        "end_date": frame["Date"].iloc[-1].date().isoformat(),
        "observations": int(len(frame)),
        "start_close": round(float(closes.iloc[0]), 4),
        "end_close": round(float(closes.iloc[-1]), 4),
        "period_return_percent": round(float((closes.iloc[-1] / closes.iloc[0] - 1) * 100), 4),
        "daily_volatility_percent": round(daily_volatility * 100, 4),
        "annualized_historical_volatility_percent": round(
            daily_volatility * np.sqrt(trading_days) * 100,
            4,
        ),
        "max_drawdown_percent": round(float(drawdown.min() * 100), 4),
    }
