"""Plain-language explanations of already-computed historical metrics.

Every sentence here is built from numbers that ``analysis.py`` calculated;
nothing is predicted and no trading action is suggested.  The level labels
(小 / 中等 / 偏大 / 很大) are this project's own descriptive bands, shown on
the page as such, not an industry standard or a judgement of the asset.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

# (upper bound, label) pairs; the last band has no upper bound.
VOLATILITY_BANDS = ((15.0, "小"), (30.0, "中等"), (50.0, "偏大"), (math.inf, "很大"))
DRAWDOWN_BANDS = ((5.0, "小"), (15.0, "中等"), (30.0, "偏大"), (math.inf, "很大"))
SHORT_SAMPLE_DAYS = 60

BAND_NOTE = (
    "分級是本系統的描述用級距（年化波動：15% / 30% / 50%；最大回撤：5% / 15% / 30%），"
    "只用來把數字換成口語，不代表好壞或適不適合持有。"
)


def _num(metrics: Mapping[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def band(value: float | None, bands=VOLATILITY_BANDS) -> str | None:
    """Return the label of the band containing ``abs(value)``."""

    if value is None:
        return None
    magnitude = abs(value)
    for upper, label in bands:
        if magnitude < upper:
            return label
    return bands[-1][1]


def band_position(value: float | None, bands=VOLATILITY_BANDS) -> float:
    """0..1 position of ``abs(value)`` on a meter whose segments are equal width."""

    if value is None:
        return 0.0
    magnitude = abs(value)
    lower = 0.0
    for index, (upper, _label) in enumerate(bands):
        if magnitude < upper:
            if math.isinf(upper):
                upper = lower * 1.6  # open-ended last band, drawn to 1.6x its start
            share = min(1.0, (magnitude - lower) / (upper - lower)) if upper > lower else 1.0
            return (index + share) / len(bands)
        lower = upper
    return 1.0


def _date(value: Any) -> str:
    return str(value).replace("-", "/") if value else "未知日期"


def _pct(value: float, digits: int = 1) -> str:
    return f"{abs(value):.{digits}f}%"


def _signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}%"


def _month(value: Any) -> str:
    return str(value).replace("-", "/") if value else "未知月份"


def plain_points(metrics: Mapping[str, Any]) -> list[str]:
    """Short plain-language bullets, one idea each.  Missing numbers say so."""

    points: list[str] = []
    days = _num(metrics, "observations")
    start, end = metrics.get("start_date"), metrics.get("end_date")
    start_close, end_close = _num(metrics, "start_close"), _num(metrics, "end_close")
    period = _num(metrics, "period_return_percent")

    # 1. Overall change, as "100 元 becomes ..."
    if period is None:
        points.append("**整段漲跌**：資料不足，無法計算期間報酬。")
    else:
        direction = "漲了" if period > 0 else "跌了" if period < 0 else "持平，變動"
        span = f"{_date(start)} 到 {_date(end)}" if start and end else "這段期間"
        prices = (
            f"收盤價從 {start_close:,.2f} 變成 {end_close:,.2f}，"
            if start_close is not None and end_close is not None
            else ""
        )
        points.append(
            f"**整段漲跌**：{span}，{prices}{direction} {_pct(period, 2)}。"
            f"換個說法：期初的 100 元，到期末約變成 {100 + period:,.1f} 元。"
        )

    # 2. Day-to-day swings
    daily = _num(metrics, "daily_volatility_percent")
    annual = _num(metrics, "annualized_historical_volatility_percent")
    if annual is None:
        points.append("**平常晃多大**：資料不足，無法計算波動度。")
    else:
        daily_text = f"平均每天上下晃動約 {_pct(daily)}，" if daily is not None else ""
        points.append(
            f"**平常晃多大**：{daily_text}換算成一整年約 {_pct(annual)}，"
            f"在本系統的分級裡屬於「{band(annual)}」。數字越大，代表價格越常大起大落。"
        )

    # 3. Deepest fall from a high
    drawdown = _num(metrics, "max_drawdown_percent")
    if drawdown is None:
        points.append("**最慘的時候**：資料不足，無法計算最大回撤。")
    elif drawdown == 0:
        points.append("**最慘的時候**：這段期間收盤價從沒跌破先前的最高點（最大回撤 0%）。")
    else:
        peak_close = _num(metrics, "drawdown_peak_close")
        trough_close = _num(metrics, "drawdown_trough_close")
        where = ""
        if peak_close is not None and trough_close is not None:
            where = (
                f"從 {_date(metrics.get('drawdown_peak_date'))} 的高點 {peak_close:,.2f}，"
                f"一路跌到 {_date(metrics.get('drawdown_trough_date'))} 的 {trough_close:,.2f}，"
            )
        recovered = metrics.get("recovered_to_peak")
        tail = ""
        if recovered is True:
            tail = "之後有回到那個高點。"
        elif recovered is False:
            tail = "到資料最後一天都還沒回到那個高點。"
        points.append(
            f"**最慘的時候**：{where}最多跌了 {_pct(drawdown)}"
            f"（本系統分級「{band(drawdown, DRAWDOWN_BANDS)}」），{tail}"
            "也就是高點時的 100 元，最低曾剩約 "
            f"{100 + drawdown:,.1f} 元。"
        )

    # 4. Up and down days, biggest single-day moves
    up, down = metrics.get("up_days"), metrics.get("down_days")
    best, worst = _num(metrics, "best_day_return_percent"), _num(metrics, "worst_day_return_percent")
    if isinstance(up, int) and isinstance(down, int) and best is not None and worst is not None:
        flat = metrics.get("flat_days") or 0
        flat_text = f"、{flat} 天持平" if flat else ""
        points.append(
            f"**每天的漲跌**：{up + down + flat} 次日對日變化裡，{up} 天收漲、{down} 天收跌{flat_text}。"
            f"單日漲最多是 {_date(metrics.get('best_day_date'))}（+{_pct(best)}），"
            f"跌最多是 {_date(metrics.get('worst_day_date'))}（-{_pct(worst)}）。"
        )

    # 5. Month by month (only when the data spans at least two months)
    months = metrics.get("months_covered")
    best_month, worst_month = _num(metrics, "best_month_return_percent"), _num(metrics, "worst_month_return_percent")
    if isinstance(months, int) and months >= 2 and best_month is not None and worst_month is not None:
        points.append(
            f"**每個月**：資料涵蓋 {months} 個月，{metrics.get('months_up', 0)} 個月收漲、"
            f"{metrics.get('months_down', 0)} 個月收跌。"
            f"表現最好的是 {_month(metrics.get('best_month'))}（{_signed(best_month)}），"
            f"最差的是 {_month(metrics.get('worst_month'))}（{_signed(worst_month)}）。"
            "第一個月從資料第一天算起。"
        )

    # 6. Days with a big move
    big = metrics.get("big_move_days")
    threshold = _num(metrics, "big_move_threshold_percent")
    return_days = metrics.get("return_days")
    if isinstance(big, int) and threshold is not None and isinstance(return_days, int) and return_days:
        if big == 0:
            points.append(f"**大波動日**：沒有任何一天單日漲跌超過 ±{threshold:g}%。")
        else:
            points.append(
                f"**大波動日**：{return_days} 天裡有 {big} 天單日漲跌超過 ±{threshold:g}%"
                f"（漲 {metrics.get('big_up_days', 0)} 天、跌 {metrics.get('big_down_days', 0)} 天），"
                f"約占 {big / return_days * 100:.0f}%。這個比例越高，代表大起大落越常見。"
            )

    # 7. Unusually heavy trading
    if metrics.get("volume_judged") and isinstance(metrics.get("volume_spike_days"), int):
        count = metrics["volume_spike_days"]
        window, multiple = metrics.get("volume_window_days", 20), metrics.get("volume_multiple", 2)
        if count == 0:
            points.append(f"**爆量日**：沒有哪一天的成交量超過前 {window} 天中位數的 {multiple:g} 倍。")
        else:
            examples = []
            for spike in metrics.get("volume_spikes") or []:
                move = spike.get("return_percent")
                move_text = f"，當天 {_signed(move)}" if move is not None else ""
                examples.append(f"{_date(spike.get('date'))}（約 {spike.get('ratio', 0):.1f} 倍{move_text}）")
            sample = f"，最明顯的是 {'、'.join(examples)}" if examples else ""
            points.append(
                f"**爆量日**：有 {count} 天的成交量超過前 {window} 天中位數的 {multiple:g} 倍{sample}。"
                "爆量只代表那天交易特別多，不代表之後會漲或跌。"
            )

    # 8. Ex-rights / ex-dividend days (raw TWSE prices are not adjusted)
    ex_line = _ex_rights_point(metrics)
    if ex_line:
        points.append(ex_line)

    # 9. How much to trust these numbers
    if days is not None and days < SHORT_SAMPLE_DAYS:
        points.append(
            f"**要注意**：資料只有 {int(days)} 個交易日，樣本很短。"
            "一兩天的大漲大跌就會明顯改變上面的數字，年化波動度尤其容易被放大。"
        )
    points.append("**記得**：以上都是描述過去的資料，不能用來推論之後會漲或跌。")
    return points


def _change(value: float, digits: int = 1) -> str:
    return f"{'漲' if value > 0 else '跌' if value < 0 else '持平'} {_pct(value, digits)}"


def _ex_rights_point(metrics: Mapping[str, Any]) -> str | None:
    checked = metrics.get("ex_rights_checked")
    if checked is None:
        return None
    if checked is False:
        note = metrics.get("ex_rights_note") or "無法取得除權息資料"
        return (
            f"**除權息**：{note}。如果價格沒有還原除權息、而這段期間又有配息，"
            "配息當天的「下跌」有一部分其實是發給股東的錢，報酬和回撤會看起來比實際差。"
        )
    events = metrics.get("ex_rights_events") or []
    if not events:
        return "**除權息**：這段期間沒有除權息，價格不需要還原。"
    details = []
    for event in events:
        value = event.get("value")
        amount = f"每股 {value:,.2f} 元，" if isinstance(value, (int, float)) and event.get("kind") == "息" else ""
        details.append(
            f"{_date(event.get('date'))} {event.get('label', '除權息')}"
            f"（{amount}參考價從 {event['prev_close']:,.2f} 調成 {event['reference_price']:,.2f}，"
            f"{_signed(event['reference_change_percent'])}）"
        )
    line = (
        f"**除權息**：這段期間有 {len(events)} 次：{'；'.join(details)}。"
        "證交所的收盤價沒有把配發出去的錢加回去，所以這幾天的下跌有一部分是發給股東的錢。"
    )
    period, adjusted_period = _num(metrics, "period_return_percent"), _num(metrics, "adjusted_period_return_percent")
    drawdown, adjusted_drawdown = _num(metrics, "max_drawdown_percent"), _num(metrics, "adjusted_max_drawdown_percent")
    if None not in (period, adjusted_period, drawdown, adjusted_drawdown):
        line += (
            f"把它加回去計算（還原權息）後，整段{_change(adjusted_period)}（未還原：{_change(period)}），"
            f"最大回撤 {_pct(adjusted_drawdown)}（未還原：{_pct(drawdown)}）。"
        )
    return line


def plain_plan(question: str) -> str:
    """Offline Planner output: the questions the analysis will answer."""

    return "\n".join(
        (
            f"你問的是：「{question}」",
            "",
            "我會用 5 個簡單問題來回答：",
            "",
            "1. **整段期間是漲還是跌？** 比較第一天和最後一天的收盤價。",
            "2. **平常每天晃多大？** 看每日漲跌的波動度，並換算成一年。",
            "3. **最慘的時候跌多深？** 找出從高點往下跌最多的一段（最大回撤）。",
            "4. **有哪些特別的月份和日子？** 每個月的漲跌、單日漲跌超過 ±3% 的天數、成交量特別大的日子，"
            "以及除權息（配息造成的「帳面下跌」）。",
            "5. **有沒有說過頭？** 交給 Critic 檢查：只描述過去、不猜未來、不給買賣建議。",
        )
    )


def plain_review(metrics: Mapping[str, Any], *, missing: list[str], unsafe: bool) -> str:
    """Offline Critic output: a checklist the reader can follow."""

    if missing:
        return (
            f"檢查結果：缺少 {', '.join(missing)}，這部分的解讀標示為「資料不足」，"
            "請補齊 CSV 後再看。"
        )
    if unsafe:
        return "檢查結果：分析內容出現交易指示，已拒絕採用，改用只描述歷史資料的版本。"

    lines = [
        "檢查結果：可以放心閱讀，但請看清楚範圍。",
        "",
        "- ✅ 所有數字都由 Python 程式從你提供的歷史資料算出，不是 AI 自己估的。",
        "- ✅ 內容只描述過去，沒有預測之後的價格。",
        "- ✅ 沒有出現叫你進場、出場或喊價格目標的指示。",
    ]
    days = _num(metrics, "observations")
    if days is not None and days < SHORT_SAMPLE_DAYS:
        lines.append(f"- ⚠️ 資料只有 {int(days)} 個交易日，結論的代表性有限。")
    lines.append("- ⚠️ 沒有考慮手續費、稅、公司消息或大盤狀況。")
    return "\n".join(lines)


PLAIN_STYLE = (
    "寫作要求：用一般人看得懂的白話繁體中文，短句、條列，每點一個重點；"
    "專有名詞第一次出現時用一句話解釋（例如「最大回撤＝從高點往下跌最多的幅度」）；"
    "可以用「期初 100 元變成多少元」這種比喻；全文不超過 250 字。"
)


__all__ = [
    "BAND_NOTE",
    "DRAWDOWN_BANDS",
    "PLAIN_STYLE",
    "VOLATILITY_BANDS",
    "band",
    "band_position",
    "plain_plan",
    "plain_points",
    "plain_review",
]
