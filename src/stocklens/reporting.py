"""Traditional-Chinese reports and investment-advice guardrails.

The module deliberately describes historical observations only.  It accepts
plain Python mappings so the deterministic analysis layer and an optional LLM
agent layer can both use it without taking a dependency on either one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re
from typing import Any


DISCLAIMER = "僅供歷史資料分析與教學展示，不構成投資建議。"
REMOVED_ADVICE = "此段含有具體交易指示或報酬承諾，已移除；請僅檢視歷史統計，不據此進行交易決策。"

_REQUIRED_METRICS = (
    "start_date",
    "end_date",
    "observations",
    "start_close",
    "end_close",
    "period_return_percent",
    "daily_volatility_percent",
    "annualized_historical_volatility_percent",
    "max_drawdown_percent",
)

# Match explicit calls to trade, target prices, or promises.  The expressions
# intentionally require advice-like wording and do not reject neutral phrases
# such as 「買賣資料」 or a historical metric named "return".
_ADVICE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:建議|應該|現在|立刻|務必|可以)\s*(?:買進|買入|賣出|加碼|減碼|做多|放空)",
        r"(?:值得|推薦|適合|看好|考慮|建議|應該|可以)\s*(?:逢低)?(?:買進|買入|賣出|布局|加碼|減碼)",
        r"逢低\s*(?:布局|買進|買入|加碼)",
        r"未來\s*(?:一定|必定|肯定)\s*(?:會)?(?:上漲|下跌|漲|跌)",
        r"(?:買進|買入|賣出|加碼|減碼|做多|放空)\s*(?:這檔|該檔|股票|標的|\d)",
        r"(?:目標價|目標區間|停損價|停利價)\s*(?:為|是|：|:)?\s*\d",
        r"(?:保證|一定|必定|穩定?)\s*(?:獲利|賺錢|上漲|翻倍)",
        r"(?:零風險|穩賺不賠|躺著賺)",
        r"\b(?:strong\s+)?(?:buy|sell)\s+(?:now|this|the\s+stock|shares?)\b",
        r"\btarget\s+price\s*(?:is|:|=)?\s*[$€£¥]?\d",
        r"\bguaranteed?\s+(?:profit|return|gain)s?\b",
    )
)


def contains_investment_advice(text: str) -> bool:
    """Return whether *text* contains a prohibited trading conclusion."""

    if not isinstance(text, str):
        raise TypeError("text 必須是字串")
    return any(pattern.search(text) for pattern in _ADVICE_PATTERNS)


def apply_investment_guardrail(text: str) -> str:
    """Replace advice-like lines while retaining neutral historical content.

    Processing by line keeps safe evidence from a multi-agent response visible
    while preventing a concrete trade instruction from reaching the report.
    """

    if not isinstance(text, str):
        raise TypeError("text 必須是字串")

    guarded_lines: list[str] = []
    removed_previous = False
    for line in text.splitlines():
        if contains_investment_advice(line):
            if not removed_previous:
                guarded_lines.append(REMOVED_ADVICE)
            removed_previous = True
        else:
            guarded_lines.append(line)
            removed_previous = False
    return "\n".join(guarded_lines).strip()


def _number(metrics: Mapping[str, Any], key: str) -> float:
    value = metrics[key]
    if isinstance(value, bool):
        raise ValueError(f"指標 {key} 必須是有限數值")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"指標 {key} 必須是有限數值") from exc
    if not math.isfinite(number):
        raise ValueError(f"指標 {key} 必須是有限數值")
    return number


def _validate_metrics(metrics: Mapping[str, Any]) -> None:
    missing = [key for key in _REQUIRED_METRICS if key not in metrics]
    if missing:
        raise ValueError(f"缺少報告指標：{', '.join(missing)}")
    observations = _number(metrics, "observations")
    if observations < 2 or not observations.is_integer():
        raise ValueError("observations 必須是至少 2 的整數")
    for key in _REQUIRED_METRICS[3:]:
        _number(metrics, key)


def _normalize_agent_outputs(
    agent_outputs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> list[tuple[str, str]]:
    if agent_outputs is None:
        return []
    if isinstance(agent_outputs, Mapping):
        items = agent_outputs.items()
    elif isinstance(agent_outputs, Sequence) and not isinstance(agent_outputs, (str, bytes)):
        normalized: list[tuple[str, str]] = []
        for index, item in enumerate(agent_outputs, start=1):
            if not isinstance(item, Mapping):
                raise TypeError("agent_outputs 序列中的項目必須是 mapping")
            name = str(item.get("agent") or item.get("role") or f"Agent {index}")
            content = item.get("content", item.get("output", item.get("result", "")))
            normalized.append((name, str(content)))
        return normalized
    else:
        raise TypeError("agent_outputs 必須是 mapping、mapping 序列或 None")
    return [(str(name), str(content)) for name, content in items]


def build_historical_report(
    metrics: Mapping[str, Any],
    *,
    data_source: str,
    agent_outputs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    limitations: Sequence[str] | None = None,
    plain_points: Sequence[str] | None = None,
    comparison_points: Sequence[str] | None = None,
) -> str:
    """Build a structured Markdown report from metrics and agent observations.

    ``plain_points`` (optional) are plain-language bullets shown first, under
    「白話重點」; like agent text they pass through the guardrail.

    All agent text is passed through :func:`apply_investment_guardrail`.
    ``data_source`` and the observed period are always shown so screenshots do
    not accidentally present historical calculations as live market data.
    """

    if not isinstance(metrics, Mapping):
        raise TypeError("metrics 必須是 mapping")
    _validate_metrics(metrics)
    if not isinstance(data_source, str) or not data_source.strip():
        raise ValueError("data_source 不可為空")
    if limitations is not None and (
        isinstance(limitations, (str, bytes))
        or not isinstance(limitations, Sequence)
    ):
        raise TypeError("limitations 必須是字串序列或 None")

    source = apply_investment_guardrail(data_source.strip()) or "未提供"
    lines = [
        "# StockLens 歷史資料分析報告",
        "",
        f"> **重要聲明：{DISCLAIMER}**",
        "",
    ]
    if plain_points:
        lines.extend(["## 白話重點", ""])
        for point in plain_points:
            safe_point = apply_investment_guardrail(str(point).strip())
            if safe_point:
                lines.append(f"- {safe_point}")
        lines.append("")
    lines += [
        "## 資料範圍",
        "",
        f"- 資料來源：{source}",
        f"- 觀察期間：{metrics['start_date']} 至 {metrics['end_date']}",
        f"- 有效交易日：{int(_number(metrics, 'observations'))} 筆",
        "",
        "## 歷史統計",
        "",
        f"- 期初／期末收盤價：{_number(metrics, 'start_close'):.2f}／{_number(metrics, 'end_close'):.2f}",
        f"- 期間報酬率：{_number(metrics, 'period_return_percent'):.2f}%",
        f"- 日報酬波動度：{_number(metrics, 'daily_volatility_percent'):.2f}%",
        f"- 年化歷史波動度：{_number(metrics, 'annualized_historical_volatility_percent'):.2f}%",
        f"- 最大歷史回撤：{_number(metrics, 'max_drawdown_percent'):.2f}%",
    ]

    if comparison_points:
        lines.extend(["", "## 多檔比較", ""])
        for point in comparison_points:
            safe_point = apply_investment_guardrail(str(point).strip())
            if safe_point:
                lines.append(f"- {safe_point}")

    normalized_outputs = _normalize_agent_outputs(agent_outputs)
    if normalized_outputs:
        lines.extend(["", "## 多 Agent 觀察"])
        for name, content in normalized_outputs:
            safe_name = apply_investment_guardrail(name.strip()) or "未命名 Agent"
            safe_content = apply_investment_guardrail(content.strip()) or "未提供觀察內容。"
            lines.extend(["", f"### {safe_name}", "", safe_content])

    default_limitations = [
        "結果只反映輸入資料期間，不代表未來表現。",
        "未納入交易成本、稅費、流動性、公司基本面與即時新聞。",
        "年化歷史波動度採 252 個交易日換算，僅為描述性統計。",
    ]
    limitation_items = default_limitations if limitations is None else list(limitations)
    lines.extend(["", "## 限制"])
    if limitation_items:
        for item in limitation_items:
            safe_item = apply_investment_guardrail(str(item).strip()) or "未提供"
            lines.append(f"- {safe_item}")
    else:
        lines.append("- 未另外提供限制；仍應以重要聲明為準。")

    lines.extend(["", f"**{DISCLAIMER}**"])
    return "\n".join(lines)


__all__ = [
    "DISCLAIMER",
    "REMOVED_ADVICE",
    "apply_investment_guardrail",
    "build_historical_report",
    "contains_investment_advice",
]
