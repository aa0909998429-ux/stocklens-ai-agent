"""Offline-first multi-agent orchestration for historical stock analysis.

The module deliberately keeps language generation separate from numerical
calculation.  Callers pass in metrics already calculated by ``analysis.py``;
the agents only plan, explain and review those historical facts.  An optional
LLM callable can be injected, while deterministic fallbacks keep the workflow
usable in tests and when an API is unavailable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Any, Callable, Mapping


LLMCallable = Callable[[str, str], str]

DISCLAIMER = "本結果僅整理歷史公開資料，用於教學展示，不構成投資建議。"

_PROHIBITED_PATTERNS = (
    r"(?:建議|應該|可以|立即|現在)(?:你)?(?:買進|買入|賣出|加碼|做多|做空)",
    r"(?:值得|推薦|適合|看好|考慮|建議|應該|可以)\s*(?:逢低)?(?:買進|買入|賣出|布局|加碼|減碼)",
    r"逢低\s*(?:布局|買進|買入|加碼)",
    r"未來\s*(?:一定|必定|肯定)\s*(?:會)?(?:上漲|下跌|漲|跌)",
    r"(?:買進|買入|賣出)(?:價|點)",
    r"目標(?:價|區間)",
    r"保證(?:獲利|賺錢|上漲)",
    r"guaranteed?\s+(?:profit|return)",
    r"(?:you\s+should|recommend(?:ed|ation)?\s+to)\s+(?:buy|sell)",
)


@dataclass(frozen=True)
class AgentTrace:
    """One auditable step in the orchestration workflow."""

    step: int
    role: str
    mode: str
    output: str


def _format_percent(value: Any) -> str:
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "資料不足"


def _compact_metrics(metrics: Mapping[str, Any]) -> str:
    """Serialize metrics for an injected model without non-JSON objects."""

    return json.dumps(dict(metrics), ensure_ascii=False, sort_keys=True, default=str)


def _contains_prohibited_advice(text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in _PROHIBITED_PATTERNS)


def _safe_llm_output(
    llm: LLMCallable | None,
    role: str,
    prompt: str,
    fallback: Callable[[], str],
) -> tuple[str, str]:
    """Return a safe model response or a deterministic fallback and its mode."""

    if llm is None:
        return fallback(), "deterministic"

    try:
        output = llm(role, prompt)
    except Exception:  # The UI must remain useful when an external API fails.
        return fallback(), "fallback_error"

    if not isinstance(output, str) or not output.strip():
        return fallback(), "fallback_empty"
    output = output.strip()
    if _contains_prohibited_advice(output):
        return fallback(), "fallback_safety"
    return output, "llm"


def _planner_fallback(symbol: str, question: str) -> str:
    return (
        f"分析對象：{symbol}。使用者關注：{question}。"
        "步驟 1：確認資料期間與筆數；"
        "步驟 2：比較期初、期末與期間報酬；"
        "步驟 3：檢視歷史波動度與最大回撤；"
        "步驟 4：由 Critic 檢查陳述是否超出資料。"
    )


def _analyst_fallback(metrics: Mapping[str, Any]) -> str:
    start = metrics.get("start_date", "未知")
    end = metrics.get("end_date", "未知")
    observations = metrics.get("observations", "未知")
    period_return = _format_percent(metrics.get("period_return_percent"))
    volatility = _format_percent(metrics.get("annualized_historical_volatility_percent"))
    drawdown = _format_percent(metrics.get("max_drawdown_percent"))
    return (
        f"資料涵蓋 {start} 至 {end}，共 {observations} 筆。"
        f"期間歷史報酬為 {period_return}；年化歷史波動度為 {volatility}；"
        f"樣本期間最大回撤為 {drawdown}。上述數值只描述輸入資料。"
    )


def _critic_fallback(metrics: Mapping[str, Any], analyst_output: str) -> str:
    missing = [
        key
        for key in (
            "start_date",
            "end_date",
            "observations",
            "period_return_percent",
            "annualized_historical_volatility_percent",
            "max_drawdown_percent",
        )
        if key not in metrics
    ]
    if missing:
        return f"檢查結果：缺少 {', '.join(missing)}，解讀時應標示資料不足。"
    if _contains_prohibited_advice(analyst_output):
        return "檢查結果：分析含有交易指示，已拒絕採用並改用歷史資料摘要。"
    return "檢查結果：數值欄位齊全，內容限於歷史描述，未提出交易指示。"


def run_stock_agents(
    metrics: Mapping[str, Any],
    *,
    symbol: str = "未指定標的",
    question: str = "請整理這份歷史資料",
    llm: LLMCallable | None = None,
) -> dict[str, Any]:
    """Run Planner, Analyst and Critic and return an auditable result.

    ``llm`` receives ``(role, prompt)``.  It may wrap Gemini or any other text
    model, but this module never reads API keys or performs network requests.
    Every model response is checked for explicit trading directives; unsafe,
    empty or failed responses are replaced with deterministic output.
    """

    if not isinstance(metrics, Mapping):
        raise TypeError("metrics 必須是 mapping")
    clean_symbol = str(symbol).strip() or "未指定標的"
    clean_question = str(question).strip() or "請整理這份歷史資料"
    metrics_json = _compact_metrics(metrics)
    traces: list[AgentTrace] = []

    planner_prompt = (
        "你是 Planner。請規劃如何解讀以下歷史指標，只能描述資料，"
        "不可給出買賣指令、目標價或獲利保證。\n"
        f"標的：{clean_symbol}\n使用者問題：{clean_question}\n指標：{metrics_json}"
    )
    plan, mode = _safe_llm_output(
        llm,
        "planner",
        planner_prompt,
        lambda: _planner_fallback(clean_symbol, clean_question),
    )
    traces.append(AgentTrace(1, "Planner", mode, plan))

    analyst_prompt = (
        "你是 Analyst。依照計畫解釋歷史指標，明確標示期間與限制，"
        "不可預測未來或提出交易指示。\n"
        f"使用者問題：{clean_question}\n計畫：{plan}\n指標：{metrics_json}"
    )
    analysis, mode = _safe_llm_output(
        llm,
        "analyst",
        analyst_prompt,
        lambda: _analyst_fallback(metrics),
    )
    traces.append(AgentTrace(2, "Analyst", mode, analysis))

    critic_prompt = (
        "你是 Critic。檢查分析是否忠於指標、是否把歷史描述誤寫成未來預測，"
        "以及是否含有買賣指令、目標價或獲利保證。\n"
        f"使用者問題：{clean_question}\n指標：{metrics_json}\n待檢查分析：{analysis}"
    )
    critique, mode = _safe_llm_output(
        llm,
        "critic",
        critic_prompt,
        lambda: _critic_fallback(metrics, analysis),
    )
    traces.append(AgentTrace(3, "Critic", mode, critique))

    # The final report is deterministic so externally generated prose cannot
    # bypass the safety boundary during synthesis.
    final_report = "\n\n".join(
        (
            f"### {clean_symbol} 歷史資料摘要",
            _analyst_fallback(metrics),
            f"**品質檢查**：{critique}",
            DISCLAIMER,
        )
    )

    return {
        "symbol": clean_symbol,
        "question": clean_question,
        "plan": plan,
        "analysis": analysis,
        "critique": critique,
        "final_report": final_report,
        "trace": [asdict(trace) for trace in traces],
        "used_llm": any(trace.mode == "llm" for trace in traces),
    }


def run_multi_agent_analysis(
    question: str,
    metrics: Mapping[str, Any],
    source: str,
    llm: LLMCallable | None = None,
) -> dict[str, Any]:
    """UI-friendly wrapper with question/source metadata and JSON-safe trace.

    The current deterministic workflow answers by summarizing every supported
    historical metric.  ``question`` is retained for display and audit rather
    than executed as an instruction, preventing user text from weakening the
    safety rules encoded in the agent prompts.
    """

    clean_question = str(question).strip() or "請整理這份歷史資料"
    clean_source = str(source).strip() or "未指定資料來源"
    result = run_stock_agents(
        metrics,
        symbol=clean_source,
        question=clean_question,
        llm=llm,
    )
    return {
        "question": clean_question,
        "source": clean_source,
        **result,
    }
