"""StockLens multi-agent Gradio application.

Page structure (scroll order):
    01 Hero            assets/templates/hero.html
    02 Workflow        assets/templates/workflow.html (pinned, scroll-driven)
    03 Workspace       Gradio inputs + live pipeline status
    04 Results         KPI tiles + Plotly chart
    05 Agent reports   one tab per agent, final report, trace, limitations
    06 Footer          assets/templates/footer.html

Styling lives in assets/styles.css and motion in assets/animations.js; this
file only wires Gradio components to the analysis back end.
"""

from __future__ import annotations

import inspect
import json
import os
import queue
import re
import sys
import threading
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import gradio as gr

# New free Hugging Face Spaces may be provisioned on ZeroGPU.  The platform
# requires at least one declared GPU function before it starts the container,
# even though StockLens itself is CPU-only.  This unused compatibility probe
# lets the same app boot there without making local installs depend on spaces.
try:  # pragma: no cover - available only in the Hugging Face runtime
    import spaces

    @spaces.GPU
    def _zero_gpu_compatibility_probe() -> str:
        return "StockLens does not require GPU acceleration."
except ImportError:  # Local and Colab execution remain CPU-only.
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from stocklens.agents import run_multi_agent_analysis
from stocklens.analysis import (
    add_moving_averages,
    calculate_metrics,
    describe_patterns,
    describe_price_path,
    monthly_returns,
    price_path_series,
    volume_spikes,
)
from stocklens.data_sources import DataSourceError, load_csv_data
from stocklens.gemini import GeminiConfigurationError, create_gemini_llm
from stocklens.compare import MAX_SERIES, compare_series, comparison_points
from stocklens.ex_rights import describe_ex_rights, iter_ex_rights, symbol_from_filename
from stocklens.followup import (
    MAX_QUESTION_CHARS,
    FollowupAnswer,
    answer_followup,
    build_context,
    format_answer,
)
from stocklens.periods import PERIOD_ALL, PERIOD_CHOICES, PERIOD_CUSTOM, select_period
from stocklens.plain_language import plain_points
from stocklens.report_export import build_report_html, write_report_file
from stocklens.reporting import build_historical_report
from stocklens.twse_history import (
    MAX_MONTHS,
    FetchProgress,
    iter_twse_history,
    months_covering,
    normalize_symbol,
)
from stocklens.ui import (
    AGENT_MODE_LABELS,
    StageState,
    build_compare_chart,
    build_distribution_chart,
    build_monthly_chart,
    build_price_chart,
    build_risk_chart,
    page_head,
    read_asset,
    scope_css,
    render_compare_card,
    render_kpis,
    render_pipeline,
    render_plain_card,
    render_template,
    section_heading,
)

SAMPLE_CSV = ROOT / "sample_data" / "demo_stock.csv"

LIMITATIONS = [
    "輸入檔案可能是延遲、節錄或合成資料，請以畫面標示期間為準。",
    "AI 只解讀 Python 工具算出的歷史指標，重要數值以工具結果為準。",
    "未納入交易成本、稅費、流動性、公司基本面與即時新聞。",
    "價格為未還原除權息的成交價；除權息的影響與還原後數字另列在「白話重點」。",
]

EMPTY_AGENT_TEXT = "_尚未執行分析。完成後，這裡會顯示此 Agent 的實際輸出。_"

LIMITS_MARKDOWN = (
    "### 系統限制\n\n"
    + "\n".join(f"- {item}" for item in LIMITATIONS)
    + "\n- 年化歷史波動度採 252 個交易日換算，僅為描述性統計。\n\n"
    "### 執行模式\n\n"
    "- **離線規則**：未啟用 Gemini 時，三個 Agent 以可重現的規則產生文字，結果固定、可測試。\n"
    "- **Gemini 選用**：勾選後由 Gemini 撰寫 Agent 文字；呼叫失敗、回應為空或含交易指示時，"
    "該步驟自動改用離線規則，並記錄在執行紀錄中。\n"
    "- 數值一律由 Python 工具計算，最終報告由程式組裝，不讓模型改寫數字。\n\n"
    "### 免責聲明\n\n"
    "**本系統僅供課程展示、歷史資料分析與學習使用，不構成投資建議或獲利保證。"
    "畫面上的數值只描述使用者提供的歷史資料，不是即時行情。**"
)


def _draw_chart(data, ex_rights=None):
    """Price, MA5, MA20 and volume chart with heavy-volume and ex-rights days marked."""

    return build_price_chart(
        add_moving_averages(data, windows=(5, 20)), volume_spikes(data), ex_rights
    )


NO_SYMBOL_NOTE = (
    "這份 CSV 沒有標示股票代號，無法自動檢查除權息"
    "（改用「輸入證交所代號」，或上傳檔名為 STOCK_DAY_代號_年月.csv 的證交所下載檔即可自動檢查）"
)


def _optional_gemini(use_gemini: bool):
    if not use_gemini:
        return None, "離線規則模式（未啟用 Gemini）"
    try:
        prompt_to_text = create_gemini_llm()
    except GeminiConfigurationError as exc:
        return None, f"Gemini 未啟用，已自動改用離線規則：{exc}"

    def role_llm(role: str, prompt: str) -> str:
        return prompt_to_text(f"目前角色：{role}\n\n{prompt}")

    return role_llm, "Gemini 模式；個別呼叫失敗時會自動改用離線規則"


def _run_agents_with_progress(question, metrics, source, llm) -> Iterator[tuple[str, Any]]:
    """Run the agents and yield ``("role", name)`` as each one really starts.

    With Gemini, each agent is a network call, so the workflow runs in a
    worker thread and the wrapped LLM callable reports which role it is
    serving.  Offline rules finish in milliseconds and need no thread.
    The final item is always ``("done", result)``.
    """

    if llm is None:
        yield "done", run_multi_agent_analysis(
            question=question, metrics=metrics, source=source, llm=None
        )
        return

    events: queue.Queue[str] = queue.Queue()
    outcome: dict[str, Any] = {}

    def tracked_llm(role: str, prompt: str) -> str:
        events.put(role)
        return llm(role, prompt)

    def worker() -> None:
        try:
            outcome["result"] = run_multi_agent_analysis(
                question=question, metrics=metrics, source=source, llm=tracked_llm
            )
        except Exception as exc:  # surfaced to the UI below
            outcome["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while thread.is_alive() or not events.empty():
        try:
            yield "role", events.get(timeout=0.2)
        except queue.Empty:
            continue
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    yield "done", outcome["result"]


def _no_change():
    return gr.update()


SOURCE_CSV = "上傳 CSV"
SOURCE_TWSE = "輸入證交所代號"


def _parse_compare_symbols(text: str | None) -> list[str]:
    """``"0050, 006208"`` -> ``["0050", "006208"]`` (deduplicated, at most two)."""

    symbols: list[str] = []
    for part in re.split(r"[\s,，、;；]+", text or ""):
        if part and (code := normalize_symbol(part)) not in symbols:
            symbols.append(code)
    if len(symbols) > MAX_SERIES - 1:
        raise ValueError(f"比較對象最多 {MAX_SERIES - 1} 檔")
    return symbols


def _month_choices(today: date | None = None, count: int = 36) -> list[str]:
    """The last ``count`` months, newest first, as ``YYYY-MM``."""

    current = (today or date.today()).replace(day=1)
    months = []
    year, month = current.year, current.month
    for _ in range(count):
        months.append(f"{year:04d}-{month:02d}")
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    return months


def _fetch_progress_text(item: FetchProgress) -> str:
    where = "讀取快取" if item.cached else "向證交所下載"
    return f"{where} {item.symbol} {item.month}（{item.index}/{item.total}）…"


def analyze(
    source_mode: str,
    file_path: str | None,
    symbol: str,
    start_month: str,
    end_month: str,
    compare_text: str,
    question: str,
    use_gemini: bool,
    period: str = PERIOD_ALL,
    period_start: str = "",
    period_end: str = "",
):
    """Load data (CSV or TWSE), run the tools plus Planner, Analyst and Critic.

    A generator: each ``yield`` reflects work that has actually finished, so
    the pipeline panel never shows a stage as done before it is.
    Output order: pipeline, kpis, chart, plan, analysis, critique, report,
    trace, status, plain card, risk chart, compare card, compare chart,
    report download, monthly chart, distribution chart, follow-up context
    (state), follow-up chat.
    """

    keep = _no_change
    states: dict[str, StageState] = {}

    def frame(headline, **outputs):
        return (
            render_pipeline(states, headline),
            outputs.get("kpis", keep()),
            outputs.get("chart", keep()),
            outputs.get("plan", keep()),
            outputs.get("analysis", keep()),
            outputs.get("critique", keep()),
            outputs.get("report", keep()),
            outputs.get("trace", keep()),
            outputs.get("status", keep()),
            outputs.get("plain", keep()),
            outputs.get("risk", keep()),
            outputs.get("compare", keep()),
            outputs.get("compare_chart", keep()),
            outputs.get("download", keep()),
            outputs.get("monthly", keep()),
            outputs.get("distribution", keep()),
            outputs.get("followup", keep()),
            outputs.get("chat", keep()),
        )

    use_twse = source_mode == SOURCE_TWSE
    if use_twse and not str(symbol or "").strip():
        raise gr.Error("請輸入證交所代號，例如 00894、2330、0050。")
    if not use_twse and not file_path:
        raise gr.Error("請先上傳 CSV 檔案，或按「載入範例資料」。")
    try:
        compare_symbols = _parse_compare_symbols(compare_text)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    cache_dir = ROOT / ".cache"

    # Stage 1: Python Tool ---------------------------------------------------
    states["tool"] = StageState("active", "正在讀取資料…")
    # A new run clears the previous download and follow-up conversation, so
    # nothing from an old analysis is offered or answered.
    yield frame(
        "Python Tool 正在讀取資料",
        download=gr.update(value=None, interactive=False),
        followup=None,
        chat=[],
    )
    try:
        if use_twse:
            loaded = None
            for item in iter_twse_history(symbol, start_month, end_month, cache_dir=cache_dir):
                if isinstance(item, FetchProgress):
                    states["tool"] = StageState("active", _fetch_progress_text(item))
                    yield frame("Python Tool 正在下載歷史資料")
                else:
                    loaded = item
            label = f"{loaded.symbol} {loaded.name}" if loaded.name else loaded.symbol
            first_day = loaded.data["Date"].iloc[0].date().isoformat()
            last_day = loaded.data["Date"].iloc[-1].date().isoformat()
            source_name = f"證交所個股日成交資訊：{label}（{first_day}～{last_day}）"
            loader_name = "fetch_twse_history"
        else:
            loaded = load_csv_data(file_path, cache_dir=cache_dir)
            label = Path(file_path).stem
            source_name = f"CSV：{Path(file_path).name}"
            loader_name = "load_csv_data"
        selection = select_period(loaded.data, period, period_start, period_end)
        data = selection.data
        if selection.label:
            source_name = f"{source_name}；分析期間：{selection.label}"
        states["tool"] = StageState("active", f"{len(data)} 筆資料已讀取，正在計算指標…")
        yield frame("Python Tool 正在計算指標")
        metrics = calculate_metrics(data)
        # Extra descriptive facts (up/down days, peak and trough, months,
        # big-move and heavy-volume days) for the plain-language explanations;
        # the headline metrics stay unchanged.
        path_facts = describe_price_path(data)
        pattern_facts = describe_patterns(data)
        facts = {**metrics, **path_facts, **pattern_facts}
        path = price_path_series(data)
        figure = _draw_chart(data)
        risk_figure = build_risk_chart(path)
        monthly_figure = build_monthly_chart(monthly_returns(data))
        distribution_figure = build_distribution_chart(path, facts["big_move_threshold_percent"])
    except (DataSourceError, ValueError) as exc:
        states["tool"] = StageState("error", str(exc))
        yield frame("資料讀取或驗證失敗，請檢查輸入")
        raise gr.Error(str(exc)) from exc

    # Ex-rights / ex-dividend days: TWSE prices are not adjusted, so the payout
    # shows up as a fall.  Look the days up (one cached request per month for
    # all securities); a failure is explained in the plain-language card and
    # never stops the analysis.
    ex_symbol = loaded.symbol if use_twse else symbol_from_filename(file_path)
    ex_trace: dict = {"type": "tool", "name": "fetch_ex_rights", "arguments": {"symbol": ex_symbol}}
    main_events = None  # the main series' ex-rights events, once known
    if ex_symbol is None:
        facts.update(ex_rights_checked=False, ex_rights_note=NO_SYMBOL_NOTE)
        ex_trace["result"] = {"skipped": "unknown symbol"}
    else:
        try:
            events = []
            for item in iter_ex_rights(
                [ex_symbol], data["Date"].iloc[0].date(), data["Date"].iloc[-1].date(), cache_dir=cache_dir
            ):
                if isinstance(item, FetchProgress):
                    states["tool"] = StageState("active", _fetch_progress_text(item))
                    yield frame("Python Tool 正在讀取除權息資料")
                else:
                    events = item.get(ex_symbol, [])
            ex_facts = describe_ex_rights(data, events)
            main_events = events
            facts.update(ex_facts)
            ex_trace["result"] = ex_facts
            if ex_facts["ex_rights_events"]:
                figure = _draw_chart(data, ex_facts["ex_rights_events"])
        except (DataSourceError, ValueError) as exc:
            facts.update(ex_rights_checked=False, ex_rights_note=f"除權息資料無法取得：{exc}")
            ex_trace["error"] = str(exc)

    # Comparison: a failure here is reported in the comparison card and does
    # not stop the main analysis.
    comparison = None
    compare_message = None
    if compare_symbols:
        try:
            series = {label: data}
            codes = {label: ex_symbol}
            first_month, last_month = months_covering(
                data["Date"].iloc[0].date(), data["Date"].iloc[-1].date()
            )
            for code in compare_symbols:
                if use_twse and code == loaded.symbol:
                    continue
                result = None
                for item in iter_twse_history(code, first_month, last_month, cache_dir=cache_dir):
                    if isinstance(item, FetchProgress):
                        states["tool"] = StageState("active", "比較資料：" + _fetch_progress_text(item))
                        yield frame("Python Tool 正在下載比較資料")
                    else:
                        result = item
                compare_label = f"{result.symbol} {result.name}" if result.name else result.symbol
                series[compare_label] = result.data
                codes[compare_label] = result.symbol
            if len(series) >= 2:
                # Compare on dividend-adjusted prices when every series' ex-rights
                # days are known; otherwise compare raw prices and say why.
                ex_map, adjust_note = None, None
                if main_events is None:
                    adjust_note = (
                        "主要資料的除權息資料無法取得" if ex_symbol else "主要資料沒有股票代號，無法查除權息"
                    )
                else:
                    try:
                        found: dict = {}
                        others = [code for name, code in codes.items() if name != label]
                        for item in iter_ex_rights(
                            others, data["Date"].iloc[0].date(), data["Date"].iloc[-1].date(), cache_dir=cache_dir
                        ):
                            if isinstance(item, FetchProgress):
                                states["tool"] = StageState("active", "比較資料：" + _fetch_progress_text(item))
                                yield frame("Python Tool 正在讀取比較對象的除權息資料")
                            else:
                                found = item
                        ex_map = {
                            name: main_events if name == label else found.get(code, [])
                            for name, code in codes.items()
                        }
                    except (DataSourceError, ValueError) as exc:
                        adjust_note = f"比較對象的除權息資料無法取得（{exc}）"
                comparison = compare_series(series, ex_map, adjust_note=adjust_note)
                facts["comparison_adjusted_for_ex_rights"] = comparison.adjusted
                facts["comparison"] = [
                    {
                        "label": name,
                        **comparison.metrics[name],
                        **(
                            {"unadjusted_period_return_percent": comparison.raw_metrics[name]["period_return_percent"]}
                            if comparison.adjusted
                            else {}
                        ),
                    }
                    for name in comparison.labels
                ]
        except (DataSourceError, ValueError) as exc:
            compare_message = f"比較資料無法取得：{exc}（主要分析不受影響）"

    compare_note = f"，比較 {len(comparison.labels)} 檔" if comparison else ""
    states["tool"] = StageState("done", f"{len(data)} 筆資料通過驗證，指標已計算{compare_note}")
    llm, model_status = _optional_gemini(bool(use_gemini))

    # Stage 2-4: agents -------------------------------------------------------
    if llm is None:
        for key in ("planner", "analyst", "critic"):
            states[key] = StageState("active", "離線規則依序執行中…")
        headline = "Planner → Analyst → Critic 依序執行中（離線規則）"
    else:
        states["planner"] = StageState("active", "等待 Gemini 回應…")
        headline = "Planner 正在建立分析計畫"
    yield frame(
        headline,
        kpis=render_kpis(metrics, data["Close"].tolist()),
        chart=figure,
        plain=render_plain_card(facts),
        risk=risk_figure,
        compare=render_compare_card(comparison, compare_message),
        compare_chart=build_compare_chart(comparison) if comparison else None,
        monthly=monthly_figure,
        distribution=distribution_figure,
    )

    order = ["planner", "analyst", "critic"]
    role_headlines = {
        "planner": "Planner 正在建立分析計畫",
        "analyst": "Analyst 正在解讀數據",
        "critic": "Critic 正在檢查結論",
    }
    agent_result = None
    for kind, payload in _run_agents_with_progress(question, facts, source_name, llm):
        if kind == "role" and payload in order:
            position = order.index(payload)
            for earlier in order[:position]:
                states[earlier] = StageState("done", "已回應")
            states[payload] = StageState("active", "等待 Gemini 回應…")
            yield frame(role_headlines[payload])
        elif kind == "done":
            agent_result = payload

    modes = {item["role"].lower(): item["mode"] for item in agent_result["trace"]}
    for key in order:
        states[key] = StageState("done", AGENT_MODE_LABELS.get(modes.get(key, ""), "完成"))

    # Stage 5: report ---------------------------------------------------------
    states["report"] = StageState("active", "組裝報告中…")
    # Offline, the Analyst text *is* the plain-language summary shown first in
    # the report, so it is not repeated under the agent observations.
    analyst_text = (
        "（離線規則模式：Analyst 的輸出即上方「白話重點」。）"
        if modes.get("analyst") == "deterministic"
        else agent_result["analysis"]
    )
    report = build_historical_report(
        metrics,
        data_source=source_name,
        agent_outputs={
            "Planner（規劃）": agent_result["plan"],
            "Analyst（分析）": analyst_text,
            "Critic（檢查）": agent_result["critique"],
        },
        limitations=LIMITATIONS,
        plain_points=plain_points(facts),
        comparison_points=comparison_points(comparison) if comparison else None,
    )

    load_result = {"rows": len(data), "source": loaded.source, "from_cache": loaded.from_cache}
    if use_twse:
        load_result.update(symbol=loaded.symbol, name=loaded.name, months=[start_month, end_month])
    tool_trace = [
        {
            "step": 1,
            "type": "tool",
            "name": loader_name,
            "result": load_result,
        },
        *(
            [
                {
                    "type": "tool",
                    "name": "select_period",
                    "arguments": {"period": period, "start": period_start, "end": period_end},
                    "result": {
                        "label": selection.label,
                        "rows_before": selection.rows_before,
                        "rows_after": selection.rows_after,
                    },
                }
            ]
            if selection.label
            else []
        ),
        {
            "step": 2,
            "type": "tool",
            "name": "calculate_metrics",
            "result": metrics,
        },
        {
            "step": 3,
            "type": "tool",
            "name": "add_moving_averages",
            "arguments": {"windows": [5, 20]},
        },
        {
            "step": 4,
            "type": "tool",
            "name": "describe_price_path",
            "result": path_facts,
        },
        {
            "type": "tool",
            "name": "describe_patterns",
            "result": pattern_facts,
        },
        ex_trace,
        *(
            [
                {
                    "step": 5,
                    "type": "tool",
                    "name": "compare_series",
                    "result": {
                        "shared_days": comparison.shared_days,
                        "adjusted_for_ex_rights": comparison.adjusted,
                        "ex_rights_counts": comparison.ex_rights_counts,
                        "adjust_note": comparison.adjust_note,
                        "metrics": comparison.metrics,
                        "unadjusted_metrics": comparison.raw_metrics,
                    },
                }
            ]
            if comparison
            else []
        ),
        *[{"type": "agent", **item} for item in agent_result["trace"]],
    ]
    # Number the tool steps in the order they ran (some steps are optional).
    step = 0
    for item in tool_trace:
        if item["type"] == "tool":
            step += 1
            item["step"] = step
    trace_json = json.loads(json.dumps(tool_trace, ensure_ascii=False, default=str))

    # Downloadable HTML report: same content as the page, charts included.
    figures = [
        ("價格走勢", "收盤價、5 日 / 20 日均線與成交量。", figure),
        ("漲跌與回落", "上：每天漲跌多少；下：距離之前最高點跌了多少。", risk_figure),
        ("每個月的漲跌", "每格是一個月的漲跌幅；＊ 表示從資料第一天算起。", monthly_figure),
        ("單日漲跌分布", "每根長條是落在該漲跌範圍的天數；超過 ±3% 的天數另外標色。", distribution_figure),
    ]
    if comparison:
        figures.append(
            (
                "多檔比較",
                "每檔都從共同第一天的 100 元開始"
                + ("；實線已還原權息，虛線是未還原的原始價格。" if comparison.adjusted else "（未還原權息）。"),
                build_compare_chart(comparison),
            )
        )
    try:
        html = build_report_html(
            title=f"StockLens 分析報告｜{label}",
            report_markdown=report,
            figures=figures,
            agent_outputs=[
                ("Planner 規劃", agent_result["plan"]),
                ("Analyst 分析", agent_result["analysis"]),
                ("Critic 檢查", agent_result["critique"]),
            ],
            trace=trace_json,
        )
        report_path = write_report_file(
            html, f"StockLens_{label}_{metrics['start_date']}_{metrics['end_date']}"
        )
        download = gr.update(value=str(report_path), interactive=True)
    except Exception as exc:  # the on-page report is still complete
        download = gr.update(value=None, interactive=False)
        trace_json.append({"type": "tool", "name": "build_report_html", "error": str(exc)})
    followup_context = build_context(
        facts,
        source=source_name,
        points=plain_points(facts),
        comparison=comparison_points(comparison) if comparison else None,
    )
    status = (
        f"**執行模式：** {model_status}  \n"
        f"**使用 LLM 的 Agent：** {'是' if agent_result['used_llm'] else '否'}  \n"
        f"**使用者問題：** {agent_result['question']}"
    )
    states["report"] = StageState("done", "報告與執行紀錄已產生")
    yield frame(
        "報告產生完成：到上方「成果」「報告」頁，或按下方按鈕查看",
        plan=agent_result["plan"],
        analysis=agent_result["analysis"],
        critique=agent_result["critique"],
        report=report,
        trace=trace_json,
        status=status,
        download=download,
        followup=followup_context,
    )


FOLLOWUP_SUGGESTIONS = (
    "最大回撤是什麼意思？",
    "哪個月表現最差？",
    "除權息對結果影響多大？",
    "為什麼會跌這麼多？",
)


def _followup_llm(use_gemini: bool):
    """Prompt-to-text callable for follow-ups, or ``None`` with a reason."""

    if not use_gemini:
        return None, None
    try:
        return create_gemini_llm(), None
    except GeminiConfigurationError as exc:
        return None, str(exc)


FOLLOWUP_BUTTONS = 1 + len(FOLLOWUP_SUGGESTIONS)  # 「送出」 plus the suggestion chips


def _followup_frame(history, box, interactive: bool):
    """``(chat, question box, send button, *chips)`` for the follow-up outputs."""

    lock = gr.update(interactive=interactive)
    return (history, gr.update(interactive=interactive, **box), *([lock] * FOLLOWUP_BUTTONS))


def ask_followup(question: str, history: list | None, context: dict | None, use_gemini: bool):
    """Answer one follow-up about the finished analysis (a generator).

    First yields the question with a placeholder reply and locks the input
    (so a second question cannot overwrite the conversation while the first
    is answered), then the real answer with the input unlocked.  Answers
    only use ``context``, the snapshot the last analysis left in the page.
    """

    history = list(history or [])
    question = str(question or "").strip()
    try:
        if not question:
            raise ValueError("請輸入想追問的問題")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"問題太長了，請縮短到 {MAX_QUESTION_CHARS} 字以內")
    except ValueError as exc:
        gr.Warning(str(exc))
        yield _followup_frame(history, {}, True)  # keep the typed text to edit
        return
    pending = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "_整理中…_"},
    ]
    yield _followup_frame(list(pending), {"value": ""}, False)
    llm, config_error = _followup_llm(bool(use_gemini))
    answer = answer_followup(question, context, history=history, llm=llm)
    if config_error and answer.mode == "deterministic" and context:
        answer = FollowupAnswer(answer.text, "fallback_config")
    pending[-1] = {"role": "assistant", "content": format_answer(answer)}
    # The box's text is left alone: whatever was typed meanwhile stays.
    yield _followup_frame(pending, {}, True)


def _ask_suggestion(text: str):
    """Handler for a suggested-question button: asks ``text`` directly."""

    def handler(history, context, use_gemini):
        yield from ask_followup(text, history, context, use_gemini)

    return handler


def analyze_csv(file_path: str | None, question: str, use_gemini: bool):
    """CSV-only entry point (kept for tests and scripts)."""

    yield from analyze(SOURCE_CSV, file_path, "", "", "", "", question, use_gemini)


# --------------------------------------------------------------------------- #
# Theme: dark in both Gradio colour modes, so the page never flashes light.
# --------------------------------------------------------------------------- #


def _build_theme() -> gr.themes.Base:
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        font=[
            gr.themes.GoogleFont("Inter"),
            "Noto Sans TC",
            "PingFang TC",
            "Microsoft JhengHei",
            "system-ui",
            "sans-serif",
        ],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "Consolas", "monospace"],
    )
    values = {
        "body_background_fill": "#05070d",
        "body_text_color": "#e6ecf5",
        "body_text_color_subdued": "#93a0b5",
        "background_fill_primary": "#0b111d",
        "background_fill_secondary": "#0e1524",
        "border_color_primary": "rgba(148, 163, 184, 0.16)",
        "block_background_fill": "#0b111d",
        "block_border_color": "rgba(148, 163, 184, 0.14)",
        "block_label_background_fill": "transparent",
        "block_label_text_color": "#b8c4d6",
        "block_title_text_color": "#b8c4d6",
        "block_info_text_color": "#93a0b5",
        "input_background_fill": "#070b14",
        "input_border_color": "rgba(148, 163, 184, 0.22)",
        "input_border_color_focus": "#2dd4bf",
        "input_placeholder_color": "#6b778c",
        "color_accent": "#2dd4bf",
        "color_accent_soft": "rgba(45, 212, 191, 0.12)",
        "link_text_color": "#5eead4",
        "link_text_color_hover": "#99f6e4",
        "checkbox_background_color": "#070b14",
        "checkbox_background_color_selected": "#2dd4bf",
        "checkbox_border_color": "rgba(148, 163, 184, 0.4)",
        "checkbox_border_color_selected": "#2dd4bf",
        "checkbox_label_background_fill": "transparent",
        "checkbox_label_background_fill_hover": "transparent",
        "checkbox_label_background_fill_selected": "transparent",
        "checkbox_label_text_color": "#e6ecf5",
        "button_primary_background_fill": "linear-gradient(100deg, #3b7bff, #22c3b0)",
        "button_primary_background_fill_hover": "linear-gradient(100deg, #5a92ff, #3ddcc8)",
        "button_primary_text_color": "#04121a",
        "button_primary_border_color": "transparent",
        "button_secondary_background_fill": "#0e1524",
        "button_secondary_background_fill_hover": "#152036",
        "button_secondary_text_color": "#e6ecf5",
        "button_secondary_border_color": "rgba(148, 163, 184, 0.24)",
        "table_even_background_fill": "#0b111d",
        "table_odd_background_fill": "#0e1524",
        "code_background_fill": "#0e1524",
        "panel_background_fill": "#0b111d",
        "shadow_drop": "none",
        "shadow_drop_lg": "none",
        "block_shadow": "none",
    }
    # Apply each value to light and dark mode; skip variables a Gradio
    # version does not define so the theme never blocks start-up.
    accepted = set(inspect.signature(theme.set).parameters)
    settings = {**values, **{f"{key}_dark": value for key, value in values.items()}}
    theme.set(**{key: value for key, value in settings.items() if key in accepted})
    return theme


theme = _build_theme()
APP_CSS = scope_css(read_asset("styles.css"))
# The stylesheet goes into <head> as-is instead of launch(css=...): a local
# launch rewrites custom CSS (it replaces every @media block with a prefixed
# copy) while a Space does not, so the same css= rendered differently in the
# two places.  A plain <style> tag reaches the browser unchanged everywhere.
APP_HEAD = f"{page_head()}\n<style>\n{APP_CSS}\n</style>"


with gr.Blocks(
    title="StockLens｜多 Agent 股市歷史資料分析",
    analytics_enabled=False,
    fill_width=True,
) as demo:
    # 01 Hero + 02 Workflow ---------------------------------------------------
    gr.HTML(render_template("hero"), apply_default_css=False, js_on_load=None)
    gr.HTML(render_template("workflow"), apply_default_css=False, js_on_load=None)

    # 03 Workspace ------------------------------------------------------------
    with gr.Column(elem_id="sl-workspace", elem_classes=["sl-section"]):
        gr.HTML(
            section_heading(
                "03 / 分析工作區",
                "選好資料，交給 Agent 團隊",
                "上傳 CSV，或直接輸入上市代號向證交所抓歷史日資料；還可以加入 1–2 檔一起比較。",
            ),
            apply_default_css=False,
            js_on_load=None,
        )
        month_choices = _month_choices()
        with gr.Row(equal_height=False, elem_classes=["sl-work"]):
            with gr.Column(scale=6, min_width=300, elem_classes=["sl-panel", "sl-panel--inputs"]):
                source_mode = gr.Radio(
                    [SOURCE_CSV, SOURCE_TWSE],
                    value=SOURCE_CSV,
                    label="資料來源",
                    elem_id="source-mode",
                )
                with gr.Group(visible=True, elem_id="csv-group") as csv_group:
                    csv_file = gr.File(
                        label="歷史股價 CSV（Date、Open、High、Low、Close、Volume，或證交所下載的 CSV）",
                        file_types=[".csv"],
                        type="filepath",
                        elem_id="csv-upload",
                    )
                with gr.Group(visible=False, elem_id="twse-group") as twse_group:
                    symbol_box = gr.Textbox(
                        label="證交所代號（上市證券）",
                        placeholder="例如 00894、2330、0050",
                        max_lines=1,
                        elem_id="symbol-box",
                    )
                    with gr.Row(elem_id="month-row"):
                        start_month_box = gr.Dropdown(
                            month_choices,
                            value=month_choices[5],
                            label="起始月份",
                            allow_custom_value=True,
                            elem_id="start-month",
                        )
                        end_month_box = gr.Dropdown(
                            month_choices,
                            value=month_choices[0],
                            label="結束月份",
                            allow_custom_value=True,
                            elem_id="end-month",
                        )
                    gr.Markdown(
                        f"資料來自證交所「個股日成交資訊」，是每日收盤後的**歷史資料，不是即時報價**。"
                        f"一次最多 {MAX_MONTHS} 個月；為了不給證交所造成負擔，每個月份會間隔約 2 秒下載，"
                        "抓過的月份會存在快取。上櫃股票請改用 CSV 上傳。",
                        elem_classes=["sl-hint"],
                    )
                compare_box = gr.Textbox(
                    label="比較對象（選填，最多 2 檔上市代號）",
                    placeholder="例如 0050, 006208；留空則不比較",
                    max_lines=1,
                    elem_id="compare-box",
                )
                period_box = gr.Dropdown(
                    list(PERIOD_CHOICES),
                    value=PERIOD_ALL,
                    label="分析期間（從資料最後一天往回算）",
                    elem_id="period-box",
                )
                with gr.Row(visible=False, elem_id="period-row") as period_row:
                    period_start_box = gr.Textbox(
                        label="起始日期",
                        placeholder="例如 2026-11-01；留空＝資料第一天",
                        max_lines=1,
                        elem_id="period-start",
                    )
                    period_end_box = gr.Textbox(
                        label="結束日期",
                        placeholder="例如 2026-12-14；留空＝資料最後一天",
                        max_lines=1,
                        elem_id="period-end",
                    )
                question_box = gr.Textbox(
                    label="想請 Agent 分析什麼？",
                    value="請整理這段期間的報酬、波動與最大回撤，並檢查結論是否超出資料。",
                    lines=3,
                    max_lines=6,
                    elem_id="question-box",
                )
                use_gemini_box = gr.Checkbox(
                    label="使用 Gemini 強化 Agent 文字（需在 Space 設定 GEMINI_API_KEY）",
                    value=False,
                    elem_id="gemini-toggle",
                )
                analyze_button = gr.Button(
                    "開始多 Agent 分析",
                    variant="primary",
                    elem_id="analyze-button",
                )
                with gr.Row(elem_id="sample-actions") as sample_row:
                    sample_button = gr.Button("載入範例資料", elem_id="sample-button", size="md")
                    gr.DownloadButton(
                        "下載範例 CSV",
                        value=str(SAMPLE_CSV),
                        elem_id="sample-download",
                        size="md",
                    )
                gr.Markdown(
                    "Gemini API Key 請從 **Google AI Studio** 取得，並設定為環境變數，"
                    "不要貼在介面或程式碼中。未設定時仍可用離線規則完成全部流程。"
                    "範例資料是合成資料，不代表任何真實股票。",
                    elem_classes=["sl-hint"],
                )
            with gr.Column(scale=5, min_width=300, elem_classes=["sl-panel", "sl-panel--status"]):
                pipeline_box = gr.HTML(
                    render_pipeline(),
                    elem_id="sl-pipeline",
                    apply_default_css=False,
                    js_on_load=None,
                )
                status_box = gr.Markdown(
                    "**準備完成：** 請上傳 CSV、載入範例資料或輸入證交所代號，再開始分析。",
                    elem_id="mode-card",
                )

    # 04 Results --------------------------------------------------------------
    with gr.Column(elem_id="sl-results", elem_classes=["sl-section"]):
        gr.HTML(
            section_heading(
                "04 / 分析成果",
                "這段期間發生了什麼",
                "所有數值由 Python 工具依你提供的歷史資料計算；圖表可縮放，滑鼠停留可看每日數值。",
            ),
            apply_default_css=False,
            js_on_load=None,
        )
        kpi_box = gr.HTML(render_kpis(), elem_id="sl-kpis", apply_default_css=False, js_on_load=None)
        plain_box = gr.HTML(
            render_plain_card(), elem_id="sl-plain", apply_default_css=False, js_on_load=None
        )
        gr.HTML(
            '<p class="sl-chart-title"><b>價格走勢</b>'
            "<span>收盤價、5 日 / 20 日均線與成交量；▼ 標出成交量超過平常 2 倍的爆量日</span></p>",
            apply_default_css=False,
            js_on_load=None,
        )
        with gr.Column(elem_classes=["sl-panel", "sl-panel--chart"]):
            # The section heading names the chart; Gradio's label would cover the legend.
            chart = gr.Plot(
                label="收盤價、5 日 / 20 日均線與成交量",
                show_label=False,
                elem_id="sl-chart",
            )
        gr.HTML(
            '<p class="sl-chart-title"><b>漲跌與回落</b>'
            "<span>上：每天漲或跌了多少；下：價格離之前最高點還差多少（越往下代表跌得越深）</span></p>",
            apply_default_css=False,
            js_on_load=None,
        )
        with gr.Column(elem_classes=["sl-panel", "sl-panel--chart"]):
            risk_chart = gr.Plot(
                label="每天漲跌與距離高點",
                show_label=False,
                elem_id="sl-risk-chart",
            )
        with gr.Row(equal_height=False, elem_id="sl-pattern-row"):
            with gr.Column(scale=1, min_width=320):
                gr.HTML(
                    '<p class="sl-chart-title"><b>每個月的漲跌</b>'
                    "<span>綠色代表那個月收漲、紅色代表收跌；＊ 表示從資料第一天算起</span></p>",
                    apply_default_css=False,
                    js_on_load=None,
                )
                with gr.Column(elem_classes=["sl-panel", "sl-panel--chart"]):
                    monthly_chart = gr.Plot(
                        label="每個月的漲跌",
                        show_label=False,
                        elem_id="sl-monthly-chart",
                    )
            with gr.Column(scale=1, min_width=320):
                gr.HTML(
                    '<p class="sl-chart-title"><b>單日漲跌分布</b>'
                    "<span>每根長條是有幾天落在這個漲跌範圍；超過 ±3% 的大波動日另外標色</span></p>",
                    apply_default_css=False,
                    js_on_load=None,
                )
                with gr.Column(elem_classes=["sl-panel", "sl-panel--chart"]):
                    distribution_chart = gr.Plot(
                        label="單日漲跌分布",
                        show_label=False,
                        elem_id="sl-distribution-chart",
                    )
        compare_card = gr.HTML(
            render_compare_card(), elem_id="sl-compare", apply_default_css=False, js_on_load=None
        )
        with gr.Column(elem_classes=["sl-panel", "sl-panel--chart"], elem_id="sl-compare-panel"):
            compare_chart = gr.Plot(
                label="多檔比較：期初 100 元",
                show_label=False,
                elem_id="sl-compare-chart",
            )
        gr.HTML(
            '<p class="sl-chart-title"><b>追問</b>'
            "<span>針對這次的結果提問；回答只會使用上面算出的數字，不提供買賣建議或預測</span></p>",
            apply_default_css=False,
            js_on_load=None,
        )
        with gr.Column(elem_classes=["sl-panel", "sl-panel--followup"], elem_id="sl-followup"):
            followup_state = gr.State(None)
            followup_chat = gr.Chatbot(
                value=[],
                show_label=False,
                height=380,
                placeholder="完成分析後，可以在這裡追問，例如「最大回撤是什麼意思？」",
                elem_id="followup-chat",
                buttons=["copy"],
            )
            with gr.Row(equal_height=True, elem_id="followup-input"):
                followup_box = gr.Textbox(
                    show_label=False,
                    placeholder="輸入問題後按 Enter 或「送出」",
                    max_lines=2,
                    scale=5,
                    elem_id="followup-box",
                )
                followup_button = gr.Button(
                    "送出", variant="primary", scale=1, min_width=88, elem_id="followup-send"
                )
            with gr.Row(elem_id="followup-suggestions"):
                suggestion_buttons = [
                    gr.Button(text, size="sm", elem_classes=["sl-chip"]) for text in FOLLOWUP_SUGGESTIONS
                ]
            gr.Markdown(
                "勾選「使用 Gemini」且已設定 GEMINI_API_KEY 時由 Gemini 回答，"
                "回答中的百分比必須對得上分析結果、也不能含交易指示，否則改用離線規則；"
                "未啟用時由離線規則從分析結果挑出相關段落。問買賣、目標價或未來走勢時不會回答。",
                elem_classes=["sl-hint"],
            )

    # 05 Agent reports ---------------------------------------------------------
    with gr.Column(elem_id="sl-reports", elem_classes=["sl-section"]):
        gr.HTML(
            section_heading(
                "05 / Agent 報告",
                "逐一檢查每個 Agent 寫了什麼",
                "點選頁籤查看各 Agent 的實際輸出、整合報告與完整執行紀錄。",
            ),
            apply_default_css=False,
            js_on_load=None,
        )
        with gr.Row(elem_id="report-actions"):
            report_download = gr.DownloadButton(
                "下載完整報告（HTML，含互動圖表）",
                value=None,
                interactive=False,
                elem_id="report-download",
                size="md",
            )
            gr.Markdown(
                "完成分析後即可下載。檔案可離線開啟，包含白話重點、所有圖表、各 Agent 輸出與執行紀錄。",
                elem_classes=["sl-hint"],
            )
        with gr.Tabs(elem_id="sl-report-tabs", overflow_behavior="wrap"):
            with gr.Tab("Planner 規劃", id="planner"):
                plan_box = gr.Markdown(EMPTY_AGENT_TEXT, elem_classes=["sl-doc"])
            with gr.Tab("Analyst 分析", id="analyst"):
                analysis_box = gr.Markdown(EMPTY_AGENT_TEXT, elem_classes=["sl-doc"])
            with gr.Tab("Critic 檢查", id="critic"):
                critique_box = gr.Markdown(EMPTY_AGENT_TEXT, elem_classes=["sl-doc"])
            with gr.Tab("最終報告", id="report"):
                report_box = gr.Markdown(EMPTY_AGENT_TEXT, elem_classes=["sl-doc"])
            with gr.Tab("執行紀錄", id="trace"):
                tool_trace = gr.JSON(label="工具與 Agent 執行紀錄", open=True)
            with gr.Tab("限制與免責", id="limits"):
                gr.Markdown(LIMITS_MARKDOWN, elem_classes=["sl-doc"])

    # 06 Footer ---------------------------------------------------------------
    gr.HTML(render_template("footer"), apply_default_css=False, js_on_load=None)

    # Events -------------------------------------------------------------------
    def _lock_controls():
        return (
            gr.update(value="分析進行中…", interactive=False),
            gr.update(interactive=False),
        )

    def _unlock_controls():
        return (
            gr.update(value="開始多 Agent 分析", interactive=True),
            gr.update(interactive=True),
        )

    analysis_event = analyze_button.click(
        _lock_controls,
        outputs=[analyze_button, sample_button],
        queue=False,
    ).then(
        analyze,
        inputs=[
            source_mode,
            csv_file,
            symbol_box,
            start_month_box,
            end_month_box,
            compare_box,
            question_box,
            use_gemini_box,
            period_box,
            period_start_box,
            period_end_box,
        ],
        outputs=[
            pipeline_box,
            kpi_box,
            chart,
            plan_box,
            analysis_box,
            critique_box,
            report_box,
            tool_trace,
            status_box,
            plain_box,
            risk_chart,
            compare_card,
            compare_chart,
            report_download,
            monthly_chart,
            distribution_chart,
            followup_state,
            followup_chat,
        ],
        # The pipeline panel is the progress indicator; Gradio's overlay would hide it.
        show_progress="hidden",
    )
    # Unlock on success *and* on failure: the Gradio 6 front end does not run
    # a ``.then()`` step after a gr.Error, which left the button stuck on
    # 「分析進行中…」 after a CSV failed validation.
    analysis_event.success(
        _unlock_controls,
        outputs=[analyze_button, sample_button],
        queue=False,
    )
    analysis_event.failure(
        _unlock_controls,
        outputs=[analyze_button, sample_button],
        queue=False,
    )
    sample_button.click(
        lambda: str(SAMPLE_CSV),
        outputs=csv_file,
    )

    followup_inputs = [followup_box, followup_chat, followup_state, use_gemini_box]
    followup_outputs = [followup_chat, followup_box, followup_button, *suggestion_buttons]
    followup_button.click(ask_followup, inputs=followup_inputs, outputs=followup_outputs)
    followup_box.submit(ask_followup, inputs=followup_inputs, outputs=followup_outputs)
    for button, text in zip(suggestion_buttons, FOLLOWUP_SUGGESTIONS):
        button.click(
            _ask_suggestion(text),
            inputs=[followup_chat, followup_state, use_gemini_box],
            outputs=followup_outputs,
        )

    period_box.change(
        lambda choice: gr.update(visible=choice == PERIOD_CUSTOM),
        inputs=period_box,
        outputs=period_row,
        queue=False,
    )

    def _switch_source(mode: str):
        csv_mode = mode != SOURCE_TWSE
        return (
            gr.update(visible=csv_mode),
            gr.update(visible=not csv_mode),
            gr.update(visible=csv_mode),
        )

    source_mode.change(
        _switch_source,
        inputs=source_mode,
        outputs=[csv_group, twse_group, sample_row],
        queue=False,
    )

    # A Space can run for weeks: refresh the month list on every page load.
    def _refresh_months():
        choices = _month_choices()
        return (
            gr.update(choices=choices, value=choices[5]),
            gr.update(choices=choices, value=choices[0]),
        )

    demo.load(_refresh_months, outputs=[start_month_box, end_month_box], queue=False)


if __name__ == "__main__":
    launch_options = {
        "server_name": "0.0.0.0",
        "pwa": True,
        "theme": theme,
        "head": APP_HEAD,
    }
    if os.getenv("PORT"):
        launch_options["server_port"] = int(os.environ["PORT"])
    # Gradio prints http://0.0.0.0:<port>, which browsers refuse
    # (ERR_ADDRESS_INVALID). 0.0.0.0 is the listen address, not a page URL.
    port = launch_options.get("server_port") or int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    print(f"* 本機請用瀏覽器開啟：http://127.0.0.1:{port}", flush=True)
    demo.launch(**launch_options)
