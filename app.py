"""StockLens multi-agent Gradio application."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from stocklens.agents import run_multi_agent_analysis
from stocklens.analysis import add_moving_averages, calculate_metrics
from stocklens.data_sources import DataSourceError, load_csv_data
from stocklens.gemini import GeminiConfigurationError, create_gemini_llm
from stocklens.reporting import build_historical_report


def _draw_chart(data):
    enriched = add_moving_averages(data, windows=(5, 20))
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
    )
    figure.add_trace(
        go.Scatter(x=enriched["Date"], y=enriched["Close"], name="收盤價"),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=enriched["Date"], y=enriched["MA5"], name="5 日均線"),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=enriched["Date"], y=enriched["MA20"], name="20 日均線"),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(x=enriched["Date"], y=enriched["Volume"], name="成交量"),
        row=2,
        col=1,
    )
    figure.update_layout(
        title="歷史收盤價、移動平均與成交量",
        hovermode="x unified",
        height=620,
        margin=dict(l=30, r=20, t=60, b=30),
    )
    figure.update_yaxes(title_text="價格", row=1, col=1)
    figure.update_yaxes(title_text="成交量", row=2, col=1)
    return figure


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


def analyze_csv(
    file_path: str | None,
    question: str,
    use_gemini: bool,
):
    """Load one CSV and run tools plus Planner, Analyst and Critic."""

    if not file_path:
        raise gr.Error("請先上傳 CSV 檔案")

    try:
        loaded = load_csv_data(file_path, cache_dir=ROOT / ".cache")
        data = loaded.data
        metrics = calculate_metrics(data)
        figure = _draw_chart(data)
    except (DataSourceError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc

    llm, model_status = _optional_gemini(bool(use_gemini))
    source_name = f"CSV：{Path(file_path).name}"
    agent_result = run_multi_agent_analysis(
        question=question,
        metrics=metrics,
        source=source_name,
        llm=llm,
    )

    report = build_historical_report(
        metrics,
        data_source=source_name,
        agent_outputs={
            "Planner（規劃）": agent_result["plan"],
            "Analyst（分析）": agent_result["analysis"],
            "Critic（檢查）": agent_result["critique"],
        },
        limitations=[
            "輸入檔案可能是延遲、節錄或合成資料，請以畫面標示期間為準。",
            "AI 只解讀 Python 工具算出的歷史指標，重要數值以工具結果為準。",
            "未納入交易成本、稅費、流動性、公司基本面與即時新聞。",
        ],
    )

    tool_trace = [
        {
            "step": 1,
            "type": "tool",
            "name": "load_csv_data",
            "result": {
                "rows": len(data),
                "source": loaded.source,
                "from_cache": loaded.from_cache,
            },
        },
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
        *[{"type": "agent", **item} for item in agent_result["trace"]],
    ]
    status = (
        f"**執行模式：** {model_status}  \n"
        f"**使用 LLM 的 Agent：** {'是' if agent_result['used_llm'] else '否'}  \n"
        f"**使用者問題：** {agent_result['question']}"
    )
    return (
        report,
        figure,
        json.loads(json.dumps(tool_trace, ensure_ascii=False, default=str)),
        status,
    )


with gr.Blocks(title="StockLens Multi-Agent") as demo:
    gr.Markdown(
        "# 📈 StockLens：多 Agent 股市歷史資料分析\n"
        "**Planner → Python 工具 → Analyst → Critic**，每一步都有可檢查紀錄。"
    )
    with gr.Row():
        with gr.Column(scale=1):
            csv_file = gr.File(
                label="歷史股價 CSV（Date, Open, High, Low, Close, Volume）",
                file_types=[".csv"],
                type="filepath",
            )
            question_box = gr.Textbox(
                label="想請 Agent 分析什麼？",
                value="請整理這段期間的報酬、波動與最大回撤，並檢查結論是否超出資料。",
                lines=3,
            )
            use_gemini_box = gr.Checkbox(
                label="使用 Gemini 強化 Agent 文字（需 GEMINI_API_KEY）",
                value=False,
            )
            analyze_button = gr.Button("開始多 Agent 分析", variant="primary")
            gr.Markdown(
                "Gemini API Key 請從 **Google AI Studio** 取得，不是 Hugging Face。"
                "未設定金鑰時仍可用離線規則完成全部流程。測試可上傳 "
                "`sample_data/demo_stock.csv`。"
            )
        with gr.Column(scale=2):
            status_box = gr.Markdown()
            chart = gr.Plot(label="歷史圖表")

    with gr.Row():
        report_box = gr.Markdown(label="多 Agent 報告")
        tool_trace = gr.JSON(label="工具與 Agent 執行紀錄")

    gr.Markdown(
        "**免責聲明：本系統僅供課程展示、歷史資料分析與學習使用，"
        "不構成投資建議或獲利保證。**"
    )
    analyze_button.click(
        analyze_csv,
        inputs=[csv_file, question_box, use_gemini_box],
        outputs=[report_box, chart, tool_trace, status_box],
    )


if __name__ == "__main__":
    demo.launch()
