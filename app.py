"""StockLens multi-agent Gradio application."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
from stocklens.analysis import add_moving_averages, calculate_metrics
from stocklens.data_sources import DataSourceError, load_csv_data
from stocklens.gemini import GeminiConfigurationError, create_gemini_llm
from stocklens.reporting import build_historical_report


APP_CSS = """
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
}
#hero {
    padding: 1.6rem 1.8rem;
    border: 1px solid rgba(99, 102, 241, 0.22);
    border-radius: 1.25rem;
    background: linear-gradient(135deg, rgba(30, 64, 175, 0.12), rgba(8, 145, 178, 0.08));
    margin-bottom: 1rem;
}
#hero h1 { margin-bottom: 0.45rem; }
#hero p { font-size: 1.05rem; line-height: 1.7; }
#mode-card {
    padding: 0.9rem 1rem;
    border-radius: 0.9rem;
    background: rgba(99, 102, 241, 0.08);
}
#csv-upload { min-height: 14rem; }
#question-box, #gemini-toggle { margin-top: 0.4rem; }
#analyze-button { min-height: 3rem; font-weight: 700; }
#disclaimer {
    margin-top: 1rem;
    padding: 0.9rem 1rem;
    border-left: 4px solid #f59e0b;
    background: rgba(245, 158, 11, 0.08);
}
@media (max-width: 768px) {
    #hero { padding: 1.1rem; border-radius: 1rem; }
    #hero h1 { font-size: 1.65rem; }
    .gradio-container { padding-left: 0.55rem !important; padding-right: 0.55rem !important; }
    #csv-upload { min-height: 16rem !important; margin-bottom: 1rem; }
    #csv-upload svg { max-width: 4.5rem !important; max-height: 4.5rem !important; }
    #question-box { margin-top: 1rem; }
    #gemini-toggle { margin-top: 0.8rem; }
    #sample-actions { gap: 0.55rem; }
}
"""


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


theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan")

with gr.Blocks(
    title="StockLens Multi-Agent",
    analytics_enabled=False,
) as demo:
    gr.Markdown(
        "# 📈 StockLens：多 Agent 股市歷史資料分析\n"
        "上傳歷史股價資料，由 **Planner → Python 工具 → Analyst → Critic** "
        "完成規劃、計算、解讀與檢查。每一步都保留可檢查紀錄。\n\n"
        "`歷史資料分析`　`離線可用`　`Gemini 選用`　`非投資建議`",
        elem_id="hero",
    )
    with gr.Row():
        with gr.Column(scale=1):
            csv_file = gr.File(
                label="歷史股價 CSV（Date, Open, High, Low, Close, Volume）",
                file_types=[".csv"],
                type="filepath",
                elem_id="csv-upload",
            )
            question_box = gr.Textbox(
                label="想請 Agent 分析什麼？",
                value="請整理這段期間的報酬、波動與最大回撤，並檢查結論是否超出資料。",
                lines=3,
                elem_id="question-box",
            )
            use_gemini_box = gr.Checkbox(
                label="使用 Gemini 強化 Agent 文字（需 GEMINI_API_KEY）",
                value=False,
                elem_id="gemini-toggle",
            )
            analyze_button = gr.Button(
                "開始多 Agent 分析",
                variant="primary",
                elem_id="analyze-button",
            )
            with gr.Row(elem_id="sample-actions"):
                sample_button = gr.Button("載入範例資料")
                gr.DownloadButton(
                    "下載範例 CSV",
                    value=str(ROOT / "sample_data" / "demo_stock.csv"),
                )
            gr.Markdown(
                "Gemini API Key 請從 **Google AI Studio** 取得，不是 Hugging Face。"
                "未設定金鑰時仍可用離線規則完成全部流程。測試可上傳 "
                "`sample_data/demo_stock.csv`。"
            )
        with gr.Column(scale=2):
            status_box = gr.Markdown(
                "**準備完成：** 請上傳 CSV 或載入範例資料，再開始分析。",
                elem_id="mode-card",
            )
            chart = gr.Plot(label="歷史圖表")

    with gr.Tabs():
        with gr.Tab("分析報告"):
            report_box = gr.Markdown(label="多 Agent 報告")
        with gr.Tab("執行紀錄"):
            tool_trace = gr.JSON(label="工具與 Agent 執行紀錄")
        with gr.Tab("系統說明"):
            gr.Markdown(
                """
### 系統如何運作

1. **資料工具**先驗證 CSV 欄位、日期及 OHLC 數值。
2. **Python 工具**計算報酬率、波動度、最大回撤與移動平均。
3. **Planner**依照問題規劃分析重點。
4. **Analyst**只根據工具結果進行解讀。
5. **Critic**檢查是否過度推論或產生交易指示。

未設定 Gemini 時，三個 Agent 會使用可重現的離線規則，因此網站仍能完整展示流程。
"""
            )

    gr.Markdown(
        "**免責聲明：本系統僅供課程展示、歷史資料分析與學習使用，"
        "不構成投資建議或獲利保證。**",
        elem_id="disclaimer",
    )
    analyze_button.click(
        analyze_csv,
        inputs=[csv_file, question_box, use_gemini_box],
        outputs=[report_box, chart, tool_trace, status_box],
    )
    sample_button.click(
        lambda: str(ROOT / "sample_data" / "demo_stock.csv"),
        outputs=csv_file,
    )


if __name__ == "__main__":
    launch_options = {
        "server_name": "0.0.0.0",
        "pwa": True,
        "theme": theme,
        "css": APP_CSS,
    }
    if os.getenv("PORT"):
        launch_options["server_port"] = int(os.environ["PORT"])
    demo.launch(**launch_options)
