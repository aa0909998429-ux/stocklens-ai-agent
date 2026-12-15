---
title: StockLens Multi-Agent
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
pinned: false
license: mit
---

# StockLens：AI 股市歷史資料分析 Agent

StockLens 是一個以 **Multi-Agent、Tool Use 與 Planning** 為核心的課程期末專案。使用者上傳歷史股價 CSV 並輸入問題後，Planner、Analyst、Critic 三個 Agent 會依序規劃、解讀與檢查；報酬、移動平均、波動度與最大回撤則由 Python 工具實際計算。Gradio 會同時顯示圖表、報告和每一步執行紀錄。

> 本專案僅供課程展示、資料分析與學習使用，不構成投資建議或獲利保證。

## 目前狀態

- [x] 完成專案題目、流程與技術架構
- [x] 建立可離線執行的 CSV 分析介面
- [x] 建立資料驗證與歷史風險指標測試
- [x] 完成 Planner → Analyst → Critic 多 Agent 編排
- [x] 串接可選用的 Gemini 文字生成與離線備援
- [x] 建立 TWSE 最新每日市場快照資料層與檔案快取
- [x] 加入投資建議文字防護與結構化報告
- [x] 輸入上市代號向證交所抓取歷史日資料（逐月快取、限速）
- [x] 加入 2–3 檔比較（期初 100 元）與 HTML 分析報告下載
- [x] 選擇分析期間（最近 1／3／6 個月、今年以來或自訂日期）
- [x] 每月漲跌熱圖、單日漲跌分布（±3% 大波動日）與爆量日標記
- [x] 除權息提醒：標出除權息日，並列出還原權息後的報酬與最大回撤
- [x] 追問：分析完成後可針對結果提問，回答只使用這次算出的數字

目前版本不需要股票 API 或 Gemini Key，只要上傳 CSV 即可完成多 Agent 分析；Gemini 未設定或呼叫失敗時，會自動改用可重現的離線規則。

## 概念流程

```mermaid
flowchart LR
    A[使用者上傳 CSV 並輸入問題] --> B[資料驗證與正規化]
    B --> C[Python 工具計算歷史指標]
    C --> D[Planner 規劃解讀步驟]
    D --> E[Analyst 解讀工具結果]
    E --> F[Critic 檢查資料忠實度與安全邊界]
    F --> G[Guardrail 移除交易指示與獲利承諾]
    G --> H[Gradio 顯示報告、圖表與完整紀錄]
```

## CSV 格式

必要欄位：

```text
Date,Open,High,Low,Close,Volume
```

也可直接上傳臺灣證券交易所網站下載的「個股日成交資訊」CSV（`STOCK_DAY_*.csv`）：系統會自動辨識 UTF-8 或 Big5 編碼、略過標題列與檔尾說明，並把民國年日期（如 `115/12/01`）轉為西元年。

`sample_data/demo_stock.csv` 是合成測試資料，不代表任何真實股票。

## 本機執行

```bash
python -m venv .venv
pip install -r requirements.txt
python app.py
```

執行後開啟終端機顯示的本機 Gradio 網址。

## 部署成公開動態網站

本專案已包含 Hugging Face Spaces 所需的 Gradio metadata，可直接部署成會執行 Python 分析工具的動態網站：

1. 在 Hugging Face 建立新的 **Gradio Space**。
2. 將這個 repository 的檔案推送或上傳到 Space。
3. 若要使用 Gemini，到 Space 的 `Settings → Variables and secrets` 新增 Secret：`GEMINI_API_KEY`。
4. 等待 Space 安裝 `requirements.txt`，完成後即可取得公開網址。

也可以在專案目錄執行官方 Gradio 部署指令：

```bash
gradio deploy
```

請勿把 Gemini API Key 寫進 README、程式碼或 GitHub。未設定 Secret 時，網站仍會使用離線多 Agent 規則正常運作。

## Gemini API Key（選用）

Key 要到 [Google AI Studio](https://aistudio.google.com/app/apikey) 建立，**不是 Hugging Face Token**。不要把 Key 寫進程式、Notebook 文字或 GitHub；本機可使用環境變數：

```powershell
$env:GEMINI_API_KEY="你的金鑰"
$env:GEMINI_MODEL="gemini-2.5-flash"
python app.py
```

Colab 建議把 Key 存在左側鑰匙圖示的 Secrets，名稱設為 `GEMINI_API_KEY`，再於 Notebook 讀取：

```python
import os
from google.colab import userdata

os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
```

沒有 Key 時不要勾選介面的 Gemini 選項，系統仍會完整展示多 Agent 流程。

## 目前原型可完成

- 驗證必要欄位、日期、數值、缺失值與重複日期
- 依日期排序資料
- 計算期間報酬率
- 計算日波動度與年化歷史波動度
- 計算最大回撤
- 顯示 5 日及 20 日移動平均線
- 用白話說明結果（例如「期初的 100 元，到期末約變成多少元」），並以量尺標示波動與回撤的本系統分級
- 繪製「每天漲跌幅」與「距離之前最高點跌了多少」圖表
- 可只分析其中一段期間：最近 1／3／6 個月與今年以來，都從**資料最後一天**往回算（同一份資料結果固定）；自訂日期接受 `YYYY-MM-DD`。期間內少於 5 個交易日會提示放寬範圍；比較對象也只取同一段期間
- 每個月的漲跌（上個月最後收盤到本月最後收盤；第一個月從資料第一天算起，以 ＊ 標示）
- 單日漲跌分布，標出漲跌超過 ±3% 的大波動日天數
- 爆量日：成交量超過前 20 個交易日中位數 2 倍的日子（至少要有 5 天前資料才判斷），在價格圖的成交量上以 ▼ 標示。這只描述交易量，不代表之後的漲跌
- 除權息：向證交所「除權除息計算結果表」查詢期間內的除權息日，在價格圖上以虛線標示，並用證交所公布的「除權息參考價 ÷ 除權息前收盤價」把之前的價格往回調整，列出還原權息後的期間報酬與最大回撤（未還原的原始數字不變，兩者並列）。輸入代號時一定會檢查；上傳 CSV 時，只有檔名是證交所下載格式（`STOCK_DAY_代號_年月.csv`）才知道代號，否則會說明無法自動檢查。查不到資料時只影響這一點，主要分析照常完成
- 多檔比較也會還原除權息：主要資料與每個比較對象的除權息日都查得到時，比較表、比較圖與白話說明都改用還原後的價格（標題標示「已還原權息」；有配息的標的另外列出未還原的漲跌，圖上以虛線畫出未還原走勢），配息時間不同的標的才能公平比較。任一檔查不到（例如 CSV 沒有代號、證交所逾時）時改用原始價格，並說明原因
- 追問：在「成果」頁下方針對這次結果提問（也可點建議問題）。回答只能使用這次分析算出的事實、白話重點與多檔比較；勾選 Gemini 且已設定 `GEMINI_API_KEY` 時由 Gemini 回答，但回答中的百分比必須對得上分析結果、也不能含交易指示，否則改用離線規則（從分析結果挑出相關段落並解釋名詞）。問買賣、目標價或未來走勢的問題不會送給模型，直接說明不提供；問「為什麼」時會說明資料只有價格與成交量、無法判斷原因。重新分析時，對話會清空
- 顯示 Planner、Analyst、Critic 的輸出模式與執行紀錄
- Gemini/API 失敗時自動改用離線規則
- 過濾買進、賣出、目標價及保證獲利等不適當結論。Critic 回報「沒有建議買進」「未出現目標價或保證獲利」這類「不含建議」的句子不會被誤擋（否定詞必須緊接在前；單一個「不」不算，所以「不建議買進」仍會擋下）；被擋下時，原因會寫在伺服器紀錄，不會顯示在頁面上
- 將 CSV 與 TWSE 正規化結果寫入簡易快取

## 預計工具

| 工具 | 用途 |
|---|---|
| `load_stock_csv` | 讀取歷史股價 CSV |
| `validate_stock_data` | 檢查欄位、日期與缺失值 |
| `calculate_metrics` | 計算報酬率、波動度與最大回撤 |
| `add_moving_averages` | 計算移動平均線 |
| `select_period` | 依選擇的分析期間篩選資料 |
| `monthly_returns` | 計算每個月的漲跌幅 |
| `volume_spikes` | 找出成交量超過平常 2 倍的日子 |
| `describe_patterns` | 整理每月漲跌、大波動日與爆量日的描述性事實 |
| `fetch_ex_rights` | 依月份讀取證交所除權息計算結果表，找出期間內的除權息日 |
| `adjust_for_ex_rights` | 用除權息參考價把價格還原，計算還原後的報酬與回撤 |
| `answer_followup` | 依這次分析的事實回答追問，並檢查數字與交易指示 |
| `draw_stock_chart` | 產生股價及成交量圖 |
| `run_multi_agent_analysis` | 執行 Planner、Analyst、Critic |
| `build_historical_report` | 建立含來源、期間、限制與免責聲明的報告 |
| `fetch_twse_snapshot` | 讀取 TWSE 最新每日市場快照（資料層） |
| `fetch_twse_history` | 依代號與月份讀取證交所「個股日成交資訊」歷史日資料 |
| `compare_series` | 將 2–3 檔資料對齊共同交易日，換算成期初 100 元並計算各自指標 |
| `build_report_html` | 產生可離線開啟、含互動圖表的 HTML 報告 |

## 資料來源規劃

主要分析流程使用使用者上傳的 CSV，以確保可重現與可離線展示。資料層另已支援：

- [臺灣證券交易所 OpenAPI](https://openapi.twse.com.tw/) 的 `STOCK_DAY_ALL` 最新每日市場快照

該端點回傳最新每日市場快照，不是歷史時間序列或盤中即時報價，因此不會拿單筆快照計算波動度或回撤。

歷史分析可選擇：

- 上傳 CSV（含證交所網站下載的 Big5 CSV）
- 輸入上市代號：呼叫證交所「個股日成交資訊」（`/rwd/zh/afterTrading/STOCK_DAY`），每次一個月份、一次最多 12 個月。每個請求至少間隔 2 秒，已結束的月份會快取在 `.cache/`，本月資料每天最多重抓一次。這是收盤後的歷史日資料，不是即時報價；上櫃股票不在此介面內，請改用 CSV。
- 比較對象：最多 2 檔上市代號，只用所有標的共同的交易日比較。

價格為證交所公布的原始成交價，**未還原除權息**；配息或分割前後的價格跳動會反映在報酬與回撤上。「白話重點」會另外列出還原權息後的數字。除權息資料來自證交所「除權除息計算結果表」（`/rwd/zh/exRight/TWT49U`），每次查一個月份、所有上市證券共用同一份快取，與歷史日資料共用 2 秒的請求間隔；一次最多查 24 個月。

## 測試

```bash
pytest -q
```

測試完全不呼叫真實 Gemini 或 TWSE 網路，使用注入的假 client 驗證 API 失敗、快取、欄位正規化、多 Agent fallback 與安全防護。

## 專案限制

- 僅整理歷史資料，不能保證未來表現。
- 技術指標不是買賣訊號或投資建議。
- AI 文字可能出錯，重要數值以工具結果與原始資料為準。
- 系統不連接券商、不自動交易，也不代替使用者做投資決策。

完整專案規劃請見 [`docs/project-proposal.md`](docs/project-proposal.md)。
