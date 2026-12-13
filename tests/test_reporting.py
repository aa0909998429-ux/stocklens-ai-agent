import pytest

from stocklens.reporting import (
    DISCLAIMER,
    REMOVED_ADVICE,
    apply_investment_guardrail,
    build_historical_report,
    contains_investment_advice,
)


def sample_metrics():
    return {
        "start_date": "2026-01-01",
        "end_date": "2026-01-31",
        "observations": 20,
        "start_close": 100,
        "end_close": 105.125,
        "period_return_percent": 5.125,
        "daily_volatility_percent": 1.234,
        "annualized_historical_volatility_percent": 19.587,
        "max_drawdown_percent": -8.5,
    }


@pytest.mark.parametrize(
    "text",
    [
        "建議買進這檔股票",
        "目標價：150 元",
        "保證獲利 20%",
        "Strong buy this stock now",
        "Target price is $200",
        "這檔值得買進",
        "推薦買進",
        "未來一定會漲",
        "可考慮逢低布局",
        "目標區間 1000 元",
    ],
)
def test_advice_patterns_are_detected(text):
    assert contains_investment_advice(text)


@pytest.mark.parametrize(
    "text",
    [
        "期間報酬率為 5.13%",
        "最大歷史回撤為 -8.50%",
        "結果不代表未來表現",
        "資料包含買賣成交量欄位",
    ],
)
def test_neutral_historical_text_is_not_blocked(text):
    assert not contains_investment_advice(text)


def test_guardrail_keeps_evidence_and_replaces_trade_instruction():
    result = apply_investment_guardrail(
        "期間報酬率為 5%。\n建議買進這檔股票。\n結果不代表未來表現。"
    )
    assert "期間報酬率為 5%" in result
    assert "買進這檔" not in result
    assert REMOVED_ADVICE in result
    assert "結果不代表未來表現" in result


def test_report_always_includes_source_period_metrics_limits_and_disclaimer():
    report = build_historical_report(sample_metrics(), data_source="課程範例 CSV")
    assert "課程範例 CSV" in report
    assert "2026-01-01 至 2026-01-31" in report
    assert "期間報酬率：5.12%" in report
    assert "最大歷史回撤：-8.50%" in report
    assert "未納入交易成本" in report
    assert report.count(DISCLAIMER) == 2


def test_report_guardrails_mapping_agent_outputs():
    report = build_historical_report(
        sample_metrics(),
        data_source="本機 CSV",
        agent_outputs={
            "分析 Agent": "歷史波動增加。\n現在買進這檔股票。",
            "審查 Agent": "樣本僅有 20 筆。",
        },
    )
    assert "歷史波動增加" in report
    assert "現在買進" not in report
    assert REMOVED_ADVICE in report
    assert "樣本僅有 20 筆" in report


def test_report_accepts_trace_style_agent_sequence():
    report = build_historical_report(
        sample_metrics(),
        data_source="快取資料",
        agent_outputs=[
            {"role": "Planner", "content": "先驗證資料，再計算指標。"},
            {"agent": "Critic", "result": "需標明資料期間。"},
        ],
    )
    assert "### Planner" in report
    assert "先驗證資料" in report
    assert "### Critic" in report
    assert "需標明資料期間" in report


def test_report_rejects_missing_metric_and_invalid_values():
    missing = sample_metrics()
    missing.pop("max_drawdown_percent")
    with pytest.raises(ValueError, match="max_drawdown_percent"):
        build_historical_report(missing, data_source="CSV")

    invalid = sample_metrics()
    invalid["daily_volatility_percent"] = float("nan")
    with pytest.raises(ValueError, match="有限數值"):
        build_historical_report(invalid, data_source="CSV")


def test_empty_source_and_string_limitations_are_rejected():
    with pytest.raises(ValueError, match="data_source"):
        build_historical_report(sample_metrics(), data_source="  ")
    with pytest.raises(TypeError, match="limitations"):
        build_historical_report(
            sample_metrics(), data_source="CSV", limitations="不是序列清單"
        )
