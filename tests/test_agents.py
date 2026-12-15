import pytest

from stocklens.agents import DISCLAIMER, find_prohibited_advice, run_multi_agent_analysis, run_stock_agents


def sample_metrics():
    return {
        "start_date": "2026-01-01",
        "end_date": "2026-01-31",
        "observations": 20,
        "period_return_percent": 3.25,
        "annualized_historical_volatility_percent": 18.6,
        "max_drawdown_percent": -7.4,
    }


def test_offline_workflow_has_three_roles_and_disclaimer():
    result = run_stock_agents(sample_metrics(), symbol="2330")

    assert [item["role"] for item in result["trace"]] == ["Planner", "Analyst", "Critic"]
    assert all(item["mode"] == "deterministic" for item in result["trace"])
    assert "3.25%" in result["final_report"]
    assert DISCLAIMER in result["final_report"]
    assert result["used_llm"] is False


def test_injected_llm_is_used_without_network_dependency():
    calls = []

    def fake_llm(role, prompt):
        calls.append((role, prompt))
        return f"{role} 的安全歷史資料說明"

    result = run_stock_agents(sample_metrics(), symbol="TEST", llm=fake_llm)

    assert [role for role, _ in calls] == ["planner", "analyst", "critic"]
    assert all(item["mode"] == "llm" for item in result["trace"])
    assert result["used_llm"] is True


def test_question_is_sent_to_agents_and_changes_offline_plan():
    prompts = []

    def fake_llm(role, prompt):
        prompts.append((role, prompt))
        return "安全的歷史資料說明"

    run_stock_agents(
        sample_metrics(),
        question="請特別說明最大回撤",
        llm=fake_llm,
    )
    assert all("請特別說明最大回撤" in prompt for _, prompt in prompts)

    first = run_stock_agents(sample_metrics(), question="著重波動度")
    second = run_stock_agents(sample_metrics(), question="著重期間報酬")
    assert first["plan"] != second["plan"]


@pytest.mark.parametrize(
    "unsafe_text",
    [
        "這檔值得買進",
        "推薦買進",
        "未來一定會漲",
        "可考慮逢低布局",
        "目標區間 1000 元",
    ],
)
def test_unsafe_model_output_variants_fall_back(unsafe_text):
    result = run_stock_agents(
        sample_metrics(),
        llm=lambda role, _prompt: unsafe_text if role == "analyst" else "安全說明",
    )
    assert result["trace"][1]["mode"] == "fallback_safety"
    assert unsafe_text not in result["analysis"]


@pytest.mark.parametrize(
    "unsafe_text",
    [
        "不建議買進",  # still a trading directive
        "這檔不錯建議買進",
        "雖然沒有保證，但建議買進",
        "沒什麼風險建議買進",
        "沒有問題。目標價 120 元",
        "目標價：120 元",
    ],
)
def test_negation_words_elsewhere_do_not_hide_a_directive(unsafe_text):
    assert find_prohibited_advice(unsafe_text) is not None


@pytest.mark.parametrize(
    "review_text",
    [
        "✅ 沒有建議買進或賣出",
        "✅ 未出現目標價或保證獲利",
        "✅ 未出現目標價、保證獲利",
        "- 目標價：無",
        "沒有任何「建議買進」的字眼",
        "過去表現不代表未來一定會漲",
        "本系統不保證獲利",
        "沒有預測未來一定會上漲",
    ],
)
def test_reporting_the_absence_of_advice_is_allowed(review_text):
    assert find_prohibited_advice(review_text) is None


def test_critic_review_with_negated_phrases_keeps_the_model_output(caplog):
    review = "✅ 數字與指標一致\n✅ 沒有建議買進或賣出，也未出現目標價或保證獲利"
    result = run_stock_agents(sample_metrics(), llm=lambda role, _p: review if role == "critic" else "安全說明")
    assert result["trace"][2]["mode"] == "llm" and result["critique"] == review

    with caplog.at_level("WARNING", logger="stocklens.safety"):
        rejected = run_stock_agents(sample_metrics(), llm=lambda role, _p: "建議逢低布局" if role == "critic" else "安全說明")
    assert rejected["trace"][2]["mode"] == "fallback_safety"
    assert any("critic" in record.getMessage() and "逢低布局" in record.getMessage() for record in caplog.records)


def test_unsafe_model_output_falls_back():
    def unsafe_llm(role, _prompt):
        if role == "analyst":
            return "建議你立即買進，保證獲利。"
        return "只檢查歷史資料"

    result = run_stock_agents(sample_metrics(), llm=unsafe_llm)

    analyst_trace = result["trace"][1]
    assert analyst_trace["mode"] == "fallback_safety"
    assert "立即買進" not in analyst_trace["output"]
    assert "保證獲利" not in result["final_report"]


def test_llm_failure_falls_back_and_keeps_workflow_running():
    def broken_llm(_role, _prompt):
        raise RuntimeError("service unavailable")

    result = run_stock_agents(sample_metrics(), llm=broken_llm)

    assert all(item["mode"] == "fallback_error" for item in result["trace"])
    assert "歷史資料摘要" in result["final_report"]


def test_missing_metrics_are_marked_as_insufficient():
    result = run_stock_agents({"start_date": "2026-01-01"})

    assert "資料不足" in result["analysis"]
    assert "缺少" in result["critique"]


def test_metrics_must_be_mapping():
    with pytest.raises(TypeError, match="mapping"):
        run_stock_agents([])  # type: ignore[arg-type]


def test_ui_wrapper_returns_question_source_report_and_json_safe_trace():
    result = run_multi_agent_analysis(
        "這段期間的風險特徵是什麼？",
        sample_metrics(),
        "sample.csv",
    )

    assert result["question"] == "這段期間的風險特徵是什麼？"
    assert result["source"] == "sample.csv"
    assert isinstance(result["final_report"], str)
    assert isinstance(result["trace"], list)
    assert all(isinstance(item, dict) for item in result["trace"])
