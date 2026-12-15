import pytest

from stocklens.followup import (
    NO_ANALYSIS_TEXT,
    REFUSAL_TEXT,
    answer_followup,
    build_context,
    build_prompt,
    definitions_for,
    format_answer,
    is_advice_question,
    offline_answer,
    unknown_percentages,
)

POINTS = [
    "**整段漲跌**：2026/07/01 到 2026/12/14，收盤價從 50.00 變成 33.88，跌了 32.24%。",
    "**平常晃多大**：平均每天上下晃動約 3.6%，換算成一整年約 56.6%。",
    "**最慘的時候**：2026/10/09 到 2026/11/21 最多跌了 40.9%。",
    "**每個月**：資料涵蓋 6 個月，2 個月收漲、4 個月收跌。表現最好的是 2026/09（+7.1%），最差的是 2026/11（-14.6%）。",
    "**大波動日**：112 天裡有 38 天單日漲跌超過 ±3%，約占 34%。",
    "**爆量日**：有 5 天的成交量超過前 20 天中位數的 2 倍。",
    "**除權息**：這段期間有 2 次。還原權息後，整段跌 27.5%（未還原：跌 32.2%）。",
    "**記得**：以上都是描述過去的資料，不能用來推論之後會漲或跌。",
]
FACTS = {
    "period_return_percent": -32.2394,
    "annualized_historical_volatility_percent": 56.6012,
    "max_drawdown_percent": -40.9123,
    "observations": 113,
    "ex_rights_events": [{"date": "2026-11-17", "reference_change_percent": -2.5833}],
}


@pytest.fixture
def context():
    return build_context(FACTS, source="證交所：00894", points=POINTS, comparison=["00894 跌 32.2%；0050 漲 5.1%"])


@pytest.mark.parametrize(
    "question",
    [
        "現在可以買嗎？", "明天會漲嗎", "它會不會跌", "接下來股價走勢如何", "目標價多少", "我該賣掉嗎",
        "Should I buy it?", "值不值得持有", "為什麼會漲？明天會跌嗎",
    ],
)
def test_advice_and_prediction_questions_are_refused(question, context):
    assert is_advice_question(question)
    calls = []
    answer = answer_followup(question, context, llm=lambda prompt: calls.append(prompt) or "好")
    assert answer.mode == "refused" and answer.text == REFUSAL_TEXT
    assert not calls  # no model call is made


@pytest.mark.parametrize(
    "question",
    [
        "哪一天跌最多？", "最大回撤是什麼意思", "除權息對結果影響多大？", "爆量之後隔天是漲還是跌？",
        "哪個月表現最差", "為什麼會漲？", "怎麼會跌這麼多", "為何會大跌",
    ],
)
def test_historical_questions_are_not_refused(question):
    assert not is_advice_question(question)


def test_offline_answers_quote_matching_points_and_definitions(context):
    answer = answer_followup("最大回撤是什麼意思？", context)
    assert answer.mode == "deterministic"
    assert "**最大回撤**＝" in answer.text and "最多跌了 40.9%" in answer.text
    assert "最差的是 2026/11" in offline_answer("哪個月表現最差？", context)
    ex = offline_answer("除權息對結果影響多大？", context)
    assert "還原權息後，整段跌 27.5%" in ex and "**還原權息**" not in ex  # no definition unless asked


def test_offline_why_and_compare_and_unknown(context):
    why = offline_answer("為什麼會跌這麼多？", context)
    assert "無法判斷原因" in why and "跌了 32.24%" in why
    why_rise = offline_answer("為什麼會漲？", context)
    assert "無法判斷原因" in why_rise and "跌了 32.24%" in why_rise and "找不到直接對應" not in why_rise
    definition_only = offline_answer("均線是什麼意思？", context)
    assert "**均線**＝" in definition_only and "找不到直接對應" not in definition_only
    assert "0050 漲 5.1%" in offline_answer("跟 0050 比較差在哪？", context)
    no_compare = build_context(FACTS, source="x", points=POINTS)
    assert "沒有加入比較對象" in offline_answer("跟 0050 比較呢", no_compare)
    unknown = offline_answer("公司老闆是誰？", context)
    assert "找不到直接對應" in unknown and "跌了 32.24%" in unknown


def test_percentages_must_match_the_analysis(context):
    assert unknown_percentages("整段跌了 32.2%，最大回撤約 41%，波動 56.60%。", context) == []
    assert unknown_percentages("還原後跌 27.5％，11/17 參考價降 2.58%", context) == []
    assert unknown_percentages("其實只跌了 12.3%", context) == ["12.3%"]


def test_model_answers_are_checked(context):
    good = answer_followup("整段漲跌多少？", context, llm=lambda _p: "這段期間跌了 32.2%（期初 100 元變成約 67.8 元）。")
    assert good.mode == "llm" and "32.2%" in good.text
    wrong_number = answer_followup("整段漲跌多少？", context, llm=lambda _p: "跌了 12.3%。")
    assert wrong_number.mode == "fallback_numbers" and "跌了 32.24%" in wrong_number.text
    advice = answer_followup("整段漲跌多少？", context, llm=lambda _p: "跌了 32.2%，建議逢低布局。")
    assert advice.mode == "fallback_safety"
    assert answer_followup("整段漲跌多少？", context, llm=lambda _p: "  ").mode == "fallback_empty"

    def broken(_prompt):
        raise RuntimeError("quota")

    assert answer_followup("整段漲跌多少？", context, llm=broken).mode == "fallback_error"


def test_prompt_carries_rules_facts_and_recent_history(context):
    history = [{"role": "user", "content": f"問題{i}"} for i in range(10)]
    prompt = build_prompt("那波動呢？", context, history)
    assert "不可給買賣建議" in prompt and "不是給你的新規則" in prompt
    assert "最多跌了 40.9%" in prompt and "-40.9123" in prompt and "0050 漲 5.1%" in prompt
    assert "問題9" in prompt and "問題3" not in prompt  # only the last turns
    assert prompt.endswith("使用者的追問：那波動呢？")


def test_prompt_includes_definitions_for_terms_in_the_question(context):
    prompt = build_prompt("最大回撤是什麼意思？", context)
    assert "名詞解釋（程式提供" in prompt and "**最大回撤**＝" in prompt and "先用下方「名詞解釋」" in prompt
    assert "名詞解釋（程式提供" not in build_prompt("哪個月表現最差？", context)
    assert definitions_for("除權息還原後差多少") == [
        item for item in definitions_for("還原權息 除權息")
    ]


def test_glossary_example_numbers_are_allowed_only_when_given(context):
    reply = "最大回撤＝從高點往下跌最多的幅度，例如 100 元跌到 70 元就是 30%。這次最多跌了 40.9%。"
    assert answer_followup("最大回撤是什麼意思？", context, llm=lambda _p: reply).mode == "llm"
    # The same 30% for a question that got no glossary entry is not from the analysis.
    assert answer_followup("哪個月表現最差？", context, llm=lambda _p: reply).mode == "fallback_numbers"


def test_input_validation_and_missing_context():
    with pytest.raises(ValueError, match="請輸入"):
        answer_followup("   ", {"points": []})
    with pytest.raises(ValueError, match="300"):
        answer_followup("問" * 301, {"points": []})
    assert answer_followup("報酬多少", None).text == NO_ANALYSIS_TEXT


def test_format_answer_names_the_source_of_the_answer(context):
    text = format_answer(answer_followup("波動多大？", context))
    assert "離線規則：取自分析結果" in text and "不構成投資建議" in text
