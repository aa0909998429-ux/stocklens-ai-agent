from types import SimpleNamespace

import pytest

from stocklens.gemini import GeminiConfigurationError, create_gemini_llm


def test_requires_key_when_no_client(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(GeminiConfigurationError, match="Google AI Studio"):
        create_gemini_llm()


def test_uses_interactions_api_with_injected_client():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_text="  分析完成  ")

    client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    llm = create_gemini_llm(client=client, model="test-model")

    assert llm("請分析") == "分析完成"
    assert calls == [{"model": "test-model", "input": "請分析"}]


def test_falls_back_to_generate_content_api():
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text="舊版介面結果")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    llm = create_gemini_llm(client=client, model="legacy-model")

    assert llm("prompt") == "舊版介面結果"
    assert calls == [{"model": "legacy-model", "contents": "prompt"}]


def test_rejects_blank_prompt():
    client = SimpleNamespace(
        interactions=SimpleNamespace(create=lambda **_: SimpleNamespace(output_text="x"))
    )
    llm = create_gemini_llm(client=client)
    with pytest.raises(ValueError, match="prompt"):
        llm("  ")


def test_rejects_empty_model():
    client = SimpleNamespace()
    with pytest.raises(GeminiConfigurationError, match="model"):
        create_gemini_llm(client=client, model=" ")
