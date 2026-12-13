"""Optional Gemini adapter for StockLens.

The core project stays usable without an API key.  Importing this module does
not import the Google SDK until a Gemini client is actually requested.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any


DEFAULT_MODEL = "gemini-2.5-flash"


class GeminiConfigurationError(ValueError):
    """Raised when the optional Gemini integration is not configured."""


def _read_output_text(response: Any) -> str:
    """Read text from either the Interactions or generate-content response."""

    text = getattr(response, "output_text", None) or getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Gemini 沒有回傳可用的文字內容")
    return text.strip()


def create_gemini_llm(
    *,
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
) -> Callable[[str], str]:
    """Return a small prompt-to-text callable used by the agent orchestrator.

    ``client`` is injectable so unit tests and classroom demos can avoid live
    network requests.  When it is omitted, ``GEMINI_API_KEY`` must be present.
    """

    selected_model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if not selected_model:
        raise GeminiConfigurationError("Gemini model 不可為空")

    if client is None:
        selected_key = api_key or os.getenv("GEMINI_API_KEY")
        if not selected_key:
            raise GeminiConfigurationError(
                "尚未設定 GEMINI_API_KEY；請到 Google AI Studio 建立金鑰，"
                "不要使用 Hugging Face Token。"
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - depends on optional SDK
            raise GeminiConfigurationError(
                "尚未安裝 google-genai，請先執行 pip install google-genai"
            ) from exc
        client = genai.Client(api_key=selected_key)

    def call(prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt 不可為空")

        # Newer SDKs expose the Interactions API.  Keep the generate-content
        # fallback so the notebook also works with older course environments.
        interactions = getattr(client, "interactions", None)
        if interactions is not None and hasattr(interactions, "create"):
            response = interactions.create(model=selected_model, input=prompt)
        else:
            models = getattr(client, "models", None)
            if models is None or not hasattr(models, "generate_content"):
                raise RuntimeError("目前的 Gemini client 不支援文字生成")
            response = models.generate_content(model=selected_model, contents=prompt)
        return _read_output_text(response)

    return call
