"""Production ``google-genai`` transport for :class:`LlmClient`.

``google.genai`` is imported lazily inside the methods, so importing this
module (and the offline test suite) never loads the SDK. SDK failures are
mapped onto :class:`LlmTransientError` / :class:`LlmPermanentError` through
:func:`classify_status`, which is exactly what the retry policy keys on.
"""

from __future__ import annotations

from pydantic import BaseModel

from rag_rubric_miner.llm_client import LlmResponseValidationError, classify_status


class GoogleGenAITransport:
    """Synchronous ``GenAITransport`` backed by the official Google SDK."""

    def __init__(self, *, api_key: str | None = None) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def generate_content_text(
        self, *, model: str, prompt: str, temperature: float, response_schema: type[BaseModel]
    ) -> str:
        """Return the JSON text of one structured generation request."""
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )
        try:
            response = self._client.models.generate_content(
                model=model, contents=prompt, config=config
            )
        except errors.APIError as exc:
            raise classify_status(exc.code or 0, exc.message or str(exc)) from exc
        if response.text is None:
            raise LlmResponseValidationError(f"Model {model} returned no text content.")
        return response.text

    def embed_text(self, *, model: str, text: str) -> list[float]:
        """Return the embedding vector for a single text input."""
        from google.genai import errors

        try:
            response = self._client.models.embed_content(model=model, contents=text)
        except errors.APIError as exc:
            raise classify_status(exc.code or 0, exc.message or str(exc)) from exc
        embeddings = response.embeddings or []
        if not embeddings or embeddings[0].values is None:
            raise LlmResponseValidationError(f"Model {model} returned no embedding values.")
        return list(embeddings[0].values)
