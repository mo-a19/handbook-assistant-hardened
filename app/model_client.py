"""The two calls this app makes to an AI service that speaks the OpenAI protocol."""

import logging
import time
from typing import Any

import httpx
from langchain_core.prompt_values import PromptValue

from app.config import Settings

BATCH = 64
RETRIES = 2
ROLES = {"system": "system", "human": "user", "ai": "assistant"}
logger = logging.getLogger("handbook")


class ModelError(RuntimeError):
    """The AI service did not give a usable answer."""


class ModelClient:
    def __init__(self, settings: Settings) -> None:
        self._chat_model = settings.chat_model
        self._embedding_model = settings.embedding_model
        self._http = httpx.Client(
            base_url=settings.model_base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {settings.model_api_key.get_secret_value()}"},
            timeout=60,
            follow_redirects=False,  # The key must not travel to another address.
        )

    def chat(self, prompt: PromptValue) -> str:
        messages = [
            {"role": ROLES[message.type], "content": message.content}
            for message in prompt.to_messages()
        ]
        body = {"model": self._chat_model, "messages": messages, "temperature": 0}
        data = self._post("chat/completions", body)
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as error:
            raise ModelError("unexpected answer") from error

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            batch = texts[start : start + BATCH]
            data = self._post("embeddings", {"model": self._embedding_model, "input": batch})
            try:
                # The protocol gives every vector a number. Do not trust the order.
                rows = sorted(data["data"], key=lambda row: row["index"])
                vectors += [row["embedding"] for row in rows]
            except (KeyError, TypeError) as error:
                raise ModelError("unexpected answer") from error
        if len(vectors) != len(texts):
            raise ModelError("some vectors are missing")
        return vectors

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        problem = ""
        for attempt in range(RETRIES + 1):
            if attempt:
                time.sleep(0.5 * 2**attempt)
            try:
                response = self._http.post(path, json=body)
            except httpx.TransportError as error:
                problem = type(error).__name__
                continue
            if response.status_code == 200:
                try:
                    data: dict[str, Any] = response.json()
                    return data
                except ValueError as error:
                    raise ModelError("not JSON") from error
            problem = f"status {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break
        # The service's own text can hold parts of the key, so only the status is kept.
        logger.error("The AI service failed: %s", problem)
        raise ModelError(problem)
