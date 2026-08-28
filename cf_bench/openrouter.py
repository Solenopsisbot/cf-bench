from __future__ import annotations

import asyncio
from typing import Any

import httpx

from cf_bench.models import ChatResponse


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        max_concurrent: int = 8,
        max_concurrent_per_model: int = 2,
        max_retries: int = 3,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/Solenopsisbot/cf-bench",
                "X-Title": "ComputerFriend Bench",
            },
            timeout=120.0,
        )
        self._global_sem = asyncio.Semaphore(max_concurrent)
        self._model_sems: dict[str, asyncio.Semaphore] = {}
        self._per_model_limit = max_concurrent_per_model
        self.max_retries = max_retries

    def _model_sem(self, model: str) -> asyncio.Semaphore:
        if model not in self._model_sems:
            self._model_sems[model] = asyncio.Semaphore(self._per_model_limit)
        return self._model_sems[model]

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        **overrides: Any,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        payload.update(overrides)

        async with self._global_sem, self._model_sem(model):
            last_error: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await self.client.post(
                        "/chat/completions",
                        json=payload,
                    )
                    if resp.status_code == 429:
                        retry_after = float(resp.headers.get("retry-after", str(2**attempt)))
                        await asyncio.sleep(retry_after)
                        continue
                    if resp.status_code in (502, 503):
                        await asyncio.sleep(2**attempt)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"].get("content") or ""
                    if not content:
                        reasoning = data["choices"][0]["message"].get("reasoning_content", "")
                        if reasoning:
                            content = reasoning
                    return ChatResponse(
                        content=content,
                        usage=data.get("usage", {}),
                        model=data.get("model", model),
                    )
                except httpx.TimeoutException as e:
                    last_error = e
                    if attempt < self.max_retries:
                        await asyncio.sleep(2**attempt)
                except httpx.HTTPStatusError as e:
                    if e.response.status_code in (400, 401, 403, 404):
                        raise
                    last_error = e
                    if attempt < self.max_retries:
                        await asyncio.sleep(2**attempt)
            raise RuntimeError(
                f"OpenRouter request failed after {self.max_retries + 1} attempts for {model}"
            ) from last_error

    async def close(self) -> None:
        await self.client.aclose()
