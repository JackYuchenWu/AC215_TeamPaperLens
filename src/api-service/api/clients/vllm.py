"""Menu reader and explainer backed by vLLM's OpenAI-compatible API (Qwen3.5-4B)."""

from __future__ import annotations

import logging

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import ValidationError

from api.errors import ModelTimeout, ModelUnavailable
from dishmatch_core import prompts
from dishmatch_core.preprocess import to_data_url
from dishmatch_core.schemas import Explanation, MenuDocLLM

log = logging.getLogger("api.vllm")


class VllmMenuReader:
    name = "vllm"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 120.0, max_tokens: int = 3000):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self._client = AsyncOpenAI(base_url=self.base_url, api_key=api_key or "none", timeout=timeout_s, max_retries=1)

    async def _structured(self, system: str, user_text: str, jpeg: bytes, schema: dict, name: str, max_tokens: int) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": to_data_url(jpeg)}},
                {"type": "text", "text": user_text},
            ]},
        ]
        try:
            resp = await self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens,
                response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except APITimeoutError as exc:
            raise ModelTimeout("menu reader timed out", {"model": self.model}) from exc
        except (APIConnectionError, APIStatusError) as exc:
            raise ModelUnavailable(f"menu reader unavailable: {exc.__class__.__name__}", {"model": self.model}) from exc
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        self.last_usage = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                           "completion_tokens": getattr(usage, "completion_tokens", None),
                           "finish_reason": resp.choices[0].finish_reason}
        log.info("vllm %s: prompt=%s completion=%s tokens, finish=%s", name, self.last_usage["prompt_tokens"],
                 self.last_usage["completion_tokens"], self.last_usage["finish_reason"])
        return content

    async def read_menu(self, jpeg: bytes) -> MenuDocLLM:
        content = await self._structured(prompts.MENU_SYSTEM_PROMPT, prompts.MENU_USER_PROMPT, jpeg,
                                         MenuDocLLM.model_json_schema(), "MenuDoc", self.max_tokens)
        try:
            return MenuDocLLM.model_validate_json(content)
        except ValidationError as exc:
            raise ModelUnavailable("menu reader returned an invalid document", {"errors": exc.errors()[:3]}) from exc

    async def explain(self, jpeg: bytes, user_prompt: str) -> Explanation:
        """Plain-text completion: a one-sentence answer needs no grammar, and the whitespace-free
        JSON grammar used for menus degrades free text."""
        messages = [
            {"role": "system", "content": prompts.EXPLAIN_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": to_data_url(jpeg)}},
                {"type": "text", "text": user_prompt},
            ]},
        ]
        try:
            resp = await self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.0, max_tokens=80,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except APITimeoutError as exc:
            raise ModelTimeout("explanation timed out", {"model": self.model}) from exc
        except (APIConnectionError, APIStatusError) as exc:
            raise ModelUnavailable(f"explanation unavailable: {exc.__class__.__name__}", {"model": self.model}) from exc
        content = (resp.choices[0].message.content or "").strip().strip('"')
        usage = getattr(resp, "usage", None)
        self.last_usage = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                           "completion_tokens": getattr(usage, "completion_tokens", None),
                           "finish_reason": resp.choices[0].finish_reason}
        return Explanation(reason=content[:400] or "No explanation available.")

    async def healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(self.base_url.removesuffix("/v1") + "/health")
                return r.status_code == 200
        except httpx.HTTPError:
            return False
