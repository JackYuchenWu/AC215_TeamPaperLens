"""Menu reader and explainer backed by vLLM's OpenAI-compatible API (Qwen3.5-4B)."""

from __future__ import annotations

import logging
import math

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import ValidationError

from api.errors import ModelTimeout, ModelUnavailable
from dishmatch_core import prompts
from dishmatch_core.preprocess import to_data_url
from dishmatch_core.schemas import Explanation, MenuDocLLM

log = logging.getLogger("api.vllm")
LETTERS = "ABCDEFGHIJKLMNOPQRST"


class VllmMenuReader:
    name = "vllm"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 120.0, max_tokens: int = 3000,
                 auth: httpx.Auth | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        # one httpx client for both the OpenAI calls and /health, so the service-to-service token
        # (Cloud Run) rides on every request; "Authorization" keeps carrying MODEL_API_KEY
        # (``transport`` lets tests answer with an httpx.MockTransport instead of a live server)
        self._http = httpx.AsyncClient(timeout=timeout_s, auth=auth, transport=transport)
        # retries with backoff on 429 / 5xx: Cloud Run sheds requests while the reader's instance starts
        self._client = AsyncOpenAI(base_url=self.base_url, api_key=api_key or "none", timeout=timeout_s, max_retries=5,
                                   http_client=self._http)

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

    async def judge(self, jpeg: bytes, candidates: list[tuple[str, str]]) -> dict[str, float]:
        """Decide among candidates with the VLM's own token probabilities.

        The candidates are listed as lettered options; decoding is constrained to one letter and
        the first-token log-probabilities over the letters give a proper distribution. No text is
        generated, so the cost is one prefill of the image plus the list.
        ``candidates`` is a list of (id, text); up to 20 options (the API's top_logprobs limit).
        """
        if not candidates:
            return {}
        if len(candidates) > 20:
            raise ValueError("judge() supports at most 20 candidates; shortlist first")
        labels = LETTERS[: len(candidates)]
        listing = "\n".join(f"{letter}. {text}" for letter, (_, text) in zip(labels, candidates))
        messages = [
            {"role": "system", "content": "You identify which menu item a food photo shows. Answer with the single "
                                          "letter of the best option."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": to_data_url(jpeg)}},
                {"type": "text", "text": f"Menu items:\n{listing}\n\nWhich item does the photo show? Answer with one letter."},
            ]},
        ]
        try:
            resp = await self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.0, max_tokens=1,
                logprobs=True, top_logprobs=20,
                extra_body={"chat_template_kwargs": {"enable_thinking": False},
                            "structured_outputs": {"choice": list(labels)}},
            )
        except APITimeoutError as exc:
            raise ModelTimeout("judge timed out", {"model": self.model}) from exc
        except (APIConnectionError, APIStatusError) as exc:
            raise ModelUnavailable(f"judge unavailable: {exc.__class__.__name__}", {"model": self.model}) from exc
        usage = getattr(resp, "usage", None)
        self.last_usage = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                           "completion_tokens": getattr(usage, "completion_tokens", None)}
        content = resp.choices[0].logprobs.content if resp.choices[0].logprobs else None
        raw: dict[str, float] = {}
        if content:
            for alt in content[0].top_logprobs:
                tok = alt.token.strip()
                if tok in labels:
                    raw[tok] = max(raw.get(tok, 0.0), math.exp(alt.logprob))
        if not raw:  # no logprobs returned: fall back to the generated letter
            tok = (resp.choices[0].message.content or "").strip()[:1]
            raw = {tok: 1.0} if tok in labels else {}
        total = sum(raw.values()) or 1.0
        return {cid: raw.get(letter, 0.0) / total for letter, (cid, _) in zip(labels, candidates)}

    async def status(self, timeout_s: float = 3.0) -> str:
        """``ready`` | ``starting`` (no answer within the timeout: a cold start in progress) | ``down``."""
        try:
            r = await self._http.get(self.base_url.removesuffix("/v1") + "/health", timeout=timeout_s)
        except httpx.TimeoutException:
            return "starting"
        except httpx.HTTPError:
            return "down"
        return "ready" if r.status_code == 200 else "down"

    async def healthy(self) -> bool:
        return await self.status() == "ready"
